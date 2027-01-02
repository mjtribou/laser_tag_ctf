# server.py — Authoritative server. Players move with game/player_movement.py; Bullet handles
# grenades, ragdolls and laser ray tests against the block-built world.
import gc
import itertools
import asyncio, json, math, time, random, argparse, signal, importlib, secrets, socket, traceback, weakref
from functools import partial
from typing import Callable, Dict, Any, Iterator, List, MutableMapping, Tuple, Optional, Set, Type
from pathlib import Path

from common.link import Link, finite
from common.door import Door, Listener, clean_name
from common.net import send_json, lan_discovery_server
from game.constants import (
    TEAM_RED, TEAM_BLUE, TEAM_NEUTRAL, MAX_PLAYERS,
    PLAYER_HEIGHT, PLAYER_RADIUS,
    FLAG_CARRY_HEIGHT, FLAG_PICKUP_RADIUS, FLAG_RETURN_RADIUS, OBJECTIVE_REACH_Z,
)
from game.arena_features import ArenaFeatures
from game.hats import clean_choice
from game.map_gen import load_from_file as load_map_from_file
from game.player_movement import PlayerMover
from game.prediction import MoveQueue, own_state
from game.rewind import SentUpdates
from game.surface_nav import SurfaceNav
from game.transform import wrap_pi, deg_to_rad, rad_to_deg, forward_vector, heading_forward_xy
from game.blasters import BLASTERS, PULSE
from game.gadgets import BLAST, SENSOR, SMOKE, STANDS, NOTICED as SENSOR_NOTICED, Field, allowed as allowed_gadgets, rules_for as rules_for_gadget
from game.bot_names import BotNames
from game.bot_skill import BotSkill
from game.bot_ai import Lookout, SimpleBotBrain, forget_all_enemies, report_enemy, sightings
from game.bot_coordination import SquadCoordinator
from game.bot_grenades import Grenade
from game.throwing import AHEAD, EYES, STEP, Ball, out_of_hand, steps_in
from game.bot_vision import lookout_spots, open_between
from game.commander.desk import CommanderDesk
from game.hearing import Hearing
from game.even_teams import deal, evener_without, rating as robot_rating
from game.ladder.levels import levels as ladder_levels
from game.reflexes import make_reflexes
from game.ecs import (
    World as ECSWorld,
    CharacterBody,
    CollisionBody,
    FlagState,
    GrenadeRequest,
    Health,
    HitEvent,
    MovementState,
    Physics,
    Physics as ECSPhysics,
    PlayerInfo,
    PlayerInput as ECSPlayerInput,
    PlayerStats,
    Position as ECSPosition,
    Position,
    Projectile,
    QueuedShot,
    Weapon,
)
from game.ecs.replication import SnapshotBuilder
from game.ecs.systems import whole
from game.ecs.views import GameStateView, PlayerView, FlagView, TeamView
from game.modes import AssaultMode, CapturePointMode, GameMode, NeutralFlagGameMode
from game.show import Show

# --- Panda3D / Bullet (headless) ---
from panda3d.core import Vec3, Point3, NodePath, BitMask32, LPoint3, TransformState
from panda3d.bullet import (
    BulletWorld,
    BulletRigidBodyNode,
    BulletBoxShape,
    BulletCapsuleShape,
    ZUp,
)
from world.map_adapter import load_map_to_voxels
from world.box_merge import merge_voxels
from world.chunks import ChunkIndex
from world.voxel_query import build_voxel_query, VoxelQuery
# ---------- Config ----------
def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

# ---------- Utility ----------
def now() -> float:
    return time.time()

# Shared collide mask for all SOLID things (players + static).
# In Panda3D+Bullet, ONLY the "into" mask is used, and bodies must share a bit to collide.
# See: Panda3D Manual — Bullet Collision Filtering.
MASK_SOLID = BitMask32.bit(0)  # everything physically solid uses this
BODY_SECONDS = 1.5  # that someone who is out can be bumped into. Clients fade them out in that time
SEEN_SECONDS = 3.0  # that enemies stay on the mini map after a team lost sight of them

def aabb_contains(x: float, y: float, z: float, center: Tuple[float,float,float], size: Tuple[float,float,float], margin=0.0) -> bool:
    cx, cy, cz = center
    sx, sy, sz = size
    hx, hy, hz = sx * 0.5 - margin, sy * 0.5 - margin, sz * 0.5 - margin
    return (abs(x - cx) <= hx) and (abs(y - cy) <= hy) and (abs(z - cz) <= hz)

SPAWN_RADIUS = 4  # players start within this many metres of their base

# Accepted client input fields and the range each number is clamped to.
INPUT_RANGES = {
    "mx": (-1.0, 1.0),
    "mz": (-1.0, 1.0),
    "yaw": (-1e6, 1e6),
    "pitch": (-90.0, 90.0),
    "grenade": (0.0, 60.0),
    "fire_t": (0.0, 1e12),
    "shot": (0.0, 1e12),
}
INPUT_FLAGS = ("fire", "jump", "crouch", "walk", "interact")

def sanitize_input(data: Any) -> Dict[str, Any]:
    """Return only the valid fields of an untrusted client input payload."""
    if not isinstance(data, dict):
        return {}
    clean: Dict[str, Any] = {key: bool(data[key]) for key in INPUT_FLAGS if key in data}
    for key, (low, high) in INPUT_RANGES.items():
        try:
            value = float(data[key])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            clean[key] = max(low, min(high, value))
    return clean

class Beat:
    """Keeps a loop to a steady rate, making up for sleeps that last a little too long."""

    def __init__(self, hz: float) -> None:
        self._gap = 1.0 / hz
        self._next = time.monotonic()

    async def wait(self) -> None:
        # After a long pause, carry on from now rather than rushing to catch up.
        self._next = max(self._next + self._gap, time.monotonic() - 0.1)
        await asyncio.sleep(max(0.0, self._next - time.monotonic()))


# ---------- Server ----------
class LaserTagServer:
    identity = secrets.token_hex(8)  # by which clients know that two addresses lead to the same server
    built_arenas: Optional[Dict[str, Any]] = None  # a dict here keeps arenas for the next server, by file
    coming_back = 0  # how many were there when the last match here ended
    show: Optional[Show] = None  # at the start and the end of matches, if there is one

    def __init__(self, cfg: Dict[str, Any], headless: bool = False):
        self.cfg = cfg
        self.headless = headless  # nobody is watching, so skip what is only for show
        self.next_pid = 1

        map_cfg = dict(self.cfg.get("map", {}))
        map_file = map_cfg.get("file")
        if not isinstance(map_file, str) or not map_file:
            raise ValueError("Configuration must provide 'map.file' with a valid JSON map path")

        self.map_file = map_file

        self._built = (self.built_arenas or {}).get(map_file)
        try:
            self.mapdata = self._built[0] if self._built else load_map_from_file(map_file)
        except Exception as e:
            raise RuntimeError(f"Failed to load map file '{map_file}': {e}") from e

        size_x, size_z = self.mapdata.bounds
        self.cfg["gameplay"]["arena_size_m"] = [size_x, size_z]
        print(f"[map] Loaded '{map_file}' ({size_x:.1f}×{size_z:.1f} m)")

        collider_mode = str(self.cfg.get("gameplay", {}).get("character_collider", "aabb")).strip().lower()
        if collider_mode not in {"aabb", "capsule"}:
            collider_mode = "aabb"
        self._character_collider = collider_mode

        # One neutral flag in the middle, or several in arenas for rounds
        stands = getattr(self.mapdata, "flag_stands", None) or [getattr(self.mapdata, "neutral_flag_stand", (0.0, 0.0, 0.0))]
        self._flag_initial = {
            TEAM_NEUTRAL + i: {"position": tuple(stand), "at_base": True, "carried_by": None} for i, stand in enumerate(stands)
        }
        # Legacy views backed by ECS components
        self.player_views: Dict[int, PlayerView] = {}
        self.flag_views: Dict[int, FlagView] = {}
        server_cfg = self.cfg.setdefault("server", {})
        self.game_mode: GameMode = self._create_game_mode(server_cfg)
        self.team_captures: Dict[int, int] = {int(team): 0 for team in self.game_mode.teams()}
        self.team_views: Dict[int, TeamView] = {
            int(team): TeamView(self.team_captures, int(team)) for team in self.game_mode.teams()
        }
        self.match_over: bool = False
        self.winner: Optional[int] = None
        self.start_time: float = now()
        self._match_restart_at: Optional[float] = None
        self.after_match: Optional[Callable[[], None]] = None  # called instead of starting another match here

        # networking / gameplay
        self.clients: Dict[int, asyncio.StreamWriter] = {}
        self.inputs: Dict[int, Dict[str, Any]] = {}
        self.bot_brains: Dict[int, SimpleBotBrain] = {}
        self.bot_names = BotNames(self.cfg.get("server", {}).get("bot", {}).get("names"))
        self.links: Dict[asyncio.StreamWriter, Link] = {}
        forget_all_enemies()
        self.squad_coordinators: Dict[int, SquadCoordinator] = {
            TEAM_RED: SquadCoordinator(team=TEAM_RED),
            TEAM_BLUE: SquadCoordinator(team=TEAM_BLUE),
        }
        self.recent_beams: List[Dict[str, Any]] = []
        self.sent_updates = SentUpdates()
        self.killfeed: List[Dict[str, Any]] = []
        self.messagefeed: List[Dict[str, Any]] = []
        self.nav_graph = None
        self.dealt_skills: Dict[int, List[BotSkill]] = {}  # for the next bots of each team, if teams are to be even
        self.bot_debug: Dict[int, Dict[str, Any]] = {}
        self._bot_debug_viewers: Set[asyncio.StreamWriter] = weakref.WeakSet()
        self.spectator_clients: List[asyncio.StreamWriter] = []
        doors = self.cfg["server"]
        self.name = clean_name(doors.get("name") or socket.gethostname().partition(".")[0])  # shown in lists of servers
        self.door = Door(str(doors.get("join_code") or ""), int(doors.get("max_players", MAX_PLAYERS)), int(doors.get("max_spectators", MAX_PLAYERS)))
        self._voxel_query: Optional[VoxelQuery] = None

        # ECS world and entity mappings
        self.ecs = ECSWorld()
        self.pid_to_entity: Dict[int, int] = {}
        self.entity_to_pid: Dict[int, int] = {}
        self.map_entities: List[int] = []
        self.flag_entities: Dict[int, int] = {}
        self.snapshot_builder = SnapshotBuilder(self.ecs)
        self.gs = GameStateView(self)

        # ---- Bullet world ----
        self._root = NodePath("world")
        self.world = BulletWorld()
        self.world.setGravity(Vec3(0, 0, -float(cfg["gameplay"]["gravity"])))

        self._static_nodes: List[NodePath] = []  # permanent static colliders
        self._char_np: Dict[int, NodePath] = {}  # pid -> NodePath (character)
        self._corpse_np: Dict[int, NodePath] = {}
        self._corpse_node: Dict[int, "BulletRigidBodyNode"] = {}
        self._corpse_until: Dict[int, float] = {}
        self._last_hitinfo: Dict[int, Tuple[Tuple[float,float,float], Tuple[float,float,float]]] = {}

        # Grenade state
        self.field = Field(now)  # smoke, and sensors
        self._grenades: Dict[int, Dict[str, Any]] = {}  # gid -> {owner, np, node, explode_at}
        self._next_gid: int = 1
        self._recent_explosions: List[Tuple[float, int, float, float, float]] = []  # when, which grenade, and where
        self._recent_effects: List[Dict[str, Any]] = []

        self._build_static_world()
        self.player_mover = PlayerMover(self.nav.solid, self.nav.cube, self.cfg["gameplay"])
        self.arena_features = ArenaFeatures(self.mapdata, self.player_mover.height)
        self.hearing: Optional[Hearing] = None  # for bots
        if server_cfg.get("bot", {}).get("hearing", True):
            self.hearing = Hearing(self.nav, float(self.cfg["gameplay"].get("run_speed", 7.0)), self.mapdata.capture_points or ())
        systems = self.game_mode.build_systems()
        self.movement_system = systems.movement
        self.combat_system = systems.combat
        self.collision_system = systems.collision
        self._pre_physics_systems = [sys for sys in systems.pre_physics if sys is not None]
        self._post_physics_systems = [sys for sys in systems.post_physics if sys is not None]

        self.reflexes = make_reflexes(server_cfg.get("bot", {}).get("reflexes"), self.nav, random)
        self._init_flag_entities()
        self.commander_desk: Optional[CommanderDesk] = None  # the mode is first
        self.game_mode.setup()
        bot_cfg = server_cfg.get("bot", {})
        self.lookouts: Dict[int, Optional[Lookout]] = {}  # for people, by pid
        self.people_see: Dict[int, int] = {}  # how many enemies
        self._next_look = 0.0
        self.commander_desk = CommanderDesk(self, bot_cfg.get("commanders") if self.game_mode.uses_commanders else None)

    def put_on_a_show(self) -> None:
        """Introduce the teams before a match, and cheer the winners after it, for whoever is there to see it."""
        wanted = self.cfg["server"].get("show") or {}
        if wanted.get("on", True) and isinstance(self.game_mode, CapturePointMode):
            self.show = Show(self, self.coming_back, wanted.get("records"))

    def _create_game_mode(self, server_cfg: Dict[str, Any]) -> GameMode:
        mode_spec = server_cfg.get("game_mode")
        mode_cls: Type[GameMode]
        if isinstance(mode_spec, str) and mode_spec.strip():
            mode_cls = self._resolve_game_mode_class(mode_spec.strip())
        elif self.mapdata.capture_points:  # the arena decides
            mode_cls = AssaultMode if self.mapdata.assault else CapturePointMode
        else:
            mode_cls = NeutralFlagGameMode
        return mode_cls(self, server_cfg)

    def _resolve_game_mode_class(self, spec: str) -> Type[GameMode]:
        if ":" in spec:
            module_name, class_name = spec.split(":", 1)
        else:
            parts = spec.rsplit(".", 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid game_mode specification '{spec}'")
            module_name, class_name = parts
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        if not isinstance(cls, type) or not issubclass(cls, GameMode):
            raise TypeError(f"Game mode '{spec}' is not a GameMode subclass")
        return cls

    def get_public_stats(self) -> Dict[str, Any]:
        """Return stats advertised to clients during discovery."""
        players = list(self.gs.players.values())
        total_players = len(players)
        human_players = sum(1 for p in players if not getattr(p, 'is_bot', False))
        bot_players = sum(1 for p in players if getattr(p, 'is_bot', False))
        active_players = sum(1 for p in players if getattr(p, 'alive', False))
        captures_to_win = int(self.cfg.get('server', {}).get('captures_to_win', 0))
        rounds_info = self.game_mode.snapshot(now())
        if rounds_info:
            captures_to_win = int(rounds_info.get('to_win', captures_to_win) or captures_to_win)
        stats: Dict[str, Any] = {
            'version': 1,
            'id': self.identity,
            'code': bool(self.door.code),
            'uptime': max(0.0, now() - self.start_time),
            'players': {
                'total': total_players,
                'humans': human_players,
                'bots': bot_players,
                'active': active_players,
                'max': self.door.players,
            },
            'match': {
                'in_progress': not bool(self.match_over),
                'winner': self.winner,
                'captures': {
                    'red': int(self.team_captures.get(TEAM_RED, 0)),
                    'blue': int(self.team_captures.get(TEAM_BLUE, 0)),
                    'to_win': captures_to_win,
                },
            },
        }
        if rounds_info and rounds_info.get('enabled'):
            stats['match']['rounds'] = {
                'red': int(self.team_captures.get(TEAM_RED, 0)),
                'blue': int(self.team_captures.get(TEAM_BLUE, 0)),
                'to_win': int(rounds_info.get('to_win', captures_to_win)),
                'phase': rounds_info.get('phase'),
            }
        stats['map'] = {'name': self.mapdata.name or Path(self.map_file).stem, 'arena_size': list(self.mapdata.bounds)}
        return stats

    # ---------- Physics world ----------
    def _attach_static_box(self, center: Tuple[float, float, float], size: Tuple[float, float, float], tag: str):
        hx, hy, hz = size[0]*0.5, size[1]*0.5, size[2]*0.5
        shape = BulletBoxShape(Vec3(hx, hy, hz))
        node = BulletRigidBodyNode(f"static_{tag}")
        node.addShape(shape)
        node.setMass(0.0)
        node.setIntoCollideMask(MASK_SOLID)  # <-- share mask with characters
        np = self._root.attachNewNode(node)
        np.setPos(center[0], center[1], center[2])
        self.world.attachRigidBody(node)
        np.setPythonTag("kind", "static")
        np.setPythonTag("tag", tag)
        self._static_nodes.append(np)
        entity = self.ecs.create_entity()
        self.map_entities.append(entity)
        self.ecs.add_component(entity, Position(x=center[0], y=center[1], z=center[2]))
        self.ecs.add_component(entity, CollisionBody(node=node, nodepath=np, tag=tag))
        return np

    def _voxel_origin_indices(self, cube_size: float) -> Tuple[int, int, int]:
        origin = [0, 0, 0]
        first = True
        for block in self.mapdata.blocks:
            indices = []
            for axis in range(3):
                idx = int(round((block.pos[axis] - 0.5 * cube_size) / cube_size))
                indices.append(idx)
            if first:
                origin = indices
                first = False
            else:
                for axis in range(3):
                    if indices[axis] < origin[axis]:
                        origin[axis] = indices[axis]
        return tuple(origin)

    def _build_static_world(self) -> None:
        """Build solid box colliders and the voxel lookup from the map.

        Boxes are merged across the whole map because characters catch on
        edges inside flat surfaces, so fewer edges means fewer snags.
        """
        if self._built:
            _, self.nav_graph, self._voxel_query, self.nav, self._kill_z, boxes = self._built
            self.nav.start_afresh()
            self._attach_boxes(boxes)
            return
        try:
            grid, registry, self.nav_graph = load_map_to_voxels(self.map_file)
        except Exception as exc:
            raise RuntimeError(f"[map] failed to load voxels: {exc}") from exc

        cube_size = float(getattr(self.mapdata, "cube_size", 1.0) or 1.0)
        ox, oy, oz = self._voxel_origin_indices(cube_size)

        solid_voxels: Set[Tuple[int, int, int]] = set()
        chunk_index = ChunkIndex(grid)
        for key in chunk_index.iter_chunk_keys():
            for x, y, z, block_id in chunk_index.iter_blocks_in_chunk(key):
                if block_id != 0 and getattr(registry.get(block_id), "opaque", True):
                    solid_voxels.add((x + ox, y + oy, z + oz))
        if not solid_voxels:
            raise RuntimeError("[map] map has no solid blocks")

        self._voxel_query = build_voxel_query(solid_voxels, cube_size)
        setattr(self.mapdata, "voxel_lookup", self._voxel_query)

        # Floors, and the ways between them, for spawns, dropped flags and bots.
        gameplay = self.cfg["gameplay"]
        self.nav = SurfaceNav(
            solid_voxels,
            cube_size,
            self.mapdata.pads,
            self.mapdata.portals,
            gravity=float(gameplay["gravity"]),
            run_speed=float(gameplay.get("run_speed", 7.0)),
            path=self.mapdata.path,
        )
        self.nav.limit_to(self.mapdata.places(), Path(self.map_file).stem)
        self.mapdata.surface_nav = self.nav
        self._kill_z = min(z for _, _, z in solid_voxels) * cube_size - 8.0

        boxes = merge_voxels(solid_voxels)
        self._attach_boxes(boxes)
        if self.built_arenas is not None:
            self.built_arenas[self.map_file] = (self.mapdata, self.nav_graph, self._voxel_query, self.nav, self._kill_z, boxes)
        print(f"[perf] static colliders built boxes={len(boxes)} voxels={len(solid_voxels)}")

    def _attach_boxes(self, boxes) -> None:
        cube_size = self.nav.cube
        for index, (low, high) in enumerate(boxes):
            center = tuple(0.5 * (lo + hi) * cube_size for lo, hi in zip(low, high))
            size = tuple((hi - lo) * cube_size for lo, hi in zip(low, high))
            self._attach_static_box(center, size, f"box_{index}")

    def _create_character(self, entity: int, pid: int, pos: Tuple[float, float, float]):
        """Give a player a solid body, for grenades and fallen players to bump into.

        It follows the player around: game/player_movement.py does the moving.
        """
        height = float(self.cfg["gameplay"]["player_height"])
        radius = float(self.cfg["gameplay"]["player_radius"])
        node = BulletRigidBodyNode(f"player_{pid}")
        node.addShape(self._make_character_shape(height, radius))
        node.setKinematic(True)
        node.setIntoCollideMask(MASK_SOLID)
        np = self._root.attachNewNode(node)
        np.setPos(*pos)
        np.setPythonTag("kind", "player")
        np.setPythonTag("pid", pid)
        self.world.attachRigidBody(node)
        self._char_np[pid] = np
        self.ecs.add_component(entity, CharacterBody(nodepath=np))

    def _make_character_shape(self, height: float, radius: float):
        mode = getattr(self, "_character_collider", "aabb")
        if mode == "capsule":
            cap_radius = max(0.05, radius)
            cylinder = max(0.0, height - 2.0 * cap_radius)
            return BulletCapsuleShape(cap_radius, cylinder, ZUp)

        half = Vec3(radius, radius, max(0.05, height * 0.5))
        return BulletBoxShape(half)

    def _remove_character(self, pid: int):
        np = self._char_np.pop(pid, None)
        if np is not None:
            self.world.removeRigidBody(np.node())
            np.removeNode()
        entity = self.pid_to_entity.get(pid)
        if entity is not None:
            self.ecs.remove_component(entity, CharacterBody)

    # ---------- Spawn helpers ----------
    def _point_inside_any_block(self, x: float, y: float, z: float, margin: float = 0.02) -> bool:
        if self._voxel_query is not None:
            return self._voxel_query.point_inside(x, y, z, margin)
        for b in self.mapdata.blocks:
            if aabb_contains(x, y, z, b.pos, b.size, margin):
                return True
        return False

    def _find_safe_spawn_near(self, base: Tuple[float, float, float], tries: int = 30) -> Tuple[float, float, float]:
        bx, by, bz = base
        inward = bx - math.copysign(0.01, bx)  # or a base on the edge of a cell is a metre further out for blue
        spots = []
        for x in range(-SPAWN_RADIUS, SPAWN_RADIUS + 1):
            for y in range(-SPAWN_RADIUS, SPAWN_RADIUS + 1):
                if x * x + y * y > SPAWN_RADIUS**2:
                    continue
                cell = self.nav.cell_at((inward + x, by + y, bz))
                spots.extend((cell[0], cell[1], z) for z in (cell[2], cell[2] + 1) if self.nav.is_open_floor(cell[:2], z))
        if spots:
            x, y, z = self.nav.point(random.choice(spots))
            return (x, y, z + 0.5 * float(self.cfg["gameplay"]["player_height"]) + 0.05)
        for r in [0.0, 2.5, 4.0, 5.5, 7.0]:
            for _ in range(max(1, tries // 5)):
                ang = random.uniform(0, 2*math.pi)
                x = bx + math.cos(ang) * r + random.uniform(-0.75, 0.75)
                y = by + math.sin(ang) * r + random.uniform(-0.75, 0.75)
                z = 1.2  # slightly above floor; gravity settles
                if not self._point_inside_any_block(x, y, z, margin=0.05):
                    return (x, y, z)
        return (bx, by, 1.5)

    def _init_flag_entities(self) -> None:
        self.flag_entities.clear()
        self.flag_views.clear()
        for team, spec in self._flag_initial.items():
            entity = self.ecs.create_entity()
            self.flag_entities[team] = entity
            home = spec.get("home_position", spec["position"])
            pos = Position(x=spec["position"][0], y=spec["position"][1], z=spec["position"][2])
            state = FlagState(
                team=team,
                at_base=bool(spec.get("at_base", True)),
                carried_by=spec.get("carried_by"),
                home_position=home,
                dropped_at_time=float(spec.get("dropped_at_time", 0.0)),
            )
            self.ecs.add_component(entity, pos)
            self.ecs.add_component(entity, state)
            self.flag_views[team] = FlagView(entity=entity, state=state, position=pos)

    # ---------- Rounds mode ----------
    # ---------- Players / bots ----------
    def assign_spawn(self, team: int) -> Tuple[float, float, float, float]:
        return self.game_mode.spawn_location(team)

    def add_player(self, name: str, is_bot: bool = False, team: Optional[int] = None) -> int:
        return self.game_mode.add_player(name, is_bot=is_bot, team=team)

    def remove_player(self, pid: int):
        player = self.player_views.get(pid)
        if player is not None:
            for team_flag, flag in self.gs.flags.items():
                if flag.carried_by == pid:
                    self._drop_flag(team_flag, player.x, player.y, player.z)
        self._remove_corpse(pid)
        if pid in self.clients:
            del self.clients[pid]
        if pid in self.inputs:
            del self.inputs[pid]
        if pid in self.bot_brains:
            del self.bot_brains[pid]
        for coord in self.squad_coordinators.values():
            coord.roles.pop(pid, None)
        self.bot_debug.pop(pid, None)
        self._remove_character(pid)
        entity = self.pid_to_entity.pop(pid, None)
        if entity is not None:
            self.entity_to_pid.pop(entity, None)
            self.ecs.remove_entity(entity)
        player_view = self.player_views.pop(pid, None)
        if player_view is not None:
            print(f"[leave] {'bot ' if player_view.is_bot else ''}pid={pid} name={player_view.name}")

    def _remove_spectator(self, writer: asyncio.StreamWriter) -> None:
        try:
            self.spectator_clients.remove(writer)
        except ValueError:
            pass

    def sit_out(self, pid: int) -> None:
        """Take a player who has just joined out of the round that is going on."""
        p, health = self.gs.players[pid], self.ecs.get_component(self.pid_to_entity[pid], Health)
        p.alive = health.alive = False
        p.respawn_at = health.respawn_at = math.inf
        health.hp = 0
        self._remove_character(pid)

    def respawn_player(self, pid: int):
        self.game_mode.respawn_player(pid)

    # ---------- Game mechanics ----------
    def _flag_home_pos(self, fl: FlagView) -> Tuple[float, float, float]:
        """Return the home stand position for a flag (team or neutral)."""
        if fl.team == TEAM_RED:
            return self.mapdata.red_flag_stand
        if fl.team == TEAM_BLUE:
            return self.mapdata.blue_flag_stand
        stands = getattr(self.mapdata, "flag_stands", None)
        if stands:
            return stands[fl.team - TEAM_NEUTRAL]
        return getattr(self.mapdata, "neutral_flag_stand", (0.0, 0.0, 0.0))

    def run_from_base(self) -> float:
        """Return how many seconds it takes to run from a base to the flag's stand, on average."""
        stand, ways = getattr(self.mapdata, "neutral_flag_stand", (0.0, 0.0, 0.0)), []
        for base in (self.mapdata.red_base, self.mapdata.blue_base):
            stops = [base, *(step.pos for step in self.nav.route(base, stand)), stand]
            ways.append(sum(math.dist(a, b) for a, b in zip(stops, stops[1:])))
        return 0.5 * sum(ways) / float(self.cfg["gameplay"].get("run_speed", 7.0))

    def _drop_flag(self, team_flag: int, x: float, y: float, z: float):
        fl = self.gs.flags[team_flag]
        fl.carried_by = None
        floor = self.nav.floor_below(x, y, z)
        if self.game_mode.flag_return_seconds() <= 0.0 or floor is None:  # lost over a drop
            fl.at_base, fl.dropped_at_time = True, 0.0
            fl.x, fl.y, fl.z = self._flag_home_pos(fl)
            return
        fl.at_base = False
        fl.x, fl.y, fl.z = x, y, floor
        fl.dropped_at_time = now()

    def within_reach(self, p: PlayerView, spot: Tuple[float, float, float], radius: float) -> bool:
        """Return True if a player is close enough to a flag or base, on the same level."""
        feet = p.z - 0.5 * float(self.cfg["gameplay"]["player_height"])
        return math.hypot(p.x - spot[0], p.y - spot[1]) <= radius and abs(feet - spot[2]) <= OBJECTIVE_REACH_Z

    def move_player(self, pid: int, x: float, y: float, z: float) -> None:
        """Place a player somewhere else at once, keeping their speed."""
        p = self.gs.players[pid]
        p.x, p.y, p.z = x, y, z
        self._char_np[pid].setPos(x, y, z)

    def add_effect(self, kind: str, pos: Tuple[float, float, float]) -> None:
        """Tell clients to show a launch or portal flash."""
        effect = {"kind": kind, "x": pos[0], "y": pos[1], "z": pos[2]}
        self._recent_effects.append(effect)
        if self.hearing is not None:
            self.hearing.effect(effect)

    def take_effects(self) -> List[Dict[str, Any]]:
        """Return the flashes to show since this was last called."""
        effects, self._recent_effects = self._recent_effects, []
        return effects

    def _pickup_try(self, p: PlayerView):
        for team_flag, fl in self.gs.flags.items():
            # Returning own flag (legacy two-flag CTF) — not applicable for neutral flag
            if team_flag in (TEAM_RED, TEAM_BLUE) and team_flag == p.team:
                if (not fl.at_base) and fl.carried_by is None and self.within_reach(p, (fl.x, fl.y, fl.z), FLAG_RETURN_RADIUS):
                    fl.at_base = True
                    fx, fy, fz = self._flag_home_pos(fl)
                    fl.x, fl.y, fl.z = fx, fy, fz
                    fl.dropped_at_time = 0.0
                    p.defences += 1
                continue

            if fl.carried_by is not None or fl.away_until > now():
                continue
            if self.game_mode.handle_flag_touch(p, team_flag, fl):
                continue
            if fl.at_base:
                fx, fy, fz = self._flag_home_pos(fl)
            else:
                fx, fy, fz = fl.x, fl.y, fl.z
            if self.within_reach(p, (fx, fy, fz), FLAG_PICKUP_RADIUS):
                fl.carried_by = p.pid
                fl.at_base = False
                fl.x, fl.y, fl.z = p.x, p.y, p.z + 0.8
                # Track on player so bots/clients can react
                try:
                    p.carrying_flag = team_flag
                except Exception:
                    pass
                # Log message feed: picked up flag
                try:
                    self.messagefeed.append({
                        "t": now(),
                        "event": "pickup",
                        "actor": p.pid,
                        "actor_name": p.name,
                    })
                except Exception:
                    pass

    def _carry_flags_update(self):
        for team_flag, fl in self.gs.flags.items():
            if fl.carried_by and fl.carried_by in self.gs.players:
                carrier = self.gs.players[fl.carried_by]
                fl.x, fl.y, fl.z = carrier.x, carrier.y, carrier.z + FLAG_CARRY_HEIGHT
                # Keep player's carrying_flag in sync (helps bot behavior)
                if getattr(carrier, "carrying_flag", None) != team_flag:
                    carrier.carrying_flag = team_flag

    def _dropped_flags_auto_return(self):
        ttl = self.game_mode.flag_return_seconds()
        t = now()
        for fl in self.gs.flags.values():
            if fl.away_until and t >= fl.away_until:
                fl.away_until = 0.0
                self.messagefeed.append({"t": t, "event": "flag_back"})
            if (not fl.at_base) and (fl.carried_by is None) and fl.dropped_at_time > 0.0:
                if (t - fl.dropped_at_time) >= ttl:
                    fl.at_base = True
                    fl.dropped_at_time = 0.0
                    fx, fy, fz = self._flag_home_pos(fl)
                    fl.x, fl.y, fl.z = fx, fy, fz

    def _check_captures(self):
        self.game_mode.check_objectives()

    def _spawn_grenade(self, owner: PlayerView, power: float, gadget: str = BLAST):
        """Throw a gadget. All of them fly like a grenade, and differ in what comes of it."""
        rules = rules_for_gadget(self.cfg["gameplay"], gadget)
        gid = self._next_gid
        self._next_gid += 1
        # It starts at eye height, in front of the thrower.
        eye = (owner.x, owner.y, owner.z + EYES * float(self.cfg["gameplay"]["player_height"]))
        hx, hy = heading_forward_xy(owner.yaw_rad)
        solid, cube = (self._voxel_query.solid, self._voxel_query.cube) if self._voxel_query is not None else ((), 1.0)
        start = out_of_hand(solid, cube, eye, (eye[0] + hx * AHEAD, eye[1] + hy * AHEAD, eye[2]))
        fx, fy, fz = forward_vector(owner.yaw_rad, owner.pitch_rad)
        base = float(self.cfg["gameplay"].get("grenade_throw_speed", 15.0))
        max_charge = float(self.cfg["gameplay"].get("grenade_max_charge", 1.5))
        speed = base * min(1.0, power / max_charge)
        up = float(self.cfg["gameplay"].get("grenade_lob_speed", 5.0))
        ball = Ball(solid, cube, start, (fx * speed + owner.vx, fy * speed + owner.vy, fz * speed + up + owner.vz), float(self.cfg["gameplay"].get("gravity", 9.81)))
        fuse = float(rules.get("grenade_fuse", 3.0))
        entity = self.ecs.create_entity()
        self.ecs.add_component(entity, Position(x=start[0], y=start[1], z=start[2]))
        self.ecs.add_component(
            entity,
            Projectile(
                owner_pid=owner.pid,
                speed=speed,
                damage=float(self.cfg["gameplay"].get("grenade_damage", 0.0)),
                ttl=fuse,
                spawn_time=now(),
            ),
        )
        self._grenades[gid] = {"owner": owner.pid, "ball": ball, "steps": steps_in(fuse), "waiting": 0.0, "explode_at": now() + fuse, "entity": entity, "gadget": gadget}
        print(f'[grenade] spawn gid={gid} owner={owner.pid} power={power:.2f} {gadget}')

    def _blast_reaches(self, origin: Tuple[float, float, float], player: PlayerView) -> bool:
        """Return True if the player's head, body or feet are not behind a wall."""
        if self._voxel_query is None:
            return True
        height = float(self.cfg["gameplay"]["player_height"])
        return any(
            not self._voxel_query.ray_hits_solid(origin, (player.x, player.y, player.z + offset * height))
            for offset in (0.3, 0.0, -0.4)
        )

    def explosions(self) -> List[Tuple[float, int, float, float, float]]:
        """Return the grenades that went off lately: when, which, and where. Long enough for every client to hear of them."""
        self._recent_explosions = [e for e in self._recent_explosions if now() - e[0] < 0.5]
        return self._recent_explosions

    def clear_grenades(self) -> None:
        """Take away those that have not gone off, before a new round."""
        for g in self._grenades.values():
            self.ecs.remove_entity(g["entity"])
        self._grenades.clear()
        self.field.clear()

    def thrown(self) -> List[Grenade]:
        """Return the grenades in the air or on the floor, for bots."""
        out = []
        for gid, g in self._grenades.items():
            owner = self.gs.players.get(g["owner"])
            if owner is not None:
                seen = g.get("seen")
                if seen is None:
                    seen = g["seen"] = Grenade(gid, owner.team, owner.pid, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), g["explode_at"], g["gadget"])
                seen.spot, seen.speed = g["ball"].at, g["ball"].speed
                out.append(seen)
        return out

    def _update_grenades(self, dt: float = 0.0):
        """Move what has been thrown, and see to what goes off. All take the same steps, however long a tick is."""
        radius = float(self.cfg["gameplay"].get("grenade_radius", 5.0))
        tnow = now()
        remove = []
        for gid, g in list(self._grenades.items()):
            g["waiting"] += dt
            steps = min(g["steps"], int(g["waiting"] / STEP + 1e-6))
            if steps:
                g["ball"].go(steps)
                g["steps"], g["waiting"] = g["steps"] - steps, g["waiting"] - steps * STEP
            if g["steps"] <= 0:
                pos = Point3(*g["ball"].at)
                self._tell_who_noticed(g, (float(pos.x), float(pos.y), float(pos.z)))
                if g["gadget"] != BLAST:
                    self._leave(gid, g, (float(pos.x), float(pos.y), float(pos.z)))
                    remove.append(gid)
                    continue
                thrown_by = self.gs.players.get(g["owner"])
                self.field.blast(thrown_by.team if thrown_by else None, (pos.x, pos.y, pos.z), radius, self._in_sight)
                for pid, pl in self.gs.players.items():
                    if not pl.alive or pid == g["owner"]:
                        continue
                    thrower = self.gs.players.get(g["owner"])
                    friendly_fire = bool(self.cfg["server"].get("friendly_fire", False))
                    if thrower and pl.team == thrower.team and not friendly_fire:
                        continue
                    dx, dy, dz = pl.x - pos.x, pl.y - pos.y, pl.z - pos.z
                    dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                    if dist <= radius and self._blast_reaches((pos.x, pos.y, pos.z), pl):
                        if thrower is not None:
                            self.ecs.get_component(self.pid_to_entity[g["owner"]], PlayerStats).landed += 1
                        if not self._blast(pid):
                            continue
                        k = float(self.cfg["gameplay"].get("grenade_knockback", 3.0))
                        self._handle_player_death(pid, attacker=g["owner"], hit_point=(pl.x, pl.y, pl.z), shot_dir=(dx, dy, dz), cause="grenade", impulse_mult=k)
                        print(f'[grenade] kill gid={gid} victim={pid} by={g["owner"]}')
                self._recent_explosions.append((tnow, gid, float(pos.x), float(pos.y), float(pos.z)))
                remove.append(gid)
        self.field.update(list(self.gs.players.values()), self._in_sight, report_enemy)
        for gid in remove:
            entity = self._grenades[gid].get("entity")
            if entity is not None:
                self.ecs.remove_entity(entity)
            del self._grenades[gid]

    def _tell_who_noticed(self, g: Dict[str, Any], at: Tuple[float, float, float]) -> None:
        """Blasts and smoke are hard to miss. A sensor is quiet, so somebody has to see it."""
        owner = self.gs.players.get(g["owner"])
        if owner is None:
            return
        other, above = TEAM_BLUE if owner.team == TEAM_RED else TEAM_RED, (at[0], at[1], at[2] + 0.5)
        if g["gadget"] != SENSOR or any(p.team == other and p.alive and math.dist((p.x, p.y, p.z), at) < SENSOR_NOTICED and self._in_sight((p.x, p.y, p.z), above) for p in self.gs.players.values()):
            self.field.notice(other, g["gadget"], at)

    def _leave(self, gid: int, g: Dict[str, Any], at: Tuple[float, float, float]) -> None:
        """Turn a gadget that is not for blasting into what it leaves behind."""
        rules, owner = rules_for_gadget(self.cfg["gameplay"], g["gadget"]), self.gs.players.get(g["owner"])
        floor = self.nav.floor_below(*at) if self.nav is not None else None
        floor = at[2] - 0.2 if floor is None else floor
        if g["gadget"] == SMOKE:
            self.field.add_smoke(gid, (at[0], at[1], floor + 0.3 * float(rules.get("smoke_radius", 4.5))), rules)
        elif g["gadget"] == SENSOR and owner is not None:
            self.field.add_sensor(gid, owner.team, owner.pid, (at[0], at[1], floor + STANDS), rules)

    def _in_sight(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
        """Return whether no block is between two places."""
        return self._voxel_query is None or open_between(self._voxel_query.solid, self._voxel_query.cube, a, b)

    # ---------- Input & per-tick ----------
    MAX_QUEUED_SHOTS = 4

    def apply_client_input(self, pid: int, data: Dict[str, Any]) -> None:
        """Merge a client input message into the player's current input.

        Several messages can arrive between ticks, so shots are queued instead
        of being merged; otherwise the next message would overwrite them.
        """
        if isinstance(data, dict) and data.get("blaster") is not None:
            self.want_blaster(pid, data["blaster"])
        if isinstance(data, dict) and data.get("gadget") is not None:
            self.want_gadget(pid, data["gadget"])
        current = self.inputs.setdefault(pid, {})
        current.update(sanitize_input(data))
        fire = bool(current.pop("fire", False))
        fire_t = current.pop("fire_t", None)
        number = current.pop("shot", None)
        entity = self.pid_to_entity.get(pid)
        comp = self.ecs.get_component(entity, ECSPlayerInput) if entity is not None else None
        if comp is None:
            return
        if isinstance(data, dict) and "moves" in data:
            if comp.moves is None:
                comp.moves = MoveQueue(now())
            comp.moves.add(data["moves"], now())
        if not fire or len(comp.shots) >= self.MAX_QUEUED_SHOTS:
            return
        received_at = now()
        comp.shots.append(
            QueuedShot(
                yaw=float(current.get("yaw", comp.yaw)),
                pitch=float(current.get("pitch", comp.pitch)),
                fire_timestamp=float(received_at if fire_t is None else fire_t),
                received_at=received_at,
                number=None if number is None else int(number),
            )
        )

    def want_blaster(self, pid: int, blaster: Any) -> None:
        """Note which blaster someone wants. They get it at once if that is allowed just now, or else on coming back."""
        entity = self.pid_to_entity.get(pid)
        info = self.ecs.get_component(entity, PlayerInfo) if entity is not None else None
        if info is None or blaster not in BLASTERS:
            return
        if info.wants != blaster:
            info.wants, info.asked_at = blaster, now()
        if self.game_mode.may_change_blaster(pid):
            self.game_mode.share_out_blasters(info.team)

    def want_gadget(self, pid: int, gadget: Any) -> None:
        """Note which gadget someone wants. They get it when they could get another blaster."""
        entity = self.pid_to_entity.get(pid)
        info = self.ecs.get_component(entity, PlayerInfo) if entity is not None else None
        if info is None or gadget not in allowed_gadgets(self.cfg["gameplay"]):
            return
        info.wants_gadget = gadget
        if self.game_mode.may_change_blaster(pid):
            self.ecs.get_component(entity, Weapon).gadget = gadget

    def _sync_inputs_to_ecs(self):
        now_t, holds_fire = now(), not self.game_mode.may_shoot()
        for pid, entity in list(self.pid_to_entity.items()):
            frozen = self.game_mode.frozen(pid)
            comp = self.ecs.get_component(entity, ECSPlayerInput)
            if comp is None:
                comp = ECSPlayerInput()
                self.ecs.add_component(entity, comp)

            if comp.moves is not None and (frozen or not self.gs.players[pid].alive):
                comp.moves.skip_all(now_t)  # or they would be carried out on coming back
            data = self.inputs.get(pid, {})
            comp.mx = float(data.get("mx", 0.0))
            comp.mz = float(data.get("mz", 0.0))
            comp.yaw = float(data.get("yaw", comp.yaw))
            comp.pitch = float(data.get("pitch", comp.pitch))
            comp.fire = bool(data.get("fire", False))
            comp.jump = bool(data.get("jump", False))
            # Nobody gets any lower by crouching yet, so it is walking for now.
            comp.crouch, comp.walk = False, bool(data.get("walk", False) or data.get("crouch", False))
            comp.grenade_charge = float(data.get("grenade", 0.0))
            if comp.grenade_charge:
                data["grenade"] = 0.0  # one throw, whether or not there is a grenade for it
            if frozen:
                comp.mx = comp.mz = 0.0
                comp.jump = False
            if frozen or holds_fire:
                comp.grenade_charge, comp.fire = 0.0, False
                comp.shots.clear()

    def _process_system_events(self) -> None:
        if self.combat_system.beam_events:
            self.recent_beams.extend(self.combat_system.beam_events)
            for b in self.combat_system.beam_events if self.field.sensors else ():
                self.field.shot(b["team"], (b["sx"], b["sy"], b["sz"]), (b["ex"], b["ey"], b["ez"]))
            if self.hearing is not None:
                self.hearing.shots(self.combat_system.beam_events)

        for req in self.combat_system.grenade_requests:
            owner = self.gs.players.get(req.owner_pid)
            if owner is None:
                continue
            if not owner.alive:
                continue
            self._spawn_grenade(owner, req.power, req.gadget)

        for event in self.combat_system.hit_events:
            victim_pid = self.entity_to_pid.get(event.victim_entity)
            if victim_pid is None:
                continue
            attacker_pid = self.entity_to_pid.get(event.attacker_entity) if event.attacker_entity is not None else None
            if not event.out:
                self._feel_hit(victim_pid, attacker_pid, event.cost)
                continue
            self._handle_player_death(
                victim_pid,
                attacker=attacker_pid,
                hit_point=event.hit_point,
                shot_dir=event.shot_dir,
                cause=event.cause,
            )

    def _feel_hit(self, victim_pid: int, attacker_pid: Optional[int], cost: float = 1.0) -> None:
        """Let a robot that can take more know where a shot came from."""
        attacker = self.gs.players.get(attacker_pid)
        if attacker is None:
            return
        report_enemy(self.gs.players[victim_pid].team, attacker, now())
        brain = self.bot_brains.get(victim_pid)
        if brain is not None:
            brain.hit_from = ((attacker.x, attacker.y, attacker.z), now())

    def _blast(self, pid: int) -> bool:
        """Take off what a grenade costs, and return whether that was the last of it."""
        health = self.ecs.get_component(self.pid_to_entity[pid], Health)
        health.hp = whole(health.hp - max(1, int(self.cfg["gameplay"].get("grenade_hits", health.max_hp))))
        return health.hp <= 0

    def _handle_player_death(self, victim_pid: int, attacker: Optional[int] = None,
                             hit_point: Optional[Tuple[float,float,float]] = None,
                             shot_dir: Optional[Tuple[float,float,float]] = None,
                             cause: str = "beam",
                             impulse_mult: float = 1.0):
        v = self.gs.players.get(victim_pid)
        if not v:
            return

        entity = self.pid_to_entity.get(victim_pid)
        pos_comp = self.ecs.get_component(entity, Position) if entity is not None else None
        health_comp = self.ecs.get_component(entity, Health) if entity is not None else None
        death_time = now()
        respawn_delay = float(self.cfg["server"].get("respawn_seconds", 0.0))
        respawn_time = death_time + respawn_delay
        if self.game_mode.respawns_locked():
            respawn_time = float('inf')
        if health_comp:
            health_comp.alive = False
            health_comp.hp = 0
            health_comp.respawn_at = respawn_time

        px = pos_comp.x if pos_comp else v.x
        py = pos_comp.y if pos_comp else v.y
        pz = pos_comp.z if pos_comp else v.z
        v.x, v.y, v.z = px, py, pz

        # Stat updates
        v.outs += 1
        if attacker is not None and attacker in self.gs.players:
            self.gs.players[attacker].tags += 1

        # Mark dead + schedule respawn (unchanged)
        v.alive = False
        v.respawn_at = respawn_time

        # --- Killfeed (unchanged) ---
        try:
            a = self.gs.players.get(attacker) if attacker is not None else None
            evt = {
                "t": death_time,
                "attacker": attacker,
                "attacker_name": (a.name if a else "World"),
                "victim": victim_pid,
                "victim_name": v.name,
                "cause": cause,
            }
            self.killfeed.append(evt)
            max_keep = int(self.cfg.get("hud", {}).get("killfeed_max", 6)) * 3
            max_keep = max(12, max_keep)
            if len(self.killfeed) > max_keep:
                self.killfeed = self.killfeed[-max_keep:]
        except Exception as e:
            print(e)

        # Drop any carried flag where they are and clear player carry state
        for team_flag, fl in self.gs.flags.items():
            if fl.carried_by == victim_pid:
                self._drop_flag(team_flag, px, py, pz)
                try:
                    v.carrying_flag = None
                except Exception:
                    pass
                # Log message feed: dropped flag
                try:
                    self.messagefeed.append({
                        "t": death_time,
                        "event": "drop",
                        "actor": victim_pid,
                        "actor_name": v.name,
                    })
                except Exception:
                    pass

        # The player becomes a loose body that falls over
        self._remove_character(victim_pid)

        pr = float(self.cfg["gameplay"]["player_radius"])
        ph = float(self.cfg["gameplay"]["player_height"])
        rag = self.cfg.get("ragdoll", {})
        mass = float(rag.get("mass_kg", 75.0))
        fric = float(rag.get("friction", 0.9))
        rest = float(rag.get("restitution", 0.05))
        ldmp = float(rag.get("linear_damping", 0.04))
        admp = float(rag.get("angular_damping", 0.05))
        Jmag = float(rag.get("knockback_impulse", 140.0)) * impulse_mult  # N·s

        # Box roughly matching player hull (axis-aligned for simplicity)
        shape = BulletBoxShape(Vec3(pr, pr, 0.5 * ph))
        rb = BulletRigidBodyNode(f"corpse-{victim_pid}")
        rb.setMass(mass)
        rb.addShape(shape)
        rb.setFriction(fric)
        rb.setRestitution(rest)
        rb.setLinearDamping(ldmp)
        rb.setAngularDamping(admp)
        rb.setIntoCollideMask(MASK_SOLID)

        np = self._root.attachNewNode(rb)
        np.setPos(px, py, pz)  # v.z is the player center in this codebase
        np.setPythonTag("kind", "corpse")
        np.setPythonTag("pid", victim_pid)

        self._corpse_np[victim_pid] = np
        if self.headless:
            return  # nobody sees them fall over
        self.world.attachRigidBody(rb)
        self._corpse_node[victim_pid] = rb
        self._corpse_until[victim_pid] = death_time + BODY_SECONDS

        # Apply impulse at impact point to blast backward
        if hit_point is not None and shot_dir is not None:
            # Blast AWAY from the shooter (along shot_dir), not toward them
            dx, dy, dz = shot_dir
            L = max(1e-6, math.sqrt(dx*dx + dy*dy + dz*dz))
            jx, jy, jz = (dx / L * Jmag, dy / L * Jmag, dz / L * Jmag)

            # Lever arm from COM to the actual hit point (world space)
            rel = Point3(hit_point[0], hit_point[1], hit_point[2]) - np.getPos()

            # Apply linear impulse at contact offset; Bullet induces spin via r × J
            rb.applyImpulse(Vec3(jx, jy, jz), rel)

            # Base torque from off-center hit
            tau = Vec3(rel).cross(Vec3(jx, jy, jz))

            # Add a small twist perpendicular to the beam to guarantee visible rotation
            axis = Vec3(dx, dy, dz).cross(Vec3(0, 0, 1))
            if axis.length_squared() < 1e-6:
                axis = Vec3(1, 0, 0)
            axis.normalize()

            rb.applyTorqueImpulse(tau)
        else:
            # (keep your existing fallback block)
            ax, ay, az = (self.gs.players[attacker].x, self.gs.players[attacker].y, self.gs.players[attacker].z) if attacker in self.gs.players else (v.x, v.y - 1.0, v.z)
            dx, dy, dz = (v.x - ax, v.y - ay, max(0.2, v.z - az))
            L = max(1e-6, math.sqrt(dx*dx + dy*dy + dz*dz))
            rb.applyImpulse(Vec3(dx / L * Jmag, dy / L * Jmag, dz / L * Jmag), Point3(0, 0, 0))
            spin = 0.25 * Jmag
            rb.applyTorqueImpulse(Vec3(
                random.uniform(-spin, spin),
                random.uniform(-spin, spin),
                random.uniform(-spin, spin)
            ))

    def _sync_corpses(self) -> None:
        """Copy ragdoll body positions into ECS so snapshots follow them."""
        for pid, np in list(self._corpse_np.items()):
            if np.getZ() < self._kill_z:  # over the wall and gone
                self._remove_corpse(pid)
                continue
            if pid in self._corpse_node and now() >= self._corpse_until[pid]:  # nobody sees it any more, so nothing may bounce off it. It stays where it is
                self.world.removeRigidBody(self._corpse_node.pop(pid))
            pos = self.ecs.get_component(self.pid_to_entity.get(pid), Position)
            if pos is not None:
                pos.x, pos.y, pos.z = (float(v) for v in np.getPos())

    def _remove_corpse(self, pid: int):
        self._corpse_until.pop(pid, None)
        rb = self._corpse_node.pop(pid, None)
        np = self._corpse_np.pop(pid, None)
        if rb is not None:
            try:
                self.world.removeRigidBody(rb)
            except Exception:
                pass
        if np is not None:
            np.removeNode()

    # ---------- Snapshots ----------
    def _trim_old_beams(self):
        vis_cfg = self.cfg.get("laser_visual", {})
        speed = float(vis_cfg.get("projectile_speed_mps", 1200.0))
        fade  = float(vis_cfg.get("fadeout_s", 0.12))

        now_t = now()
        alive = []
        for b in self.recent_beams:
            # compute length if older servers haven't added "len" yet
            L = b.get("len")
            if L is None:
                dx = b["ex"] - b["sx"]; dy = b["ey"] - b["sy"]; dz = b["ez"] - b["sz"]
                L = math.sqrt(dx*dx + dy*dy + dz*dz)
            ttl = (L / max(1e-6, speed)) + fade
            if (now_t - b["t"]) <= ttl:
                alive.append(b)
        self.recent_beams = alive

    def build_snapshot(self) -> Dict[str, Any]:
        self._trim_old_beams()
        now_t = now()

        grenades: List[Dict[str, Any]] = []
        for gid, g in self._grenades.items():
            pos = Point3(*g["ball"].at)
            owner_pid = g["owner"]
            owner_view = self.player_views.get(owner_pid)
            team = owner_view.team if owner_view else TEAM_RED
            grenades.append(
                {
                    "id": gid,
                    "team": team,
                    "kind": g["gadget"],
                    "x": float(pos.x),
                    "y": float(pos.y),
                    "z": float(pos.z),
                }
            )

        explosions = [
            {"id": gid, "x": x, "y": y, "z": z} for (_, gid, x, y, z) in self.explosions()
        ]

        corpse_angles: Dict[int, Tuple[float, float, float]] = {}
        for pid, np in self._corpse_np.items():
            try:
                h, p, r = np.getHpr()
                corpse_angles[pid] = (float(h), float(p), float(r))
            except Exception:
                continue

        hud_cfg = self.cfg.get("hud", {})
        ttl = float(hud_cfg.get("killfeed_ttl", 4.0))
        kmax = int(hud_cfg.get("killfeed_max", 6))
        feed = [e for e in self.killfeed if (now_t - float(e.get("t", 0.0))) <= ttl]
        feed = feed[-kmax:]
        messages = [m for m in self.messagefeed if (now_t - float(m.get("t", 0.0))) <= ttl]
        messages = messages[-kmax:]

        snapshot = self.snapshot_builder.build(
            now_t=now_t,
            beams=self.recent_beams,
            grenades=grenades,
            explosions=explosions,
            killfeed=feed,
            messages=messages,
            team_captures=self.team_captures,
            match_over=self.match_over,
            winner=self.winner,
            corpse_angles=corpse_angles,
            rounds=self.game_mode.snapshot(now_t),
            bot_debug=self.bot_debug,
            teams_state=self.game_mode.team_snapshot(),
        )
        self.sent_updates.add(now_t, snapshot["players"])
        for p in snapshot["players"]:
            p.update(self.rating(p["pid"]))
            if not self.gs.players[p["pid"]].is_bot:
                p["human"] = True  # so that friends find each other
        show = self.show.snapshot(now_t) if self.show is not None else None
        if show is not None:
            snapshot["show"] = show
            if show["kind"] == "intro":  # what they will have is their secret
                for p in snapshot["players"]:
                    p["blaster"] = PULSE
        if self._match_restart_at is not None:
            snapshot["match_restart_in"] = max(0.0, self._match_restart_at - now_t)
        snapshot["effects"] = self.take_effects()
        snapshot.update(self.field.snapshot())
        leaders = self.commander_desk.commanders if self.commander_desk is not None else {}
        snapshot["commanders"] = {team: getattr(leaders.get(team), "name", None) for team in (TEAM_RED, TEAM_BLUE)}

        return snapshot

    def rating(self, pid: int) -> Dict[str, Any]:
        """Return how strong a player is, to show to those who want to know, or nothing if that is not known.

        Robots are as strong as their skill makes them, which was measured in attack and defend. People have a rating only on the ladder.
        """
        brain = self.bot_brains.get(pid)
        if brain is None or not self.mapdata.assault:
            return {}
        return {"rating": round(robot_rating(brain.skill))}

    def own_state(self, pid: int) -> Optional[Dict[str, Any]]:
        """Return what a client needs to predict its own player, or None while they cannot move."""
        entity = self.pid_to_entity.get(pid)
        comp = self.ecs.get_component(entity, ECSPlayerInput) if entity is not None else None
        if comp is None or comp.moves is None or not self.gs.players[pid].alive or self.game_mode.frozen(pid):
            return None
        weapon = self.ecs.get_component(entity, Weapon)
        return {
            **own_state(
                comp.moves, self.ecs.get_component(entity, ECSPosition), self.ecs.get_component(entity, ECSPhysics)
            ),
            "shot": weapon.last_number,
            "ammo": weapon.shots_remaining,
        }

    # ---------- Networking ----------
    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        addr = writer.get_extra_info("peername")
        address = str(addr[0]) if addr else ""
        if not self.door.knock(address):
            writer.transport.abort()
            return
        listener = Listener(reader)
        try:
            hello = await asyncio.wait_for(listener.read(), self.door.PATIENCE)
        except Exception as e:
            print(f"[client] {addr} bad hello: {e!r}")
            hello = {}
        finally:
            self.door.answered(address)
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            try:
                if isinstance(hello, dict) and hello.get("type") == "info":
                    await send_json(writer, {"type": "info", "map": Path(self.map_file).stem, "theme": self.cfg.get("theme"),
                                             "name": self.name, "stats": self.get_public_stats()})
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass  # they are gone already
            return

        spectator = bool(hello.get("spectator"))
        name = clean_name(hello.get("name"))
        link = Link(writer, repr(name), bool(hello.get("packed")))
        if self.show is not None and hello.get("show_seen"):
            self.show.seen_before.add(writer)
        refusal = self.door.refusal(hello, len(self.clients), len(self.spectator_clients))
        if refusal is not None:
            print(f"[client] {addr} refused: {refusal}")
            link.write(json.dumps({"type": "refused", "why": refusal}))
            writer.close()
            return
        self.links[writer] = link
        try:
            await self._play_or_watch(listener, link, hello, name, spectator)
        finally:
            self.links.pop(writer, None)
            if self.show is not None:
                self.show.seen_before.discard(writer)

    def _let_in(self, hello: Dict[str, Any], name: str) -> Optional[int]:
        """Make a player for someone at the door, and return their number, or None if they have no business here."""
        return self.add_player(name, is_bot=False)

    async def _play_or_watch(self, listener: Listener, link: Link, hello: Dict[str, Any], name: str, spectator: bool) -> None:
        writer = link.writer
        addr = writer.get_extra_info("peername")
        if spectator:
            self.spectator_clients.append(writer)
            link.write(json.dumps({"type": "welcome", "pid": None, "team": None, "spectator": True}))
            try:
                while True:
                    msg = await listener.read()
                    if not msg:
                        break
                    link.heard(msg)
                    self._note_wishes(writer, msg)
            except Exception as e:
                print(f"[spectator] {addr} error: {e}")
            finally:
                self._remove_spectator(writer)
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass
            return

        pid = self._let_in(hello, name)
        if pid is None:
            link.write(json.dumps({"type": "refused", "why": "code"}))
            writer.close()
            return
        self.clients[pid] = writer
        try:
            self.ecs.get_component(self.pid_to_entity[pid], PlayerInfo).hat = clean_choice(hello.get("hat"))
            link.write(json.dumps({"type": "welcome", "pid": pid, "team": self.gs.players[pid].team, "spectator": False,
                                   "gameplay": self.cfg["gameplay"], "friendly_fire": bool(self.cfg["server"].get("friendly_fire", False))}))
            while True:
                msg = await listener.read()
                if not msg:
                    break
                p = self.gs.players.get(pid)
                link.heard(msg, f" at ({p.x:.1f}, {p.y:.1f}, {p.z:.1f})" if p is not None else "")
                self._note_wishes(writer, msg)
                if msg.get("type") == "input":
                    self.apply_client_input(pid, msg.get("data", {}))
                    p = self.gs.players.get(pid)
                    t = finite(msg.get("time"))
                    if p is not None and t is not None:
                        p.ping_ms = max(0.0, min(9999.0, (now() - t) * 1000.0))
        except Exception as e:
            print(f"[client] {addr} error: {e}")
        finally:
            self.remove_player(pid)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _note_wishes(self, writer: asyncio.StreamWriter, msg: Dict[str, Any]) -> None:
        """Remember who has seen enough of the show, and who wants to see what the bots are thinking. That is half of every update."""
        if msg.get("type") == "skip" and self.show is not None:
            self.show.skip(writer)
        if msg.get("type") == "bot_debug":
            (self._bot_debug_viewers.add if msg.get("on") else self._bot_debug_viewers.discard)(writer)

    def _send_update(self, writer: asyncio.StreamWriter, shared: str, extra: Dict[str, Any], stamp: float) -> bool:
        """Send a client the latest. Returns False once it is gone."""
        try:
            if self.links[writer].send_update(shared, extra, stamp):
                return True
        except Exception:
            pass
        writer.transport.abort()  # what is still to be sent will never arrive
        return False

    def _note_link(self, pid: int, writer: asyncio.StreamWriter) -> None:
        moves = self.ecs.get_component(self.pid_to_entity[pid], ECSPlayerInput).moves
        self.links[writer].note(f"; {moves.done + 1} moves, {moves.skipped} of them skipped" if moves is not None else "")

    def _hints_for(self, pid: Optional[int], when: float) -> Dict[str, Any]:
        """Return your own hint, or everyone's whom you may be watching: your team when you are out, and all if you do not play."""
        adviser, me = self.commander_desk.adviser, self.gs.players.get(pid)
        if pid is None:
            return {"hints": {p: hint for team in (TEAM_RED, TEAM_BLUE) for p, hint in adviser.tell_all(team, when).items()}}
        if me is not None and not me.alive:
            return {"hint": None, "hints": adviser.tell_all(me.team, when)}
        return {"hint": adviser.tell(pid, when)}

    def _seen_by(self, team: int, when: float) -> List[List[float]]:
        """Return the enemies a team sees or has just lost sight of: number, x, y and seconds since."""
        return [[pid, round(x, 1), round(y, 1), round(max(0.0, when - at), 1)] for pid, ((x, y, _), at) in sightings(team).items() if when - at < SEEN_SECONDS]

    def _seen_at(self, team: int, when: float) -> List[float]:
        """Return how high each of them is. Apart from the rest, which older clients take as it is."""
        return [round(z, 1) for ((_, _, z), at) in sightings(team).values() if when - at < SEEN_SECONDS]

    async def _broadcast_loop(self):
        beat, last = Beat(float(self.cfg["server"]["snapshot_hz"])), time.monotonic()
        while True:
            if time.monotonic() - last > 0.2 and self.links:
                print(f"[slow] nothing was sent for {1000 * (time.monotonic() - last):.0f} ms")
            last = time.monotonic()
            s = self.build_snapshot()
            bot_debug = {"bot_debug": s.pop("bot_debug", {})}
            shared = json.dumps(s)
            seen = {team: {"seen": self._seen_by(team, s["time"]), "seen_z": self._seen_at(team, s["time"])} for team in (TEAM_RED, TEAM_BLUE)}
            for pid, w in list(self.clients.items()):
                me = self.gs.players.get(pid)
                extra = {"you": self.own_state(pid), **(seen.get(me.team, {}) if me is not None else {}), **self._hints_for(pid, s["time"]), **(bot_debug if w in self._bot_debug_viewers else {})}
                if self._send_update(w, shared, extra, s["time"]):
                    self._note_link(pid, w)
                else:
                    self.remove_player(pid)
            for w in list(self.spectator_clients):
                if not self._send_update(w, shared, {**self._hints_for(None, s["time"]), **(bot_debug if w in self._bot_debug_viewers else {})}, s["time"]):
                    self._remove_spectator(w)
            await beat.wait()

    # ---------- Main game loop ----------
    def _ensure_bot_fill(self):
        bot_cfg = self.cfg.get("server", {}).get("bot", {})
        if not bool(bot_cfg.get("fill", True)) or not self.game_mode.bots_may_change():
            return
        per_team = int(bot_cfg.get("per_team_target", 5))
        skill = bot_cfg.get("skill") or {}
        even = bool(skill.get("even"))
        missing = {}
        for team, others in ((TEAM_RED, TEAM_BLUE), (TEAM_BLUE, TEAM_RED)):
            members = [p for p in self.gs.players.values() if p.team == team]
            bots = [p for p in members if p.is_bot]
            missing[team] = max(0, per_team - len(members))
            for _ in range(min(len(bots), len(members) - per_team)):
                # Prefer bots that are dead or not carrying the flag, then whom the teams are most even without, then the newest.
                apart = evener_without(self._robot_ratings(team), list(self._robot_ratings(others).values())) if even else {}
                bot = min(bots, key=lambda p: (p.alive, p.carrying_flag is not None, apart.get(p.pid, 0.0), -p.pid))
                bots.remove(bot)
                self.remove_player(bot.pid)
        if even and any(missing.values()):
            self.dealt_skills = deal(skill, {team: list(self._robot_ratings(team).values()) for team in missing}, missing)
        for team, number in missing.items():
            for _ in range(number):
                self.add_player(name=self.bot_names.pick(team, {p.name for p in self.gs.players.values()}), is_bot=True, team=team)

    def _robot_ratings(self, team: int) -> Dict[int, float]:
        """Return how strong each bot in a team is."""
        return {pid: robot_rating(brain.skill) for pid, brain in self.bot_brains.items() if self.gs.players[pid].team == team}

    def _look_for_people(self, tnow: float) -> None:
        """Let teams know whom the people in them can see, ten times a second, as with bots."""
        if tnow < self._next_look or self._voxel_query is None:
            return
        self._next_look = tnow + 0.1
        people = [p for pid, p in self.gs.players.items() if pid not in self.bot_brains]
        self.lookouts = {p.pid: self.lookouts.get(p.pid) for p in people}
        self.people_see = {}
        for p in people:
            eyes = self.lookouts[p.pid]
            if eyes is None or eyes.team != p.team:
                fov = self.cfg["server"].get("bot", {}).get("fov_deg", (90.0, 60.0))
                eyes = self.lookouts[p.pid] = Lookout(p.team, lambda a, b: not self.field.hides(a, b) and self._in_sight(a, b), fov)
            self.people_see[p.pid] = eyes.look(p, self.gs.players.values(), tnow)

    def _update_bots(self):
        THINK_HZ = 10.0
        THINK_DT = 1.0 / THINK_HZ
        tnow = now()
        self._look_for_people(tnow)
        if self.hearing is not None and self.bot_brains:
            self.hearing.listen(self, tnow)
        self.commander_desk.update(tnow)

        team_to_bots: Dict[int, List[int]] = {}
        for pid, brain in self.bot_brains.items():
            player = self.gs.players.get(pid)
            if player is None:
                continue
            team_to_bots.setdefault(player.team, []).append(pid)

        for team, bots in team_to_bots.items():
            coord = self.squad_coordinators.get(team)
            if coord is None or self.commander_desk.commanders[team] is not None:
                continue  # a commander gives the roles
            nav_index = None
            for bot_id in bots:
                brain = self.bot_brains.get(bot_id)
                if brain is None:
                    continue
                try:
                    brain._ensure_nav_index(self.mapdata, brain.nav_graph)
                except Exception:
                    pass
                if getattr(brain, "nav_index", None) is not None:
                    nav_index = brain.nav_index
                    break
            enemy_base = self.mapdata.blue_base if team == TEAM_RED else self.mapdata.red_base
            friendly_base = self.mapdata.red_base if team == TEAM_RED else self.mapdata.blue_base
            if coord.lookouts is None and nav_index is not None and self._voxel_query is not None:
                coord.lookouts = lookout_spots(
                    {n.node_id: n.pos for n in nav_index.nodes_with_tags(["cover"])},
                    self.mapdata.flag_stands[team] if self.mapdata.flags_at_home else self.mapdata.neutral_flag_stand, friendly_base, enemy_base,
                    partial(open_between, self._voxel_query.solid, self._voxel_query.cube), mirrored=bool(self.mapdata.capture_points),
                )
            coord.assign_roles(
                bots, nav_index=nav_index, enemy_base=enemy_base, friendly_base=friendly_base, now=tnow
            )
            for bot_id in bots:
                brain = self.bot_brains.get(bot_id)
                if brain is None:
                    continue
                role = coord.get_role(bot_id)
                nav_idx = getattr(brain, "nav_index", None)
                if hasattr(brain, "set_squad_role"):
                    brain.set_squad_role(role, nav_idx)

        # Whoever comes first gets to look for a way first, so it is up to chance which team that is.
        blue_first = random.random() < 0.5
        rank = {pid: i for bots in team_to_bots.values() for i, pid in enumerate(sorted(bots))}  # a bot's number within its team
        for pid, brain in sorted(self.bot_brains.items(), key=lambda b: (rank[b[0]], (self.gs.players[b[0]].team == TEAM_BLUE) != blue_first)):
            # Spread their thinking out, but alike for both teams
            nxt = getattr(brain, "_next_think_t", None)
            if nxt is None:
                jitter = (rank[pid] % 5) / 5.0 * THINK_DT
                brain._next_think_t = tnow + jitter
                # seed a benign last input so bots stay idle until first think
                brain._last_inputs = {
                    "mx": 0.0, "mz": 0.0, "jump": False, "crouch": False, "walk": False,
                    "fire": False, "interact": False,
                    "yaw": math.degrees(getattr(self.gs.players[pid], "yaw_rad", 0.0)),
                    "pitch": math.degrees(getattr(self.gs.players[pid], "pitch_rad", 0.0)),
                }
                self.inputs[pid] = brain._last_inputs
                continue

            if tnow >= brain._next_think_t:
                try:
                    inputs = brain.decide(self.gs.players[pid], self.gs, self.mapdata)
                    brain._last_inputs = inputs
                    self.inputs[pid] = inputs
                    if not self.headless and hasattr(brain, "debug_payload"):
                        try:
                            self.bot_debug[pid] = brain.debug_payload(self.gs.players[pid], tnow)
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[bot_ai] pid={pid} decide() error: {e}")
                    if hasattr(brain, "_last_inputs"):
                        self.inputs[pid] = brain._last_inputs

                # schedule next think
                brain._next_think_t = tnow + THINK_DT
            else:
                # Between thinks, keep aim and fire steady but steer every tick
                if self.gs.players[pid].alive and hasattr(brain, "steer") and brain.last_decision is not None:
                    self.inputs[pid] = brain.steer(self.gs.players[pid])
                elif hasattr(brain, "_last_inputs"):
                    self.inputs[pid] = brain._last_inputs
                if not self.headless and hasattr(brain, "debug_payload"):
                    try:
                        self.bot_debug[pid] = brain.debug_payload(self.gs.players[pid], tnow)
                    except Exception:
                        pass


    def tick(self, t0: float, tick_dt: float) -> None:
        """Advance the simulation by one tick."""
        self._ensure_bot_fill()
        if self.show is not None:
            self.show.update(t0)
        self.game_mode.pre_tick(t0)

        # Bots
        self._update_bots()

        # Sync raw inputs into ECS components
        self._sync_inputs_to_ecs()

        # Run ECS systems prior to physics integration
        for system in self._pre_physics_systems:
            system.update(tick_dt)

        # Step Bullet world, split into a few substeps for robust contacts. Only robots falling over need it.
        if self._corpse_node:
            substeps = 4
            self.world.doPhysics(tick_dt, substeps, tick_dt / substeps)

        # Post-physics systems
        for system in self._post_physics_systems:
            system.late_update(tick_dt)
        self._sync_corpses()

        # Resolve movement/combat events (beams, deaths, grenades)
        self._process_system_events()

        # Flags housekeeping
        self._carry_flags_update()
        self._dropped_flags_auto_return()

        # Grenades use the updated game state
        self._update_grenades(tick_dt)

        # Interactions. If two reach for a flag at the same moment, chance decides.
        everyone = list(self.gs.players.values())
        random.shuffle(everyone)
        for p in everyone:
            if not p.alive:
                continue
            # Auto-pickup/return flags when close; no keypress required
            self._pickup_try(p)

        self.game_mode.after_flag_interactions(tick_dt)

        # Respawns
        if not self.game_mode.respawns_locked():
            for pid, p in list(self.gs.players.items()):
                if (not p.alive) and now() >= p.respawn_at:
                    self.respawn_player(pid)

        # Falling off the arena
        for pid, p in list(self.gs.players.items()):
            if p.alive and p.z < self._kill_z:
                self._handle_player_death(pid, cause="fall")

        # Win condition
        self._check_captures()
        self._update_match_restart()
        if self.show is not None:
            self.show.place(t0)

        TransformState.garbageCollect()  # Panda3D keeps every position there ever was, unless told to look which are still in use

    def next_match_within(self, seconds: float) -> None:
        """Do not wait any longer than this with the next match."""
        if self._match_restart_at is not None:
            self._match_restart_at = min(self._match_restart_at, now() + seconds)

    def _update_match_restart(self) -> None:
        """Start a new match a configurable delay after the last one ended."""
        if not self.match_over:
            self._match_restart_at = None
            return
        if self._match_restart_at is None:
            delay = float(self.cfg["server"].get("match_restart_seconds", 10.0))
            self._match_restart_at = now() + max(0.0, delay)
        if now() < self._match_restart_at:
            return
        if self.after_match is not None:
            self.after_match()
            return
        self.match_over = False
        self.winner = None
        self._match_restart_at = None
        self.game_mode.reset_match()
        self.commander_desk.new_match()
        self.messagefeed.append({"t": now(), "event": "match_start"})
        print("[match] new match started")

    async def run(self):
        tick_dt = 1.0 / float(self.cfg["server"]["tick_hz"])

        beat = Beat(1.0 / tick_dt)
        while True:
            self.tick(now(), tick_dt)
            await beat.wait()

# ---------- Entrypoint ----------
def arena_file(name: str) -> str:
    path = Path(name if name.endswith(".json") else f"configs/maps/{name}.json")
    if not path.is_file():
        names = ", ".join(sorted(p.stem for p in Path("configs/maps").glob("*.json")))
        raise SystemExit(f"There is no arena '{name}'. Choose from: {names}")
    return path.as_posix()


async def answer_seekers(server: "LaserTagServer") -> None:
    """Tell clients on the local network that look for servers about this one."""
    cfg = server.cfg["server"]
    for _ in range(20):
        try:
            await lan_discovery_server(server.name, cfg["port"], cfg["lan_discovery_port"], server.get_public_stats)
        except OSError as e:  # the last match, or another server on this computer, still has the port
            problem = e
            await asyncio.sleep(0.5)
    print(f"[discovery] not in the list of servers on the local network: {problem}")
    await asyncio.Event().wait()  # the game goes on without


def join_code(file: str) -> str:
    """Read the code that players have to give. It is in a file, as others on the computer can see the command line."""
    try:
        code = Path(file).read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SystemExit(f"Cannot read the join code: {e}")
    if not code:
        raise SystemExit(f"There is no join code in {file}")
    return code


def theme_names() -> List[str]:
    """Return the kinds of lighting there are."""
    return list(json.loads(Path("configs/themes.json").read_text(encoding="utf-8")))


def programme(arenas: List[Any], themes: List[Any]) -> Iterator[Tuple[Any, Any]]:
    """Yield the arena and lighting of every match, for ever. Each arena gets each kind of lighting in turn."""
    together = math.lcm(len(arenas), len(themes))
    for n in itertools.count():
        yield arenas[n % len(arenas)], themes[(n + n // together) % len(themes)]


async def main_async(args, arena: Optional[str] = None, only: bool = True, theme: Optional[str] = None) -> bool:
    """Serve an arena until told to stop, or for one match if it is not the ``only`` one. Returns whether that was all."""
    cfg = load_config(args.config)
    if arena:
        cfg.setdefault("map", {})["file"] = arena
    if theme:
        cfg["theme"] = theme
    if args.commanders:
        cfg["server"]["bot"]["commanders"] = {"red": args.commanders[0], "blue": args.commanders[-1]}
    if getattr(args, "robot_level", None):
        cfg["server"].setdefault("bot", {}).setdefault("skill", {}).update(ladder_levels()[args.robot_level - 1].settings())
    if getattr(args, "learned_robots", False):
        cfg["server"]["bot"]["reflexes"] = {"red": "learned", "blue": "learned"}
    if getattr(args, "code_file", None):
        cfg["server"]["join_code"] = join_code(args.code_file)
    if getattr(args, "name", None):
        cfg["server"]["name"] = args.name
    if getattr(args, "port", None):
        cfg["server"]["port"] = args.port
    if getattr(args, "no_discovery", False):
        cfg["server"]["lan_discovery_port"] = 0
    server = LaserTagServer(cfg)
    server.commander_desk.prepare()
    server.put_on_a_show()
    # The arena stays in memory for good, so keep Python from pausing the game to re-check it.
    gc.collect()
    gc.freeze()

    for tries_left in reversed(range(1 if only else 20)):
        try:
            srv = await asyncio.start_server(server.handle_client, "0.0.0.0", cfg["server"]["port"])
            break
        except OSError:  # the last match may take a moment to let go of the port, as on Windows
            if not tries_left:
                raise
            await asyncio.sleep(0.25)
    print(f"[tcp] listening on :{cfg['server']['port']}")

    loop = asyncio.get_running_loop()
    stop, played, failed = asyncio.Event(), [], []
    if not only:
        def move_on() -> None:
            played.append(True)
            stop.set()
        server.after_match = move_on
    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass  # e.g., Windows

    tasks = [asyncio.create_task(server._broadcast_loop(), name="broadcast"), asyncio.create_task(server.run(), name="game_loop")]
    if cfg["server"]["lan_discovery_port"]:
        tasks.append(asyncio.create_task(answer_seekers(server), name="discovery"))

    def _report_done(t: asyncio.Task):
        if t.cancelled():  # normal shutdown
            return
        exc = t.exception()
        if exc:
            print(f"[task:{t.get_name()}] crashed: {exc!r}")
            traceback.print_exception(exc)
            failed.append(t.get_name())
            stop.set()
    for t in tasks:
        t.add_done_callback(_report_done)

    try:
        await stop.wait()          # run until a signal or a task fails
    finally:
        srv.close()  # without waiting for everyone to leave, which could take forever
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        LaserTagServer.coming_back = len(server.links)
        for writer in list(server.links):  # players come back by themselves, and ask which arena it is
            writer.close()
        await asyncio.sleep(0.1)
    if failed:
        raise SystemExit(f"The server stopped because of an error in its {failed[0]}")  # so that whatever runs it starts it again
    return not played


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/defaults.json")
    ap.add_argument("--map", nargs="+", metavar="NAME", help="arena to play: a name from configs/maps, or a path to a map file. With several, each match is on the next one")
    ap.add_argument("--commanders", nargs="+", metavar="NAME", help="who commands the bots: one for both teams, or red's and then blue's. A name, random, scripted, learned or none")
    ap.add_argument("--learned-robots", action="store_true", help="have the bots choose where to look and how to fight as they have learned to, and not by fixed rules")
    ap.add_argument("--robot-level", type=int, choices=range(1, len(ladder_levels()) + 1), metavar="1-10", help="how good the bots are, by the levels of the ladder. A mix of middling to good ones if left out")
    ap.add_argument("--theme", nargs="+", metavar="NAME", choices=theme_names(), help="the lighting: %(choices)s. With several, each match has the next one. With several arenas and none given, all of them take turns")
    ap.add_argument("--name", help="what to call this server in lists of servers. The name of the computer if left out")
    ap.add_argument("--port", type=int, help="where to listen, if not on the usual port. For a second server on one computer")
    ap.add_argument("--code-file", metavar="FILE", help="only let in players who give the join code that is in this file")
    ap.add_argument("--no-discovery", action="store_true", help="do not answer those who look for servers on the local network. For a server on the internet")
    args = ap.parse_args()
    if args.commanders and len(args.commanders) > 2:
        ap.error("there are only two teams to command")
    arenas = [arena_file(name) for name in args.map or ()]
    themes = args.theme or (theme_names() if len(arenas) > 1 else [None])
    try:
        if len(arenas) < 2 and len(themes) < 2:
            asyncio.run(main_async(args, *arenas, theme=themes[0]))
            return
        LaserTagServer.built_arenas = {}  # each is only built once
        for arena, theme in programme(arenas or [None], themes):
            print(f"[match] on to {Path(arena).stem if arena else 'the next'}, {theme}")
            if asyncio.run(main_async(args, arena, only=False, theme=theme)):
                return
            gc.unfreeze()  # let go of the last match
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
