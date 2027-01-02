# game/bot_ai.py
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, Tuple, List, Optional, NamedTuple, Iterable, Sequence

import numpy as np

from .constants import TEAM_RED, TEAM_BLUE, TEAM_NEUTRAL, PLAYER_HEIGHT, PLAYER_RADIUS
from .bot_coordination import SquadRole
from .bot_grenades import NEAREST as THROW_NEAREST, SAME_TIME, STANDING, WARM, Hands, forget_grenades
from .gadgets import SENSOR, SMOKE
from .bot_movement import RouteFollower
from .bot_skill import PERFECT, BotSkill
from .blasters import LONGSHOT, PULSE, SCATTER, USUAL
from .hearing import Rumour
from .reflexes import Look, Reflex
from .commander.orders import Fire, Ground, Job, Order, Stance
from .commander.spots import STEPS_ASIDE
from .bot_vision import Clear, best_outlook, eye_of, in_view, open_between, visible_part
from .surface_nav import ANY, OPEN, RUN_SPEED, TIGHT, SurfaceNav
from world.map_adapter import TacticalGraph, TacticalNode, TacticalLink

def _wrap_pi(a: float) -> float:
    return ((a + math.pi) % (2 * math.pi)) - math.pi

def _faces(player: Any, other: Any) -> bool:
    """Return True if a player looks as good as straight at another."""
    way = math.atan2(-(other.x - player.x), other.y - player.y)
    return abs(_wrap_pi(way - player.yaw_rad)) <= SPOTTED


def _turn_toward(curr: float, target: float, step: float) -> float:
    return curr + max(-step, min(step, _wrap_pi(target - curr)))


class SimpleBotBrain:
    """
    Extremely simple bot AI (kept for fallback/regression checks).
    """
    def __init__(self, team: int, base_pos: Tuple[float,float,float], enemy_base: Tuple[float,float,float]):
        self.team = team
        self.base_pos = base_pos
        self.enemy_base = enemy_base
        self.state = "patrol"
        self.target = None
        self.last_repath = 0.0

    def decide(self, me, gs, mapdata):
        now = time.time()
        inputs = {"mx":0.0,"mz":0.0,"jump":False,"crouch":False,"walk":False,"fire":False,"interact":False,
                  "yaw": math.degrees(getattr(me, "yaw_rad", 0.0)),
                  "pitch": math.degrees(getattr(me, "pitch_rad", 0.0))}
        # priorities
        if me.carrying_flag is not None:
            goal = self.base_pos
        else:
            if self.state == "patrol" or self.target is None or (now - self.last_repath) > 5.0:
                self.target = random.choice([
                    self.enemy_base,
                    (0.0, 0.0, 0.0),
                    (self.enemy_base[0]*0.6, self.enemy_base[1]*0.6, 0.0)
                ])
                self.last_repath = now
            goal = self.target

        dx = goal[0]-me.x; dy = goal[1]-me.y
        if abs(dx)+abs(dy) > 0.5:
            desired_yaw = math.atan2(-dx, dy)
            curr = getattr(me, "yaw_rad", 0.0)
            me.yaw_rad = _turn_toward(curr, desired_yaw, math.radians(220) * 0.016)
            inputs["yaw"] = math.degrees(me.yaw_rad)

        inputs["mx"] = 0.0
        inputs["mz"] = 1.0
        inputs["fire"] = random.random() < 0.05
        inputs["walk"] = False
        inputs["crouch"] = random.random() < 0.02
        return inputs

    def debug_payload(self, me, now: float) -> Dict[str, Any]:
        return {
            "pid": getattr(me, "pid", None),
            "team": self.team,
            "time": now,
            "behavior": self.state,
            "target": self.target,
            "position": (round(me.x, 2), round(me.y, 2), round(me.z, 2)),
        }


# --- Shared nav-cache across all brains (one grid per map/settings) ---
_ENEMY_MEMORY: Dict[int, Dict[int, Tuple[Tuple[float, float, float], float]]] = defaultdict(dict)
_ENEMY_MEMORY_TTL = 12.0
LOOK_SECONDS = 0.1  # between two looks around
NOTICE_SECONDS = 0.25  # that an enemy has to be in a person's view to count as seen
_PACE: Dict[Tuple[int, int], float] = {}  # by team and enemy: how fast they were going when last seen
# For each team: which enemy has the flag, where they were last seen, and when.
_CARRIER_SEEN: Dict[int, Tuple[int, Tuple[float, float, float], float]] = {}


def forget_all_enemies() -> None:
    """Clear what both teams remember. Sightings must not carry over into a new game."""
    _ENEMY_MEMORY.clear()
    _CARRIER_SEEN.clear()
    _PACE.clear()
    forget_grenades()


def report_carrier(team: int, carrier: Any, now: float) -> None:
    """Tell a team where an enemy with a flag is."""
    _CARRIER_SEEN[team] = (carrier.pid, (carrier.x, carrier.y, carrier.z), now)


def report_enemy(team: int, enemy: Any, now: float) -> None:
    """Tell a team that an enemy is in sight."""
    _ENEMY_MEMORY[team][enemy.pid] = ((float(enemy.x), float(enemy.y), float(enemy.z)), float(now))
    _PACE[team, enemy.pid] = math.hypot(getattr(enemy, "vx", 0.0), getattr(enemy, "vy", 0.0))


class Lookout:
    """A person's eyes, for their team: whoever is in their view for a moment counts as reported.

    The rules are those for bots: a part of the robot has to be in the open, and
    in front of them.
    """

    def __init__(self, team: int, clear: Clear, fov_deg: Sequence[float]) -> None:
        self.team, self._clear, self._fov = team, clear, (math.radians(fov_deg[0]), math.radians(fov_deg[1]))
        self._since: Dict[int, float] = {}  # by enemy, when they came into view
        self._was: Optional[Tuple[float, float]] = None  # which way they looked, and when

    def look(self, me: Any, players: Iterable[Any], now: float) -> int:
        """Look around, tell the team, and return how many are in sight."""
        seen = [p for p in players if p.team != me.team and p.alive and visible_part(me, p, self._clear, self._fov) is not None] if me.alive else []
        before, self._was = self._was, (me.yaw_rad, now)
        blurred = before is not None and abs(_wrap_pi(me.yaw_rad - before[0])) > BLUR * max(1e-3, now - before[1])
        self._since = {p.pid: now if blurred else self._since.get(p.pid, now) for p in seen}
        noticed = [p for p in seen if now - self._since[p.pid] >= NOTICE_SECONDS]
        for enemy in noticed:
            report_enemy(self.team, enemy, now)
            if enemy.carrying_flag is not None:
                report_carrier(self.team, enemy, now)
        return len(noticed)


def remember(team: int, seen: Dict[int, Tuple[Tuple[float, float, float], float]]) -> None:
    """Have a team know where and when it last saw enemies, to go on from a moment in another match."""
    _ENEMY_MEMORY[team].update(seen)


def sightings(team: int) -> Dict[int, Tuple[Tuple[float, float, float], float]]:
    """Return where and when a team last saw each enemy it still remembers."""
    return _ENEMY_MEMORY.get(team, {})


def believed_carrier_spot(
    team: int, carrier: Any, nav: Optional[SurfaceNav], goals: Sequence[Sequence[float]], now: float
) -> Tuple[float, float, float]:
    """Return where a team believes an enemy flag carrier is.

    That is where someone last saw them, or where the flag was taken, moved
    along the way to where they want it for the time since. If there are more
    places for that, the nearest is the best guess.
    """
    seen = _CARRIER_SEEN.get(team)
    if seen is None or seen[0] != carrier.pid:
        seen = _CARRIER_SEEN[team] = (carrier.pid, (carrier.x, carrier.y, carrier.z), now)
    _, spot, seen_at = seen
    run = RUN_SPEED * (now - seen_at)
    if run < 1.0 or nav is None:
        return spot
    here = (spot[0], spot[1], spot[2] - 0.5 * PLAYER_HEIGHT)
    for step in nav.route(here, min(goals, key=lambda goal: math.dist(goal, here))):
        leg = math.dist(here, step.pos)
        if leg >= run:
            t = run / leg
            here = tuple(a + (b - a) * t for a, b in zip(here, step.pos))
            break
        run -= leg
        here = nav.portal_exit(step.pos) if step.move == "portal" else step.pos
    return (here[0], here[1], here[2] + 0.5 * PLAYER_HEIGHT)


@dataclass
class NavGraphIndex:
    """Convenience index for querying navigation nodes by tag/area and traversing links."""

    graph: TacticalGraph
    nodes: Dict[str, TacticalNode]
    neighbors: Dict[str, List[Tuple[str, float]]]
    by_tag: Dict[str, List[str]]
    by_area: Dict[str, List[str]]

    @classmethod
    def from_graph(cls, graph: TacticalGraph) -> "NavGraphIndex":
        nodes: Dict[str, TacticalNode] = {}
        by_tag: Dict[str, List[str]] = defaultdict(list)
        by_area: Dict[str, List[str]] = defaultdict(list)
        for node_id, node in graph.nodes.items():
            nodes[node_id] = node
            tags = tuple(getattr(node, "tags", ()) or ())
            for tag in tags:
                by_tag[tag].append(node_id)
                if tag.startswith("team:"):
                    by_area[tag].append(node_id)

        neighbors: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        for link in graph.links:
            weight = float(getattr(link, "weight", 1.0) or 1.0)
            if weight <= 0.0:
                weight = 1.0
            src = getattr(link, "source", getattr(link, "from", None))
            dst = getattr(link, "target", getattr(link, "to", None))
            if not src or not dst:
                continue
            if src in nodes and dst in nodes:
                neighbors[src].append((dst, weight))
                if getattr(link, "bidirectional", True):
                    neighbors[dst].append((src, weight))

        return cls(graph=graph, nodes=nodes, neighbors=neighbors, by_tag=by_tag, by_area=by_area)

    # --- Queries -----------------------------------------------------

    def node_ids_with_tags(self, required: Sequence[str], area: Optional[str] = None) -> List[str]:
        required_clean = [tag for tag in (required or []) if tag]
        pools: List[Sequence[str]] = []
        if area:
            pools.append(self.by_area.get(area, ()))
        for tag in required_clean:
            pools.append(self.by_tag.get(tag, ()))
        if not pools:
            return list(self.nodes.keys())
        result: Optional[set] = None
        for pool in pools:
            if not pool:
                return []
            ids = set(pool)
            if result is None:
                result = ids
            else:
                result &= ids
            if not result:
                return []
        return sorted(result) if result else []

    def nodes_with_tags(self, required: Sequence[str], area: Optional[str] = None) -> List[TacticalNode]:
        ids = self.node_ids_with_tags(required, area)
        return [self.nodes[i] for i in ids]

    def nodes_with_any_tags(self, candidates: Sequence[str], area: Optional[str] = None) -> List[TacticalNode]:
        tags = [tag for tag in (candidates or []) if tag]
        if not tags:
            return self.nodes_in_area(area) if area else list(self.nodes.values())
        result_ids: set[str] = set()
        for tag in tags:
            for node_id in self.by_tag.get(tag, ()):  # union of tag pools
                result_ids.add(node_id)
        if area:
            area_ids = set(self.by_area.get(area, ()))
            if result_ids:
                result_ids &= area_ids
            else:
                result_ids = area_ids
        return [self.nodes[i] for i in result_ids]

    def closest(self, position: Tuple[float, float, float], *, required: Sequence[str] = (), area: Optional[str] = None) -> Optional[TacticalNode]:
        ids = self.node_ids_with_tags(required, area)
        if not ids:
            return None
        px, py, pz = position
        best_id = None
        best_dist = float("inf")
        for node_id in ids:
            node = self.nodes[node_id]
            nx, ny, nz = node.pos
            dist = math.sqrt((px - nx) ** 2 + (py - ny) ** 2 + (pz - nz) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_id = node_id
        return self.nodes.get(best_id) if best_id else None

    def nodes_in_area(self, area_tag: str) -> List[TacticalNode]:
        if not area_tag:
            return list(self.nodes.values())
        ids = self.by_area.get(area_tag, [])
        return [self.nodes[i] for i in ids]

    def neighbors_of(self, node_id: str) -> List[Tuple[TacticalNode, float]]:
        out = []
        for neighbor_id, weight in self.neighbors.get(node_id, () ):
            node = self.nodes.get(neighbor_id)
            if node is not None:
                out.append((node, weight))
        return out


# How many bots on a team take on each flag job. The rest keep their squad roles.
FLAG_RUNNERS = 2  # go for a loose flag
FLAG_WAIT_GAP = 4.0  # metres from its stand to wait for a flag that is due back
WAIT_RUN = 5.0  # metres a second to get there from standing still
FLAG_ESCORTS = 2  # stay with a teammate carrying it
FLAG_CHASERS = 3  # cut off an enemy carrying it
ESCORT_GAP = 3.0  # metres kept behind the carrier
AIM_TOLERANCE = math.radians(1.5)  # how far off a shot at a distant enemy may be
MAX_TURN_STEP = 0.1  # seconds of turning at most in one go
LOOK_AROUND = math.radians(40.0)  # either way, while standing guard
WATCHING = math.radians(8.0)  # the same, for a bot that knows which way to look
TURN_TO_HIT = 1.5  # seconds after being hit, without an enemy in view, spent looking where that came from
SPOTTED = math.radians(8.0)  # an ambush is over once an enemy in sight faces it this closely
FAR_AWAY = 60.0  # metres; it takes twice as long to notice someone there
FORGET_SECONDS = 1.0  # out of view, before someone has to be noticed again
BLUR = math.radians(240.0)  # a second; nobody makes out anyone new while turning faster
EXPECTED = 0.6  # of the usual time to notice someone where they were heard
FRESH_SIGHT = 4.0  # seconds after an enemy was last seen, in which to look there
FRESH_NOISE = 1.5  # the same for one that was heard
WORTH_LOOKING = 40.0  # metres; farther away than that, what is ahead matters more
STRAY_SECONDS = 0.35  # before an unsteady aim drifts elsewhere
KEEP_WITHIN = 5.0  # metres of way that those who go together may be ahead of the last of them
SETTLED = 1.0  # metres a second; slower than that, it is as good as standing
POINT_BLANK = 6.0  # metres; closer than this, holding fire is no use
COVER_LEAVES = 0.4  # of a magazine
SET_PACE = 0.85  # of running speed, that bots keep up along a way
PATIENCE = 6.0  # seconds that they wait, for each place they go to
SMOKE_FROM, SMOKE_FRESH = 18.0, 6.0  # metres to an enemy who may be watching, and seconds since they were seen, for smoke to be worth it
LOB_WITHIN = 8.0  # seconds to throw something to where the commander wants it, before thinking of something else
LOB_THINK = 0.15
LOB_BESIDE = 0.6  # metres from a spot where its throws are worth trying: further off they bounce elsewhere
LOB_TRIES = 4
SMOKE_AHEAD = 13.0  # metres in front of the thrower, or half way if that is nearer
SENSORS_APART = 10.0  # metres
PEST_WITHIN = 15.0  # metres at which a robot shoots a sensor it sees
ESCORT_PLACES = ((-3.0, 0.0), (5.0, 1.5), (0.0, -4.0), (0.0, 4.0))  # ahead and to the left of the carrier, on the way home
ALARM_SECONDS = 3.0  # how long defenders react to an enemy nobody sees any more


@dataclass(frozen=True)
class Handling:
    """How robots use a blaster."""

    reach: float  # metres; from further away it is not worth shooting
    ambush: float = 14.0  # how close enemies may come before an ambush opens fire
    stands: Optional[bool] = None  # whether to stand still for it, or None for as the orders say
    care: float = 1.0  # how far off the aim is while standing, compared with the usual blaster
    patient: bool = False  # wait until a shot is likely to go where it should
    likes: int = ANY  # which ways it goes by, if there is a choice


HANDLING = {
    PULSE: Handling(math.inf),
    SCATTER: Handling(13.0, ambush=8.0, stands=False, likes=TIGHT),
    LONGSHOT: Handling(math.inf, ambush=40.0, stands=True, care=0.45, patient=True, likes=OPEN),
}


def handling(me: Any) -> Handling:
    return HANDLING[getattr(me, "blaster", USUAL)]


@dataclass
class BotContext:
    brain: "AStarBotBrain"
    me: any
    gs: any
    mapdata: any
    nav_graph: Optional[TacticalGraph]
    now: float
    visible_enemies: Tuple[any, ...] = ()

    @property
    def team(self) -> int:
        return self.brain.team

    @property
    def base_pos(self) -> Tuple[float, float, float]:
        return self.brain.base_pos

    @property
    def enemy_base(self) -> Tuple[float, float, float]:
        return self.brain.enemy_base

    @property
    def goal(self) -> Tuple[float, float, float]:
        """Where this team takes the flag: the nearest capture point if there are any, or else its base."""
        points = getattr(self.mapdata, "capture_points", None)
        return min(points, key=lambda p: math.dist(p[:2], (self.me.x, self.me.y))) if points else self.base_pos

    @property
    def their_goals(self) -> Sequence[Tuple[float, float, float]]:
        """Where the other team can take a flag."""
        return getattr(self.mapdata, "capture_points", None) or [self.enemy_base]

    def their_goal(self, carrier: Sequence[float]) -> Tuple[float, float, float]:
        """Guess where an enemy who has a flag here will take it."""
        return min(self.their_goals, key=lambda p: math.dist(p[:2], carrier[:2]))

    @property
    def nav_index(self) -> Optional[NavGraphIndex]:
        self.brain._ensure_nav_index(self.mapdata, self.nav_graph)
        return self.brain.nav_index

    def nav_nodes(self) -> Iterable[TacticalNode]:
        index = self.nav_index
        if index is not None:
            return index.nodes.values()
        nodes = getattr(self.mapdata, "nav_nodes", None)
        return nodes if nodes is not None else []

    def nodes_with_tags(self, required: Iterable[str], area: Optional[str] = None) -> List[TacticalNode]:
        index = self.nav_index
        if index is not None:
            return index.nodes_with_tags(required, area)
        tags = set(required)
        if not tags:
            nodes = list(self.nav_nodes())
            if area:
                return [node for node in nodes if area in getattr(node, "tags", ())]
            return nodes
        out: List[TacticalNode] = []
        for node in self.nav_nodes():
            node_tags = set(getattr(node, "tags", ()))
            if tags.issubset(node_tags) and (not area or area in node_tags):
                out.append(node)
        return out

    def nodes_in_area(self, area_tag: str) -> List[TacticalNode]:
        index = self.nav_index
        if index is not None:
            return index.nodes_in_area(area_tag)
        if not area_tag:
            return list(self.nav_nodes())
        out: List[TacticalNode] = []
        for node in self.nav_nodes():
            if area_tag in getattr(node, "tags", ()):  # fall back to manual filter
                out.append(node)
        return out

    def nearest_node(self, position: Tuple[float, float, float], *, required: Iterable[str] = (), area: Optional[str] = None) -> Optional[TacticalNode]:
        index = self.nav_index
        if index is not None:
            return index.closest(position, required=list(required), area=area)
        candidates = self.nodes_with_tags(required)
        if area:
            candidates = [node for node in candidates if area in getattr(node, "tags", ())]
        if not candidates:
            return None
        px, py, pz = position
        best = None
        best_dist = float("inf")
        for node in candidates:
            nx, ny, nz = node.pos
            dist = math.sqrt((px - nx) ** 2 + (py - ny) ** 2 + (pz - nz) ** 2)
            if dist < best_dist:
                best_dist = dist
                best = node
        return best

    def teammates(self) -> Iterable[any]:
        for pid, player in self.gs.players.items():
            if player.team == self.team and pid != self.me.pid:
                yield player

    def enemies(self) -> Iterable[any]:
        for player in self.gs.players.values():
            if player.team != self.team:
                yield player

    def objective_flag(self, end: Optional[int] = None):
        """Return the flag this team wants: the neutral one, or else the enemy's.

        If there are several neutral ones, that is the one being carried, or else the one that belongs at an end.
        Where each belongs to a base instead, it is the nearest.
        """
        flag = self.gs.flags.get(TEAM_NEUTRAL)
        others = [f for key, f in self.gs.flags.items() if key > TEAM_NEUTRAL]
        if others:
            every = [flag, *others]
            carried = next((f for f in every if f.carried_by is not None), None)
            if carried is not None or (end is not None and not self.mapdata.flags_at_home):
                return carried or every[end]
            return min(every, key=lambda f: math.dist((f.x, f.y), (self.me.x, self.me.y)))
        if flag is None:
            flag = self.gs.flags.get(TEAM_BLUE if self.team == TEAM_RED else TEAM_RED)
        return flag

    def rank_by_distance(self, position: Sequence[float], exclude: Optional[int] = None) -> int:
        """Return how many living bots on this team are closer to ``position`` than this one.

        Every bot sees the same match state, so ranks agree without any messages.
        """
        def key(player):
            return (math.hypot(player.x - position[0], player.y - position[1]), player.pid)

        mine = key(self.me)
        return sum(
            1
            for player in self.teammates()
            if player.alive and getattr(player, "is_bot", True) and player.pid != exclude and key(player) < mine
        )


@dataclass
class BotDecision:
    name: str
    score: float
    target: Tuple[float, float, float]
    crouch: bool = False
    walk: bool = False
    focus: Optional[Tuple[float, float, float]] = None
    metadata: Optional[Dict[str, Any]] = None


class AStarBotBrain:
    """Utility-driven tactical bot with grid navigation."""

    def __init__(
        self,
        team: int,
        base_pos: Tuple[float, float, float],
        enemy_base: Tuple[float, float, float],
        *,
        target_players: bool = True,
        nav_graph: Optional[TacticalGraph] = None,
        idle_turn_rate_deg: float = 240.0,
        engaged_turn_rate_deg: float = 420.0,
        engagement_range_m: float = 40.0,
        target_acquire_range_m: float = 45.0,
        fov_deg: Sequence[float] = (90.0, 60.0),
        skill: BotSkill = PERFECT,
        gameplay: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.team = team
        self.base_pos = base_pos
        self.enemy_base = enemy_base
        self.target_players = bool(target_players)
        self.nav_graph = nav_graph
        self.nav_index: Optional[NavGraphIndex] = None
        if nav_graph and getattr(nav_graph, "nodes", None):
            self.nav_index = NavGraphIndex.from_graph(nav_graph)

        # Navigation state
        self.mover = RouteFollower()
        self._last_inputs: Dict[str, Any] = {}
        self.last_decision: Optional[BotDecision] = None
        self.last_candidates: List[Tuple[str, float]] = []  # every option considered, best first
        self.last_visible: Tuple[Any, ...] = ()
        self._voxel_lookup = None
        self._squad_role: Optional[SquadRole] = None
        self._squad_target_pos: Optional[Tuple[float, float, float]] = None
        idle_deg = max(30.0, float(idle_turn_rate_deg))
        engaged_deg = max(idle_deg, float(engaged_turn_rate_deg))
        self._turn_rate_idle = math.radians(idle_deg)
        self._turn_rate_engaged = math.radians(engaged_deg)
        self._engagement_range = max(0.0, float(engagement_range_m))
        target_range = max(self._engagement_range, float(target_acquire_range_m))
        self._target_acquire_range = target_range
        self._micro_state: str = ""
        self._micro_target: Optional[Tuple[float, float]] = None
        self._micro_retreat_vec: Optional[Tuple[float, float]] = None
        self._suppression_timer: float = 0.0
        self._aim_point: Optional[Tuple[float, float, float]] = None
        self._aim_rate = self._turn_rate_idle
        self._may_fire = False
        self._on_guard = True
        self._turned_at = 0.0
        self._spin = 0.0  # how fast it is turning, in radians a second
        self.skill = skill
        self._turn_rate_idle *= skill.turning
        self._turn_rate_engaged *= skill.turning
        self._fov = (math.radians(fov_deg[0]) * skill.view, math.radians(fov_deg[1]))  # width and height
        self._in_view: Dict[int, Tuple[float, float]] = {}  # by pid, for how long and until when
        self._rumours: Sequence[Rumour] = ()  # whom it has heard
        self._stray = (0.0, 0.0)  # how far off the aim is just now, in radians
        self._stray_until = 0.0
        self._seen_parts: Dict[int, Tuple[float, float, float]] = {}  # by pid, what to aim at
        self._outlooks: Dict[Any, Tuple[float, float, float]] = {}
        self._steady = False
        self._glance = random.uniform(0.0, 2.0 * math.pi)
        self.order: Optional[Order] = None  # from the team's commander; without one, bots choose for themselves
        self.hit_from: Optional[Tuple[Tuple[float, float, float], float]] = None  # where a shot came from that did not take it out, and when
        self._told = ""  # the order in words
        self._order_turn = 0  # among bots with the same order
        self._ground: Optional[Ground] = None
        self._lob: Tuple[Optional[Order], float] = (None, 0.0)  # the last order that said where a gadget should land, and until when to try
        self._lob_think, self._lob_tries = 0.0, 0
        self.hands = Hands(skill, gameplay) if gameplay is not None else None  # for grenades, if it may use them
        self._field: Any = None  # the smoke and the sensors in the arena
        self.reflex: Optional[Reflex] = None  # to choose where to look and what to do in a fight, if it has learned to
        self._waited = (None, 0.0)  # for which goal, and how long, for others to catch up
        self._last_wait = 0.0

        # Cached geometry for cheap line-of-sight checks
        self._los_cache_key: Optional[Tuple[int, int, float]] = None
        self._los_blocks: List[Tuple[float, float, float, float, float, float]] = []

    # --- Nav graph helpers -------------------------------------------

    def _ensure_nav_index(self, mapdata, nav_graph: Optional[TacticalGraph] = None) -> None:
        if self.nav_index is not None:
            return
        graph = nav_graph or self.nav_graph
        if graph is None or not getattr(graph, "nodes", None):
            nodes = list(getattr(mapdata, "nav_nodes", []) or [])
            links = list(getattr(mapdata, "nav_links", []) or [])
            if nodes and links:
                graph = TacticalGraph(nodes={node.node_id: node for node in nodes}, links=tuple(links))
        if graph and getattr(graph, "nodes", None):
            self.nav_graph = graph
            self.nav_index = NavGraphIndex.from_graph(graph)

    def set_squad_role(self, role: Optional[SquadRole], nav_index: Optional[NavGraphIndex]) -> None:
        self._squad_role = role
        self._squad_target_pos = None
        if role is None or nav_index is None:
            return
        node = nav_index.nodes.get(role.target_node) if role.target_node else None
        if node is not None:
            self._squad_target_pos = node.pos

    def _team_area_tag(self, team: int) -> str:
        if team == TEAM_RED:
            return "team:red_area"
        if team == TEAM_BLUE:
            return "team:blue_area"
        return "team:neutral_area"

    def _enemy_team(self) -> int:
        return TEAM_BLUE if self.team == TEAM_RED else TEAM_RED

    def _forward_sign(self) -> float:
        return 1.0 if self.enemy_base[0] >= self.base_pos[0] else -1.0

    # --- Nav helpers -----------------------------------------------------
    def _ensure_los_blocks(self, mapdata) -> None:
        voxel_lookup = getattr(mapdata, "voxel_lookup", None)
        if voxel_lookup is not None:
            self._voxel_lookup = voxel_lookup
            self._los_blocks = []
            self._los_cache_key = ("voxel_lookup", id(voxel_lookup))
            return

        self._voxel_lookup = None
        if mapdata is None:
            self._los_blocks = []
            self._los_cache_key = None
            return

        blocks = getattr(mapdata, "blocks", ()) or ()
        key = (id(mapdata), len(blocks), float(getattr(mapdata, "cube_size", 1.0) or 1.0))
        if self._los_cache_key == key:
            return

        los_blocks: List[Tuple[float, float, float, float, float, float]] = []
        EPS = 1e-4
        for block in blocks:
            try:
                cx, cy, cz = block.pos
                sx, sy, sz = block.size
            except Exception:
                continue

            hx = max(0.0, 0.5 * float(sx)) + EPS
            hy = max(0.0, 0.5 * float(sy)) + EPS
            hz = max(0.0, 0.5 * float(sz)) + EPS
            los_blocks.append(
                (
                    float(cx) - hx,
                    float(cx) + hx,
                    float(cy) - hy,
                    float(cy) + hy,
                    float(cz) - hz,
                    float(cz) + hz,
                )
            )

        self._los_blocks = los_blocks
        self._los_cache_key = key

    @staticmethod
    def _segment_hits_box(
        start: Tuple[float, float, float],
        end: Tuple[float, float, float],
        bounds: Tuple[float, float, float, float, float, float],
        *,
        eps: float = 1e-4,
    ) -> Optional[float]:
        sx, sy, sz = start
        ex, ey, ez = end
        dx, dy, dz = ex - sx, ey - sy, ez - sz

        tmin, tmax = 0.0, 1.0
        for S, D, mn, mx in ((sx, dx, bounds[0], bounds[1]), (sy, dy, bounds[2], bounds[3]), (sz, dz, bounds[4], bounds[5])):
            if abs(D) < 1e-8:
                if S < mn - eps or S > mx + eps:
                    return None
                continue
            invD = 1.0 / D
            t1 = (mn - S) * invD
            t2 = (mx - S) * invD
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmax < tmin:
                return None

        if tmax < 0.0 or tmin > 1.0:
            return None

        hit_t = tmin if tmin >= 0.0 else tmax
        if hit_t is None:
            return None
        if hit_t <= eps or hit_t >= 1.0 - eps:
            return None
        return hit_t

    def _clear_view(self, mapdata) -> Clear:
        """Return a function telling whether nothing is between two points, be it blocks or smoke."""
        clear = self._no_walls(mapdata)
        return self._field.through(clear) if self._field is not None else clear

    def _no_walls(self, mapdata) -> Clear:
        """The same for blocks alone."""
        self._ensure_los_blocks(mapdata)
        if self._voxel_lookup is not None:
            return partial(open_between, self._voxel_lookup.solid, self._voxel_lookup.cube)

        def clear(a, b) -> bool:
            for bounds in self._los_blocks:
                # Skip the block if either end is inside it; these represent floors/ramps.
                if any(all(low <= v <= high for v, low, high in zip(p, bounds[::2], bounds[1::2])) for p in (a, b)):
                    continue
                if self._segment_hits_box(a, b, bounds) is not None:
                    return False
            return True

        return clear

    def _has_line_of_sight(self, me, target, mapdata) -> bool:
        """Return True if some part of ``target`` is in the open, whichever way ``me`` is facing."""
        return visible_part(me, target, self._clear_view(mapdata)) is not None

    def _flag_interact_needed(self, me, gs) -> bool:
        for flag in gs.flags.values():
            if math.hypot(me.x - flag.x, me.y - flag.y) <= 1.6:
                return True
        return False

    def _enemy_memory_bucket(self) -> Dict[int, Tuple[Tuple[float, float, float], float]]:
        return _ENEMY_MEMORY.setdefault(self.team, {})

    def _remember_enemy(self, enemy, now: Optional[float] = None) -> None:
        pid = getattr(enemy, "pid", None)
        if pid is None:
            return
        report_enemy(self.team, enemy, time.time() if now is None else now)

    def _forget_stale_enemies(self, now: float) -> None:
        bucket = self._enemy_memory_bucket()
        stale: List[int] = []
        for pid, (_pos, seen_at) in bucket.items():
            if (now - seen_at) > _ENEMY_MEMORY_TTL:
                stale.append(pid)
        for pid in stale:
            bucket.pop(pid, None)

    def _last_known_enemy(self, now: float) -> Optional[Tuple[Tuple[float, float, float], float, int]]:
        bucket = self._enemy_memory_bucket()
        best: Optional[Tuple[Tuple[float, float, float], float, int]] = None
        for pid, value in bucket.items():
            pos, seen_at = value
            age = now - seen_at
            if age > _ENEMY_MEMORY_TTL:
                continue
            if best is None or seen_at > best[1]:
                best = (pos, seen_at, pid)
        if best is None:
            return None
        pos, seen_at, pid = best
        return pos, now - seen_at, pid

    def _update_visible_enemies(self, me, gs, mapdata, now: float) -> Tuple[any, ...]:
        """Look around, and tell the team who is where."""
        clear = self._clear_view(mapdata)
        self._seen_parts = {}
        for enemy in gs.players.values():
            if enemy.team == me.team:
                continue
            if not getattr(enemy, "alive", True):
                self._enemy_memory_bucket().pop(enemy.pid, None)
                continue
            part = visible_part(me, enemy, clear, self._fov)
            if part is not None and self._noticed(me, enemy, part, now):
                self._seen_parts[enemy.pid] = part
                self._remember_enemy(enemy, now)
                if getattr(enemy, "carrying_flag", None) is not None:
                    report_carrier(self.team, enemy, now)
        return tuple(gs.players[pid] for pid in self._seen_parts)

    def _noticed(self, me, enemy, part, now: float) -> bool:
        """Return True once an enemy has been in view long enough to react to."""
        seen_for, until = self._in_view.get(enemy.pid, (0.0, -math.inf))
        away, blurred = now - until, self._spin > BLUR
        if away > FORGET_SECONDS:
            seen_for = 0.0
        elif away <= 1.5 * LOOK_SECONDS and not blurred:  # or else it was out of view in between
            seen_for += away
        self._in_view[enemy.pid] = (seen_for, now)
        if self.skill.reaction <= 0.0:
            return True
        needed = self.skill.reaction * (1.0 + math.dist((me.x, me.y), (enemy.x, enemy.y)) / FAR_AWAY)
        if part != (enemy.x, enemy.y, enemy.z):
            needed *= 1.5  # only a part of them shows
        if any(math.dist(r.spot[:2], (enemy.x, enemy.y)) < r.radius + 1.0 for r in self._rumours):
            needed *= EXPECTED
        return seen_for >= needed

    def _carrier_spot(self, ctx: BotContext, carrier) -> Tuple[float, float, float]:
        return believed_carrier_spot(self.team, carrier, self.mover.nav, ctx.their_goals, ctx.now)

    def _nearest_enemy(
        self,
        me,
        gs,
        max_range: Optional[float] = None,
        require_line: bool = False,
        mapdata=None,
        now: Optional[float] = None,
        candidates: Optional[Iterable] = None,
        prechecked_line: bool = False,
    ):
        if now is None:
            now = time.time()
        if max_range is None:
            max_range = self._target_acquire_range
        best = None
        best_d2 = max_range * max_range
        pool: Iterable
        if candidates is not None:
            pool = candidates
        else:
            pool = gs.players.values()
        for enemy in pool:
            if enemy.team == me.team or not enemy.alive:
                continue
            try:
                if not self.target_players and not getattr(enemy, "is_bot", False):
                    continue
            except Exception:
                pass
            dx = enemy.x - me.x
            dy = enemy.y - me.y
            d2 = dx * dx + dy * dy
            if require_line and not prechecked_line and not self._has_line_of_sight(me, enemy, mapdata):
                continue
            if d2 < best_d2:
                best_d2 = d2
                best = enemy
        if best is not None:
            self._remember_enemy(best, now)
        return best

    # --- Behavior evaluation --------------------------------------------

    # ---------- Orders ----------
    def follow(self, order: Order, turn: int, ground: Ground) -> None:
        """Take an order from the team's commander."""
        self.order, self._order_turn, self._ground = order, turn, ground
        self._told = ground.tell(order)

    def _follow_order(self, ctx: BotContext) -> BotDecision:
        order, me = self.order, ctx.me
        end = self._ground.end_of(order.place)  # where there are two flags
        flag = ctx.objective_flag(end)
        self._steady = False
        self.mover.prefer((1 - order.lane) * self._ground.side(self.team))
        carrier = ctx.gs.players.get(flag.carried_by) if flag is not None and flag.carried_by is not None else None
        if carrier is None:
            _CARRIER_SEEN.pop(self.team, None)
        job = order.job
        if job is Job.GO:
            return self._go_there(ctx, order)
        # Orders are a moment old, so do the sensible thing if the flag has just changed hands.
        if carrier is not None and carrier.pid == me.pid:
            return self._carry_it(ctx)
        if job is Job.TAKE and carrier is not None:
            job = Job.ESCORT if carrier.team == self.team else Job.HUNT
        if job is Job.TAKE and flag is not None:
            return self._as_ordered("get_flag", self._where_to_get(ctx, flag, self._order_turn))
        if job is Job.ESCORT and (carrier is None or carrier.team == self.team):
            lead = carrier if carrier is not None else self._closest_to(ctx, flag)
            if lead is not None:
                return self._as_ordered("escort_carrier", self._beside(ctx, lead))
        if carrier is not None and carrier.team != self.team:
            spot = self._carrier_spot(ctx, carrier)
            goal = ctx.their_goal(spot) if end is None else ctx.mapdata.capture_points[end]
            meet = self._intercept_point(me, spot, goal, self.mover.nav)
            return self._as_ordered("chase_carrier", meet, rush=True)
        known = self._last_known_enemy(ctx.now)
        if known is not None:
            return self._as_ordered("hunt_enemy", known[0], focus=known[0])
        rumour = ctx.gs.newest_rumour(self.team) if hasattr(ctx.gs, "newest_rumour") else None
        near = self.mover.nav.nearest(rumour.spot) if rumour is not None and self.mover.nav is not None else None
        if near is not None:
            return self._as_ordered("hunt_enemy", self.mover.nav.point(near), focus=rumour.spot)
        return self._as_ordered("guard_flag", self._shifted((flag.x, flag.y, flag.z), ctx.enemy_base, ESCORT_GAP))

    def _bound_for(self, ctx: BotContext, mate) -> Optional[int]:
        """Return which capture point a teammate with a flag is taking it to, as far as anyone can tell."""
        order = getattr(ctx.gs, "order_of", lambda pid: None)(mate.pid) if mate.pid != ctx.me.pid else self.order
        end = self._ground.end_of(order.place) if order is not None else None
        points = getattr(ctx.mapdata, "capture_points", None)
        if end is None and points:
            end = min(range(len(points)), key=lambda i: math.dist(points[i][:2], (mate.x, mate.y)))
        return end

    def _carry_it(self, ctx: BotContext) -> BotDecision:
        end = self._bound_for(ctx, ctx.me)
        if end is None:
            return self._as_ordered("return_flag", ctx.goal, rush=True)
        spot = self._ground.holding(self.team, end)
        if math.dist((ctx.me.x, ctx.me.y), spot[:2]) > 1.0:
            return self._as_ordered("return_flag", spot, rush=True)
        # Stay on the point until the round is won, low, and with an eye on the ways in.
        self._steady = True
        ways_in = self._ground.ways_in(self.team, end)
        eye = ways_in[int(ctx.now / 1.6) % len(ways_in)] if ways_in else None
        decision = BotDecision("hold_point", 100.0, spot, focus=eye,
                               metadata={"tactic": "hold", "order": self._told})
        decision.crouch = True
        return decision

    def _as_ordered(self, name: str, target, focus=None, rush: bool = False) -> BotDecision:
        steady = self.order.stance is not Stance.RUSH and not rush
        return BotDecision(name, 100.0, tuple(target), focus=focus, metadata={"tactic": "hold" if steady else name, "order": self._told})

    def _go_there(self, ctx: BotContext, order: Order) -> BotDecision:
        spot = self._ground.stand(self.team, order, self._order_turn)
        there = math.dist((ctx.me.x, ctx.me.y), spot[:2]) < 3.0
        watch = None
        if there:
            flag = ctx.objective_flag()
            carrier = ctx.gs.players.get(flag.carried_by) if flag is not None and flag.carried_by is not None else None
            coming = self._carrier_spot(ctx, carrier) if carrier is not None and carrier.team != self.team else None
            watch = self._ground.look_out(self.team, order, self._order_turn, coming)
        self._steady = watch is not None
        focus = (watch or self._outlook_from(ctx, spot)) if there else None
        decision = self._as_ordered("hold_place" if there else "go_to_place", spot, focus)
        decision.crouch = there and order.stance is not Stance.RUSH
        return decision

    def _closest_to(self, ctx: BotContext, flag) -> Any:
        """Return the teammate nearest the flag, leaving out other escorts, who would lead each other nowhere."""
        def leads(mate) -> bool:
            order = getattr(ctx.gs, "order_of", lambda pid: None)(mate.pid)
            return mate.alive and (order is None or order.job is not Job.ESCORT)

        return min((m for m in ctx.teammates() if leads(m)), key=lambda m: math.dist((m.x, m.y), (flag.x, flag.y)), default=None)

    def _beside(self, ctx: BotContext, lead) -> Tuple[float, float, float]:
        """Return this escort's own place around whoever it protects."""
        ahead, left = ESCORT_PLACES[self._order_turn % len(ESCORT_PLACES)]
        end = self._bound_for(ctx, lead)
        home = ctx.enemy_base if lead.carrying_flag is None else ctx.goal if end is None else ctx.mapdata.capture_points[end]
        dx, dy = home[0] - lead.x, home[1] - lead.y
        away = math.hypot(dx, dy) or 1.0
        dx, dy = dx / away, dy / away
        x, y = lead.x + dx * ahead - dy * left, lead.y + dy * ahead + dx * left
        if self.mover.nav is not None and self.mover.nav.floor_below(x, y, lead.z) is None:
            return (lead.x, lead.y, lead.z)  # that would be over an edge
        return (x, y, lead.z)

    def _outlook_from(self, ctx: BotContext, spot) -> Tuple[float, float, float]:
        """Return what to watch from a place: the flag's stand if it is in sight, or else the best view that way."""
        if spot not in self._outlooks:
            eye = eye_of(SimpleNamespace(x=spot[0], y=spot[1], z=ctx.me.z))
            clear = self._no_walls(ctx.mapdata)
            stands = getattr(ctx.mapdata, "flag_stands", None) or [getattr(ctx.mapdata, "neutral_flag_stand", None) or ctx.enemy_base]
            x, y, z = min(stands, key=lambda s: math.dist(s, spot))
            flag = (x, y, z + 1.0)
            self._outlooks[spot] = flag if clear(eye, flag) else best_outlook(eye, flag, clear)
        return self._outlooks[spot]

    # ---------- Every bot for itself ----------
    def _evaluate_behaviors(self, ctx: BotContext) -> BotDecision:
        if self.order is not None:
            decision = self._follow_order(ctx)
            self.last_candidates = [(decision.name, decision.score)]
            return decision
        self.last_candidates = []
        candidates: List[BotDecision] = []
        for behavior in (
            self._beh_return_flag,
            self._beh_flag_objective,
            self._beh_defend_base,
            self._beh_hold_angle,
            self._beh_flank_enemy,
            self._beh_push_lane,
            self._beh_hunt_enemy,
            self._beh_attack_enemy_base,
        ):
            decision = behavior(ctx)
            if decision is not None:
                candidates.append(decision)

        if not candidates and self._squad_role and self._squad_target_pos is not None:
            meta = {
                "tactic": "hold_role",
                "role": self._squad_role.name,
                "target_node": getattr(self._squad_role, "target_node", None),
            }
            score = 45.0 + float(getattr(self._squad_role, "priority", 0.0) * 20.0)
            return BotDecision("role_objective", score, self._squad_target_pos, walk=True, metadata=meta)

        if not candidates:
            return BotDecision("idle_patrol", 0.0, self.enemy_base)

        if self._squad_role is not None:
            preferences = {
                "anchor": {"defend": 12.0, "return_flag": 8.0, "hold_role": 6.0},
                "entry": {"push": 10.0, "attack": 6.0},
                "flank": {"flank": 12.0, "hunt": 5.0, "hunt_memory": 4.0},
            }
            role_name = self._squad_role.name.lower()
            pref = preferences.get(role_name, {})
            for decision in candidates:
                tactic = decision.metadata.get("tactic") if decision.metadata else None
                if tactic in pref:
                    decision.score += pref[tactic]
                else:
                    decision.score -= min(6.0, self._squad_role.priority * 4.0) if decision.metadata else 0.0

        candidates.sort(key=lambda d: d.score, reverse=True)
        self.last_candidates = [(d.name, d.score) for d in candidates]
        return candidates[0]

    def _beh_return_flag(self, ctx: BotContext) -> Optional[BotDecision]:
        if ctx.me.carrying_flag is None:
            return None
        metadata = {"tactic": "return_flag"}
        return BotDecision("return_flag", 100.0, ctx.goal, metadata=metadata)

    def _beh_flag_objective(self, ctx: BotContext) -> Optional[BotDecision]:
        """Fetch, escort or chase the flag, if this bot is among the best placed."""
        flag = ctx.objective_flag()
        if flag is None or flag.carried_by == ctx.me.pid:
            return None
        carrier = ctx.gs.players.get(flag.carried_by) if flag.carried_by is not None else None

        if carrier is None:
            _CARRIER_SEEN.pop(self.team, None)
            spot = (flag.x, flag.y, flag.z)
            target = self._where_to_get(ctx, flag, ctx.rank_by_distance(spot))
            return self._flag_job(ctx, "get_flag", 90.0, spot, target, FLAG_RUNNERS)

        spot = (carrier.x, carrier.y, carrier.z)
        if carrier.team == ctx.team:
            # Shield the carrier's back: the carrier runs home, away from the enemy.
            behind = self._shifted(spot, ctx.enemy_base, ESCORT_GAP)
            return self._flag_job(ctx, "escort_carrier", 85.0, spot, behind, FLAG_ESCORTS, exclude=carrier.pid)
        spot = self._carrier_spot(ctx, carrier)
        meet = self._intercept_point(ctx.me, spot, ctx.their_goal(spot), self.mover.nav)
        return self._flag_job(ctx, "chase_carrier", 88.0, spot, meet, FLAG_CHASERS)

    def _where_to_get(self, ctx: BotContext, flag, turn: int) -> Tuple[float, float, float]:
        """Return where to go for a free flag. While it is away, that is a spot beside its stand, on this team's side."""
        stand = (flag.x, flag.y, flag.z)
        if flag.away_until - ctx.now <= FLAG_WAIT_GAP / WAIT_RUN:
            return stand
        dx, dy = ctx.base_pos[0] - stand[0], ctx.base_pos[1] - stand[1]
        away = math.hypot(dx, dy) or 1.0
        angle = math.atan2(dy / away, dx / away) + (0.0, 0.8, -0.8, 1.5, -1.5)[turn % 5]
        x, y = stand[0] + FLAG_WAIT_GAP * math.cos(angle), stand[1] + FLAG_WAIT_GAP * math.sin(angle)
        nav = self.mover.nav
        if nav is not None:
            floor = nav.floor_below(x, y, stand[2] + 1.0)
            if floor is None or abs(floor - stand[2]) > 1.0:
                return stand  # there is no room beside it
        return (x, y, stand[2])

    @staticmethod
    def _flag_job(
        ctx: BotContext,
        name: str,
        score: float,
        spot: Tuple[float, float, float],
        target: Tuple[float, float, float],
        places: int,
        exclude: Optional[int] = None,
    ) -> Optional[BotDecision]:
        """Return the job if this bot is one of the ``places`` closest to ``spot``."""
        rank = ctx.rank_by_distance(spot, exclude)
        if rank >= places:
            return None
        return BotDecision(name, score, target, metadata={"tactic": name, "rank": rank})

    @staticmethod
    def _shifted(
        origin: Tuple[float, float, float], toward: Tuple[float, float, float], distance: float
    ) -> Tuple[float, float, float]:
        """Return the point ``distance`` metres from ``origin`` in the direction of ``toward``."""
        dx, dy = toward[0] - origin[0], toward[1] - origin[1]
        length = math.hypot(dx, dy)
        step = min(1.0, distance / length) if length > 1e-6 else 0.0
        return (origin[0] + dx * step, origin[1] + dy * step, origin[2])

    @staticmethod
    def _intercept_point(
        me,
        carrier: Tuple[float, float, float],
        home: Tuple[float, float, float],
        nav: Optional[SurfaceNav] = None,
    ) -> Tuple[float, float, float]:
        """Return the first spot on the carrier's way home that ``me`` can reach in time.

        Falls back to the carrier itself, to keep it in sight and under fire.
        """
        route = [step.pos for step in nav.route(carrier, home)] if nav is not None else []
        here, run = carrier, 0.0
        for corner in route or [home]:
            leg = math.dist(here, corner)
            pieces = max(1, int(leg / 3.0))
            for i in range(1, pieces + 1):
                t = i / pieces
                x, y, z = (a + (b - a) * t for a, b in zip(here, corner))
                # Allow for the way there not being straight.
                if 1.2 * math.dist((me.x, me.y), (x, y)) <= run + leg * t:
                    return (x, y, z)
            here, run = corner, run + leg
        return carrier

    def _beh_defend_base(self, ctx: BotContext) -> Optional[BotDecision]:
        threat = None
        threat_dist = float("inf")
        bx, by, _ = ctx.base_pos
        for pid, (spot, seen_at) in self._enemy_memory_bucket().items():
            if ctx.now - seen_at > ALARM_SECONDS:
                continue
            dist = math.hypot(spot[0] - bx, spot[1] - by)
            if dist < 18.0 and dist < threat_dist:
                threat = SimpleNamespace(pid=pid, x=spot[0], y=spot[1], z=spot[2])
                threat_dist = dist
        if threat is None:
            return None
        cover = self._select_cover_for_threat(ctx, threat)
        target = cover.pos if cover else ctx.base_pos
        score = 70.0 - min(threat_dist, 25.0)
        metadata = {
            "tactic": "defend",
            "threat_pid": getattr(threat, "pid", None),
            "cover_node": getattr(cover, "node_id", None) if cover else None,
        }
        return BotDecision("defend_base", score, target, crouch=True, focus=(threat.x, threat.y, threat.z), metadata=metadata)

    def _beh_hold_angle(self, ctx: BotContext) -> Optional[BotDecision]:
        if self._squad_role is None or self._squad_target_pos is None:
            return None
        if self._squad_role.name.lower() != "anchor":
            return None

        index = ctx.nav_index
        node = None
        if index is not None and getattr(self._squad_role, "target_node", None):
            node = index.nodes.get(self._squad_role.target_node)
        if node is None and index is not None:
            node = self._closest_node(ctx, (self._squad_target_pos[0], self._squad_target_pos[1]), required_tags=("cover",))
        hold_pos = self._squad_target_pos
        if node is not None:
            hold_pos = node.pos
        dist = math.hypot(hold_pos[0] - ctx.me.x, hold_pos[1] - ctx.me.y)

        focus = None
        if dist < 3.0:  # until then, watch the way there
            focus = self._outlook_from(ctx, hold_pos)
        metadata = {
            "tactic": "hold",
            "role": self._squad_role.name,
            "target_node": getattr(node, "node_id", None),
        }
        score = 60.0 + min(12.0, self._squad_role.priority * 20.0) - min(10.0, dist * 2.0)
        return BotDecision("hold_angle", score, hold_pos, crouch=True, walk=False, focus=focus, metadata=metadata)

    def _beh_flank_enemy(self, ctx: BotContext) -> Optional[BotDecision]:
        index = ctx.nav_index
        if index is None:
            return None

        enemy_area = self._team_area_tag(self._enemy_team())
        flank_nodes = index.nodes_with_tags(["cover"], area=enemy_area)
        if not flank_nodes:
            return None

        enemy_samples: List[Tuple[float, float]] = []
        for enemy in ctx.visible_enemies:
            if getattr(enemy, "alive", True):
                enemy_samples.append((float(enemy.x), float(enemy.y)))
        memory = self._last_known_enemy(ctx.now)
        if not enemy_samples and memory is not None:
            pos, _age, _pid = memory
            enemy_samples.append((float(pos[0]), float(pos[1])))

        if enemy_samples:
            mean_enemy_y = sum(p[1] for p in enemy_samples) / len(enemy_samples)
        else:
            mean_enemy_y = self.enemy_base[1]

        enemy_offset = mean_enemy_y - self.enemy_base[1]
        forward_sign = self._forward_sign()

        best = None
        best_value = -float("inf")
        for node in flank_nodes:
            nx, ny, nz = node.pos
            lateral = ny - self.enemy_base[1]
            forward_progress = forward_sign * (nx - ctx.me.x)
            side_bonus = -lateral * enemy_offset if enemy_offset else abs(lateral)
            value = abs(lateral) * 0.9 + side_bonus * 0.6 + max(0.0, forward_progress) * 0.25
            if value > best_value:
                best_value = value
                best = node

        if best is None:
            return None

        target = best.pos
        dist = math.hypot(target[0] - ctx.me.x, target[1] - ctx.me.y)
        base_score = 62.0 - min(dist * 0.35, 20.0) + min(8.0, best_value)
        metadata = {
            "tactic": "flank",
            "target_node": best.node_id,
            "area": enemy_area,
            "lateral_offset": round(best.pos[1] - self.enemy_base[1], 3),
            "enemy_mean_y": round(mean_enemy_y, 3),
        }
        return BotDecision("flank_enemy", base_score, target, walk=True, metadata=metadata)

    def _beh_push_lane(self, ctx: BotContext) -> Optional[BotDecision]:
        index = ctx.nav_index
        if index is None:
            return None

        neutral_tag = "team:neutral_area"
        forward_sign = self._forward_sign()
        neutral_nodes = index.nodes_with_tags(["cover"], area=neutral_tag)
        if not neutral_nodes:
            neutral_nodes = index.nodes_with_tags(["nav"], area=neutral_tag)
        if not neutral_nodes:
            return None

        best = None
        best_progress = -float("inf")
        for node in neutral_nodes:
            nx, ny, nz = node.pos
            progress = forward_sign * (nx - ctx.me.x)
            if progress < -1.0:
                continue
            lateral = abs(ny - ctx.me.y)
            value = progress - lateral * 0.15
            if value > best_progress:
                best_progress = value
                best = node

        if best is None:
            return None

        target = best.pos
        dist = math.hypot(target[0] - ctx.me.x, target[1] - ctx.me.y)
        score = 58.0 + min(12.0, best_progress * 0.6) - min(12.0, dist * 0.3)
        metadata = {
            "tactic": "push",
            "target_node": best.node_id,
            "area": neutral_tag,
            "progress": round(best_progress, 3),
        }
        return BotDecision("push_lane", score, target, walk=False, metadata=metadata)

    def _beh_hunt_enemy(self, ctx: BotContext) -> Optional[BotDecision]:
        if ctx.visible_enemies:
            enemy = self._nearest_enemy(
                ctx.me,
                ctx.gs,
                max_range=60.0,
                mapdata=ctx.mapdata,
                now=ctx.now,
                candidates=ctx.visible_enemies,
                prechecked_line=True,
            )
        else:
            enemy = None
        if enemy is not None:
            score = 35.0
            target = (enemy.x, enemy.y, enemy.z)
            metadata = {"tactic": "hunt", "target_pid": getattr(enemy, "pid", None)}
            return BotDecision("hunt_enemy", score, target, focus=(enemy.x, enemy.y, enemy.z), metadata=metadata)

        memory = self._last_known_enemy(ctx.now)
        if memory is None:
            return None
        pos, age, _pid = memory
        freshness = max(0.0, 1.0 - (age / _ENEMY_MEMORY_TTL))
        score = 20.0 + 10.0 * freshness
        target = (pos[0], pos[1], pos[2])
        metadata = {"tactic": "hunt_memory", "age": round(age, 2)}
        return BotDecision("hunt_enemy", score, target, focus=(pos[0], pos[1], pos[2]), metadata=metadata)

    def _update_micro_state(self, ctx: BotContext) -> None:
        enemy = None
        if ctx.visible_enemies:
            enemy = min(ctx.visible_enemies, key=lambda e: math.hypot(e.x - ctx.me.x, e.y - ctx.me.y))

        suppressed = ctx.now < self._suppression_timer
        if suppressed and enemy is not None:
            dx = ctx.me.x - enemy.x
            dy = ctx.me.y - enemy.y
            length = math.hypot(dx, dy) or 1.0
            self._micro_state = "retreat"
            self._micro_retreat_vec = (dx / length, dy / length)
            self._micro_target = None
            return

        self._micro_retreat_vec = None

        if enemy is not None:
            tactic = None
            if self.last_decision and self.last_decision.metadata:
                tactic = self.last_decision.metadata.get("tactic")
            stops = tactic in {"defend", "hold", "hold_role"}
            stands = handling(ctx.me).stands
            if stands is not None:
                away = math.hypot(enemy.x - ctx.me.x, enemy.y - ctx.me.y)
                stops = stands and away > POINT_BLANK and getattr(ctx.me, "carrying_flag", None) is None
            if stops:
                self._micro_state = "peek"
                self._micro_target = (float(enemy.x), float(enemy.y))
            else:
                self._micro_state = "fight"
                self._micro_target = None
            return

        if self.last_decision and self.last_decision.metadata and self.last_decision.metadata.get("tactic") == "hold":
            self._micro_state = "hold"
            if self._squad_target_pos is not None:
                self._micro_target = (self._squad_target_pos[0], self._squad_target_pos[1])
            else:
                self._micro_target = None
            return

        self._micro_state = ""
        self._micro_target = None

    def mark_suppressed(self, now_ts: float, duration: float = 0.8) -> None:
        self._suppression_timer = max(self._suppression_timer, now_ts + max(0.1, duration))

    def _beh_attack_enemy_base(self, ctx: BotContext) -> BotDecision:
        node = self._closest_node(ctx, (ctx.enemy_base[0], ctx.enemy_base[1]), required_tags=("attack",))
        target = node.pos if node else ctx.enemy_base
        metadata = {
            "tactic": "attack",
            "target_node": getattr(node, "node_id", None) if node else None,
            "area": self._team_area_tag(self._enemy_team()),
        }
        return BotDecision("attack_enemy_base", 20.0, target, metadata=metadata)

    def _closest_node(self, ctx: BotContext, ref_xy: Tuple[float, float], required_tags: Tuple[str, ...]) -> Optional[TacticalNode]:
        ref_pos = (ref_xy[0], ref_xy[1], 0.0)
        candidate = ctx.nearest_node(ref_pos, required=required_tags)
        return candidate

    def _select_cover_for_threat(self, ctx: BotContext, threat) -> Optional[TacticalNode]:
        index = ctx.nav_index
        if index is None:
            candidates = ctx.nodes_with_tags(("cover", "peek"))
        else:
            area_tag = None
            if threat.x <= ctx.base_pos[0] - 5.0:
                area_tag = "team:blue_area" if ctx.team == TEAM_RED else "team:red_area"
            elif threat.x >= ctx.base_pos[0] + 5.0:
                area_tag = "team:red_area" if ctx.team == TEAM_RED else "team:blue_area"
            candidates = index.nodes_with_any_tags(["cover", "peek"], area=area_tag)
        if not candidates:
            return None

        px, py, pz = ctx.me.x, ctx.me.y, ctx.me.z
        tx, ty, tz = threat.x, threat.y, threat.z
        threat_vec = (tx - px, ty - py, tz - pz)
        threat_dist = math.sqrt(threat_vec[0] ** 2 + threat_vec[1] ** 2 + threat_vec[2] ** 2) or 1.0
        threat_dir = (threat_vec[0] / threat_dist, threat_vec[1] / threat_dist, threat_vec[2] / threat_dist)

        best = None
        best_score = -float("inf")
        for node in candidates:
            nx, ny, nz = node.pos
            fx, fy, fz = getattr(node, "facing", None) or (0.0, 1.0, 0.0)
            facing_len = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
            facing_dir = (fx / facing_len, fy / facing_len, fz / facing_len)

            to_threat = (tx - nx, ty - ny, tz - nz)
            to_threat_len = math.sqrt(to_threat[0] ** 2 + to_threat[1] ** 2 + to_threat[2] ** 2) or 1.0
            to_threat_dir = (to_threat[0] / to_threat_len, to_threat[1] / to_threat_len, to_threat[2] / to_threat_len)

            cover_score = -(nx - tx) * threat_dir[0] - (ny - ty) * threat_dir[1]
            facing_score = facing_dir[0] * to_threat_dir[0] + facing_dir[1] * to_threat_dir[1] + facing_dir[2] * to_threat_dir[2]
            distance_penalty = to_threat_len
            total = 2.5 * facing_score - 0.4 * distance_penalty + 0.6 * cover_score
            if total > best_score:
                best_score = total
                best = node
        return best

    # --- Main decision ---------------------------------------------------

    def decide(self, me, gs, mapdata) -> Dict:
        if not me.alive:
            return self._out_of_it(me)
        self._field = getattr(gs, "field", None)
        self.mover.nav = getattr(mapdata, "surface_nav", None)
        self.mover.prefer(likes=handling(me).likes if getattr(me, "carrying_flag", None) is None else ANY)
        now = time.time()
        self._forget_stale_enemies(now)
        self._rumours = gs.rumours(me.pid) if hasattr(gs, "rumours") else ()
        visible = self._update_visible_enemies(me, gs, mapdata, now)
        self.last_visible = visible

        ctx = BotContext(
            brain=self,
            me=me,
            gs=gs,
            mapdata=mapdata,
            nav_graph=self.nav_graph,
            now=now,
            visible_enemies=visible,
        )
        self._update_micro_state(ctx)

        decision = self._dodge(ctx) or self._be_on_time(ctx, self._keep_together(ctx, self._evaluate_behaviors(ctx)))
        decision = self._throw_as_told(ctx, decision)
        self._consider_a_throw(ctx, decision)
        self.last_decision = decision

        inputs = {
            "mx": 0.0,
            "mz": 0.0,
            "jump": False,
            "crouch": decision.crouch,
            "walk": decision.walk,
            "fire": False,
            "interact": False,
        }

        self.mover.set_goal(me, decision.target, now)
        # Crouching is slow, so only do it on arrival.
        if math.dist((me.x, me.y), decision.target[:2]) > 2.0:
            inputs["crouch"] = False

        enemy = None
        if ctx.visible_enemies:
            # Shoot the flag carrier first if they are in sight.
            carriers = tuple(e for e in ctx.visible_enemies if getattr(e, "carrying_flag", None) is not None)
            enemy = self._nearest_enemy(
                me,
                gs,
                mapdata=mapdata,
                now=ctx.now,
                candidates=carriers or ctx.visible_enemies,
                prechecked_line=True,
            )
        holds = False
        if self.reflex is not None and enemy is not None:
            enemy, holds = self.reflex.fight(self, me, gs, enemy, now)
        self._aim_point = None
        self._aim_rate = self._turn_rate_idle
        self._may_fire = False
        lead = None  # where someone should be, with nobody in view
        if enemy is not None:
            self._aim_point = self._seen_parts[enemy.pid]
            self._aim_rate = self._turn_rate_engaged
            away = math.dist((enemy.x, enemy.y), (me.x, me.y))
            self._may_fire = away <= min(self._engagement_range, handling(me).reach)
            if decision.name == "hold_place" and self.order is not None and self.order.stance is Stance.AMBUSH:
                self._may_fire = away <= handling(me).ambush or enemy.carrying_flag is not None or _faces(enemy, me)
                inputs["crouch"] = not self._may_fire
            if self._may_fire and self._holds_fire(me, enemy, away, now):
                self._may_fire = False
                inputs["crouch"] = decision.crouch
            self._may_fire = self._may_fire and not holds
        elif self._micro_state == "peek" and self._micro_target:
            inputs["crouch"] = False
            self._aim_point = (self._micro_target[0], self._micro_target[1], eye_of(me)[2])
            self._aim_rate = self._turn_rate_engaged
        elif self.hit_from is not None and now - self.hit_from[1] < TURN_TO_HIT:
            self._aim_point, self._aim_rate = self.hit_from[0], self._turn_rate_engaged
        elif (lead := self._lead(me, now)) is not None:
            self._aim_point = lead
        elif (pest := self._sensor_in_sight(me, mapdata)) is not None and (self.order is None or self.order.fire is Fire.FREE):
            self._aim_point, self._aim_rate, self._may_fire = pest, self._turn_rate_engaged, True
        elif decision.focus is not None:
            self._aim_point = tuple(decision.focus)
            self._may_fire = self._covers(me, decision)
        self._on_guard = enemy is None and not self._may_fire and lead is None
        if self.reflex is not None:
            self.reflex.look_round(me, self._fov[0], now)
            if enemy is None:
                may_look = self._micro_state == "" and decision.name != "dodge" and (self.hands is None or self.hands.throw is None)
                look, spot, walks = self.reflex.calm(self, me, gs, self._aim_point, bool(inputs["walk"] or inputs["crouch"]), may_look, now)
                if may_look:
                    inputs["walk"], inputs["crouch"] = walks, False
                if look is not Look.USUAL:
                    self._aim_point, self._may_fire, self._on_guard = spot, False, False
                    self._aim_rate = self._turn_rate_engaged if look is Look.SHOT else self._turn_rate_idle

        inputs["interact"] = self._flag_interact_needed(me, gs)
        if self._micro_state == "retreat" and self._micro_retreat_vec is not None:
            inputs["crouch"] = True
            self._may_fire = False
        if self.reflex is not None and self.reflex.move:
            inputs["crouch"] = inputs["walk"] = False

        self._last_inputs = inputs
        return self.steer(me)

    def _out_of_it(self, me) -> Dict[str, Any]:
        """Do nothing, and above all see nobody: whoever is out is of no use to their team as a lookout."""
        self.last_visible, self._rumours, self._seen_parts, self._in_view = (), (), {}, {}
        self._aim_point, self._may_fire = None, False
        if self.hands is not None:
            self.hands.drop_it()
        if self.reflex is not None:
            self.reflex.forget()
        self._last_inputs = {"mx": 0.0, "mz": 0.0, "jump": False, "crouch": False, "walk": False, "fire": False, "interact": False}
        return {**self._last_inputs, "grenade": 0.0, "yaw": math.degrees(me.yaw_rad), "pitch": math.degrees(me.pitch_rad)}

    def _lead(self, me, now: float) -> Optional[Tuple[float, float, float]]:
        """Return where an enemy was just seen by anyone in the team, or heard by this bot: the nearest of those."""
        spots = [spot for spot, seen_at in self._enemy_memory_bucket().values() if now - seen_at < FRESH_SIGHT]
        spots += [r.spot for r in self._rumours if now - r.at < FRESH_NOISE and now - r.since >= self.skill.reaction]
        near = min(spots, key=lambda s: math.dist(s, (me.x, me.y, me.z)), default=None)
        return near if near is not None and math.dist(near, (me.x, me.y, me.z)) < WORTH_LOOKING else None

    # ---------- Grenades, and going together ----------
    def _dodge(self, ctx: BotContext) -> Optional[BotDecision]:
        """Get away from a grenade, unless the round is won before it goes off."""
        nav, me = self.mover.nav, ctx.me
        if self.hands is None or nav is None:
            return None
        found = self.hands.danger(me, self.team, getattr(ctx.gs, "grenades", ()), nav, ctx.now)
        if found is None:
            return None
        capture = ctx.gs.capture
        if capture is not None and capture[0] == self.team and me.carrying_flag is not None and capture[2] < found[0].goes_off_at - ctx.now:
            return None
        place = self.hands.refuge(me, found, nav, ctx.now, self.mover.path)
        return BotDecision("dodge", 120.0, place, metadata={"tactic": "dodge"}) if place is not None else None

    def _throw_as_told(self, ctx: BotContext, decision: BotDecision) -> BotDecision:
        """Throw a gadget to where the order says, from here or from a few steps away."""
        order, hands, me, nav = self.order, self.hands, ctx.me, self.mover.nav
        if order is None or order.land < 0 or hands is None or nav is None or me.grenades <= 0:
            return decision
        if order is not self._lob[0]:
            self._lob, self._lob_tries = (order, ctx.now + LOB_WITHIN), 0
        if ctx.now > self._lob[1] or ctx.visible_enemies or decision.name == "dodge" or me.carrying_flag is not None or hands.throw is not None:
            return decision
        hands.take(getattr(me, "gadget", hands.gadget))
        spots, feet = self._ground.spots, (me.x, me.y, me.z - 0.5 * PLAYER_HEIGHT)
        if spots.throws is None:
            return decision
        can, target = spots.throws.can[hands.gadget][:, order.land], tuple(float(v) for v in spots.places[order.land])
        if ctx.now >= self._lob_think and getattr(me, "on_ground", True):
            self._lob_think = ctx.now + LOB_THINK
            away = np.linalg.norm(spots.places - np.array(feet, np.float32), axis=1)
            self._lob_tries += bool(away.min() < LOB_BESIDE)
            for i in np.argsort(away)[:2]:
                guess = spots.throws.throw(hands.gadget, hands.arm, int(i), order.land) if away[i] < LOB_BESIDE else None
                if guess is not None and hands.lob(me, self.team, target, guess, nav, ctx.now):
                    return decision
        here = spots.nearest(feet)
        aside = np.where(can & (spots.walk[here] <= STEPS_ASIDE + 2.0), spots.walk[here] + (spots.walk[:, order.spot] if order.spot >= 0 else 0.0), np.inf)
        best = int(np.argmin(aside))
        if not np.isfinite(aside[best]):
            return decision  # perhaps further on
        place = tuple(float(v) for v in spots.places[best])
        if math.dist(feet, place) < LOB_BESIDE and self._lob_tries > LOB_TRIES:
            self._lob = (order, -math.inf)  # it does not work after all
            return decision
        return BotDecision("throw_from", decision.score, place, metadata={"tactic": "throw_from", "order": self._told})

    def _consider_a_throw(self, ctx: BotContext, decision: BotDecision) -> None:
        hands, me, nav = self.hands, ctx.me, self.mover.nav
        if hands is None or nav is None:
            return
        if ctx.visible_enemies or decision.name == "dodge" or me.grenades <= 0:
            hands.drop_it()  # shooting is quicker
            return
        hands.take(getattr(me, "gadget", hands.gadget))
        if hands.throw is not None or not getattr(me, "on_ground", True) or not hands.ready_to_think(ctx.now):
            return
        if me.carrying_flag is not None and decision.name != "hold_point":
            return
        if self.order is not None and self.order.land >= 0 and ctx.now <= self._lob[1] and me.carrying_flag is None:
            return  # it is for something else
        for target in self._worth_a_grenade(ctx, decision):
            if hands.prepare(me, self.team, target, nav, ctx.now):
                return

    def _worth_a_grenade(self, ctx: BotContext, decision: BotDecision) -> Iterable[Tuple[float, float, float]]:
        """Yield where to throw one, the best first, as places on the floor."""
        if self.hands.gadget in (SMOKE, SENSOR):
            yield from self._worth_smoke(ctx) if self.hands.gadget == SMOKE else self._worth_a_sensor(ctx, decision)
            return
        fuse, low = self.hands.arm.fuse, 0.5 * PLAYER_HEIGHT
        capture = ctx.gs.capture
        if capture is not None and capture[0] != self.team and capture[2] > fuse + 0.3:
            yield self._ground_at_point(ctx, capture[1], capture[0])
        if self.order is not None and self.order.grenade:
            ahead = self._ahead(ctx, self.order, fuse)
            if ahead is not None:
                yield ahead
        if random.random() > 0.3 + 0.7 * self.skill.wits:
            return  # did not think of it
        for pid, (spot, seen_at) in sorted(self._enemy_memory_bucket().items(), key=lambda e: -e[1][1]):
            if WARM[0] <= ctx.now - seen_at <= WARM[1] and _PACE.get((self.team, pid), 9.9) < STANDING:
                yield (spot[0], spot[1], spot[2] - low)

    def _floor_at(self, x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
        floor = self.mover.nav.floor_below(x, y, z)
        return (x, y, floor) if floor is not None else None

    def _worth_smoke(self, ctx: BotContext) -> Iterable[Tuple[float, float, float]]:
        """Yield where smoke would keep an enemy from seeing this team, the best first."""
        me = ctx.me
        known = [spot for spot, seen_at in self._enemy_memory_bucket().values() if ctx.now - seen_at < SMOKE_FRESH]
        capture = ctx.gs.capture
        if capture is not None and capture[0] == self.team:
            # Between whoever is capturing and the enemies nearest to them.
            holds = self._ground_at_point(ctx, capture[1], self.team)
            for spot in sorted(known, key=lambda s: math.dist(s, holds))[:2]:
                far = math.dist(spot[:2], holds[:2])
                if far > 8.0:
                    share = 6.0 / far
                    yield self._floor_at(holds[0] + (spot[0] - holds[0]) * share, holds[1] + (spot[1] - holds[1]) * share, holds[2] + 1.0) or holds
        if self._steady:
            return  # those who wait want to see, too
        for spot in sorted(known, key=lambda s: math.dist(s, (me.x, me.y, me.z))):
            far = math.dist(spot[:2], (me.x, me.y))
            share = min(SMOKE_AHEAD, 0.5 * far) / max(far, 1.0)
            place = self._floor_at(me.x + (spot[0] - me.x) * share, me.y + (spot[1] - me.y) * share, me.z + (spot[2] - me.z) * share + 0.5) if far >= SMOKE_FROM else None
            if place is not None:
                yield place
        if self.order is not None and self.order.grenade:
            ahead = self._ahead(ctx, self.order, self.hands.arm.fuse)
            if ahead is not None:
                yield ahead

    def _worth_a_sensor(self, ctx: BotContext, decision: BotDecision) -> Iterable[Tuple[float, float, float]]:
        """Yield where a sensor would watch a way that this robot does not, once it has got to where it stays."""
        if decision.name not in ("hold_place", "hold_point") or self._ground is None or self._field is None:
            return
        points = getattr(ctx.mapdata, "capture_points", None)
        if not points or not hasattr(self._ground, "ways_in"):
            return
        me = ctx.me
        end = min(range(len(points)), key=lambda i: math.dist(points[i][:2], (me.x, me.y)))
        ours = [s.at for s in self._field.sensors if s.team == self.team]
        ways = [w for w in self._ground.ways_in(self.team, end) if all(math.dist(w[:2], s[:2]) > SENSORS_APART for s in ours)]
        if decision.focus is not None:
            ways.sort(key=lambda w: -math.dist(w[:2], decision.focus[:2]))
        for x, y, z in ways:
            far = math.dist((x, y), (me.x, me.y))
            if far >= THROW_NEAREST:
                share = min(1.0, 16.0 / far)
                place = self._floor_at(me.x + (x - me.x) * share, me.y + (y - me.y) * share, me.z + (z - me.z) * share + 0.5)
                if place is not None:
                    yield place

    def _sensor_in_sight(self, me: Any, mapdata: Any) -> Optional[Tuple[float, float, float]]:
        """Return an enemy sensor that is near and in view, to be shot."""
        if self._field is None or not self._field.sensors:
            return None
        eye, clear = eye_of(me), self._clear_view(mapdata)
        near = (s.at for s in self._field.sensors if s.team != self.team and math.dist(s.at, eye) < PEST_WITHIN)
        return next((at for at in near if in_view(eye, me.yaw_rad, me.pitch_rad, at, self._fov) and clear(eye, at)), None)

    def _ground_at_point(self, ctx: BotContext, end: int, team: int) -> Tuple[float, float, float]:
        """Return where someone from a team would stand to capture, or the middle of the point if there is no telling."""
        return self._ground.holding(team, end) if self._ground is not None else ctx.mapdata.capture_points[end]

    def _ahead(self, ctx: BotContext, order: Order, fuse: float) -> Optional[Tuple[float, float, float]]:
        """Return what a grenade that was ordered is for: whoever may be waiting where this bot is going."""
        end = self._ground.end_of(order.place)
        if order.job is Job.GO:
            points = getattr(ctx.mapdata, "capture_points", None)
            if points and self._ground.at_point(order.place):
                return self._ground_at_point(ctx, end, self._enemy_team())
            return self._ground.stand(self.team, order, 0)
        flag = ctx.objective_flag(end)
        if order.job is Job.TAKE and flag is not None and flag.carried_by is None:
            # If it is away, the grenade should go off as it comes back, when everyone is waiting for it.
            back_in = flag.away_until - ctx.now if flag.away_until else None
            return (flag.x, flag.y, flag.z) if back_in is None or abs(back_in - fuse - 0.6) < 0.5 else None
        known = self._last_known_enemy(ctx.now) if order.job is Job.HUNT else None
        return (*known[0][:2], known[0][2] - 0.5 * PLAYER_HEIGHT) if known is not None and known[1] < SAME_TIME else None

    def _holds_fire(self, me, enemy, away: float, now: float) -> bool:
        """Return whether orders are not to shoot at an enemy yet. Whoever has been found out may always shoot."""
        order = self.order
        if order is None or order.fire not in (Fire.CLOSE, Fire.HOLD) or enemy.carrying_flag is not None or _faces(enemy, me):
            return False
        if order.fire is Fire.CLOSE:
            return away > handling(me).ambush
        return away > POINT_BLANK and not 0.0 < order.at <= now

    def _covers(self, me, decision: BotDecision) -> bool:
        """Return whether to shoot at a place with nobody in sight, which keeps some shots for whoever turns up."""
        order = self.order
        return (order is not None and order.fire is Fire.COVER and order.watch >= 0 and decision.name == "hold_place"
                and me.shots_remaining > COVER_LEAVES * me.shots_per_mag and math.dist(decision.focus[:2], (me.x, me.y)) <= handling(me).reach)

    def _be_on_time(self, ctx: BotContext, decision: BotDecision) -> BotDecision:
        """Set off late if the order says when to arrive. Waiting is safer here than there."""
        order, nav = self.order, self.mover.nav
        if order is None or order.at <= ctx.now or nav is None or ctx.visible_enemies or decision.name not in ("go_to_place", "get_flag"):
            return decision
        left = self.mover.left(ctx.me)
        if left and ctx.now + left / (SET_PACE * nav.run_speed) < order.at:
            decision.metadata = {**(decision.metadata or {}), "waits": True}
        return decision

    def _keep_together(self, ctx: BotContext, decision: BotDecision) -> BotDecision:
        """Wait a moment if others who are to come along are far behind."""
        order, me = self.order, ctx.me
        if order is None or not order.together or order.job not in (Job.GO, Job.TAKE) or ctx.visible_enemies or decision.name in ("dodge", "hold_place", "hold_point"):
            return decision
        going = (order.job, order.place)
        if self._waited[0] != going:
            self._waited = (going, 0.0)
        if self._waited[1] >= PATIENCE or ctx.gs.capture is not None:
            return decision
        mine = self.mover.left(me)
        for mate in ctx.teammates():
            other = ctx.gs.order_of(mate.pid) if mate.alive else None
            if other is None or not other.together or (other.job, other.place) != going:
                continue
            theirs = ctx.gs.way_left(mate.pid)
            if theirs and mine and theirs - mine > KEEP_WITHIN:
                self._waited = (going, self._waited[1] + min(0.2, max(0.0, ctx.now - self._last_wait)) if self._last_wait else 0.0)
                self._last_wait = ctx.now
                decision.metadata = {**(decision.metadata or {}), "waits": True}
                return decision
        self._last_wait = 0.0
        return decision

    def steer(self, me) -> Dict[str, Any]:
        """Carry out the last decision: move, turn and shoot. Cheap enough to run every tick."""
        inputs, now = self._last_inputs, time.time()
        dx, dy, inputs["jump"] = self.mover.steer(me, now)
        throw = self.hands.throw if self.hands is not None else None
        waits = self.last_decision is not None and (self.last_decision.metadata or {}).get("waits")
        if getattr(me, "on_ground", True) and (throw is not None or (waits and not self.mover.busy(me))):
            dx = dy = 0.0  # stand still for it
            inputs["jump"] = False
            self.mover.rest(now)
        self._turn(me, (dx, dy), now)
        inputs["grenade"] = self.hands.let_go(me, now, self.mover.nav) if throw is not None else 0.0
        if getattr(me, "on_ground", True) and throw is None:
            if self._micro_state == "peek":
                dx = dy = 0.0
            elif self._micro_state == "retreat" and self._micro_retreat_vec is not None:
                dx, dy = self._micro_retreat_vec
                if not self.mover.floor_ahead(me, dx, dy):
                    dx = dy = 0.0  # do not back off a ledge
            way = self.reflex.way(me) if self.reflex is not None and not self.mover.busy(me) else None
            if way is not None:
                (dx, dy), inputs["jump"] = way, False
                self.mover.rest(now)
        yaw = me.yaw_rad
        sin_yaw, cos_yaw = math.sin(yaw), math.cos(yaw)
        inputs["mx"] = cos_yaw * dx + sin_yaw * dy
        inputs["mz"] = -sin_yaw * dx + cos_yaw * dy
        inputs["yaw"], inputs["pitch"] = math.degrees(yaw), math.degrees(me.pitch_rad)
        inputs["fire"] = self._may_fire and self._on_target(me) and self.skill.shoots(now, 1.7 * me.pid)
        return inputs

    def _turn(self, me, heading: Tuple[float, float], now: float) -> None:
        """Turn towards the aim point, or the way the bot is going, as far as time allows."""
        # A bot that has not turned for a while, such as after respawning, does not catch up in one go.
        dt = min(max(0.0, now - self._turned_at), MAX_TURN_STEP)
        self._turned_at, was = now, me.yaw_rad
        if self.hands is not None and self.hands.throw is not None:
            step = self._turn_rate_engaged * dt
            me.yaw_rad = _turn_toward(me.yaw_rad, self.hands.throw.yaw, step)
            me.pitch_rad = _turn_toward(me.pitch_rad, self.hands.throw.pitch, step)
            self._spin = abs(_wrap_pi(me.yaw_rad - was)) / dt if dt > 0.0 else self._spin
            return
        aim, moving, level = self._aim_point, bool(heading[0] or heading[1]), eye_of(me)[2]
        if aim is None:
            aim = (me.x + heading[0], me.y + heading[1], level) if moving else (*self.enemy_base[:2], level)
        if now >= self._stray_until:
            care = handling(me).care
            error = math.radians(self.skill.aim_error) * (care if care < 1.0 and math.hypot(me.vx, me.vy) < SETTLED else 1.0)
            self._stray = (random.gauss(0.0, error), random.gauss(0.0, 0.5 * error)) if error else (0.0, 0.0)
            self._stray_until = now + STRAY_SECONDS
        yaw, pitch = self._angles_to(me, aim)
        if yaw is not None and self._on_guard and not moving:
            yaw += (WATCHING if self._steady else LOOK_AROUND) * math.sin(0.9 * now + self._glance)
        step = self._aim_rate * dt
        me.yaw_rad = _turn_toward(me.yaw_rad, me.yaw_rad if yaw is None else yaw, step)
        me.pitch_rad = _turn_toward(me.pitch_rad, pitch, step)
        self._spin = abs(_wrap_pi(me.yaw_rad - was)) / dt if dt > 0.0 else self._spin

    def _angles_to(self, me, point: Sequence[float]) -> Tuple[Optional[float], float]:
        """Return the yaw and pitch that look at a point, as well as this bot can. There is no yaw to one straight above."""
        eye = eye_of(me)
        dx, dy, dz = point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]
        away = math.hypot(dx, dy)
        return (math.atan2(-dx, dy) + self._stray[0] if away > 1e-6 else None), math.atan2(dz, away) + self._stray[1]

    def _on_target(self, me) -> bool:
        """Return True if a shot now would go through the aim point's surroundings."""
        yaw, pitch = self._angles_to(me, self._aim_point)
        off = abs(pitch - me.pitch_rad)
        if yaw is not None:
            off = max(off, abs(_wrap_pi(yaw - me.yaw_rad)) * math.cos(pitch))
        away = math.dist(eye_of(me), self._aim_point)
        if handling(me).patient:
            return off <= math.atan2(0.5 * PLAYER_RADIUS, away) and math.radians(me.spread_deg) * away <= PLAYER_RADIUS
        return off <= max(AIM_TOLERANCE, math.atan2(PLAYER_RADIUS, away))

    def debug_payload(self, me, now: float) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "pid": me.pid,
            "team": self.team,
            "time": now,
            "position": (round(me.x, 2), round(me.y, 2), round(me.z, 2)),
            "carrying_flag": getattr(me, "carrying_flag", None),
            "path_remaining": len(self.mover.path),
        }
        if self.last_decision is not None:
            payload.update(
                {
                    "behavior": self.last_decision.name,
                    "score": round(self.last_decision.score, 2),
                    "target": tuple(round(v, 2) for v in self.last_decision.target),
                }
            )
            if self.last_decision.metadata:
                payload["decision_meta"] = self.last_decision.metadata
        path = [[round(x, 2), round(y, 2)] for x, y in self.mover.path]
        if path:
            payload["path_nodes"] = path[:6]
            payload["current_target"] = path[0]
            payload["plan"] = {
                "goal": [round(v, 3) for v in self.mover.goal[:2]] if self.mover.goal else [],
                "path": path,
                "decision": getattr(self.last_decision, "name", None),
            }
        if self._squad_role is not None:
            role_payload = {
                "role": self._squad_role.name,
                "priority": round(float(self._squad_role.priority), 2),
                "target_node": getattr(self._squad_role, "target_node", None),
            }
            if self._squad_target_pos is not None:
                role_payload["target_pos"] = tuple(round(v, 2) for v in self._squad_target_pos)
            payload["squad_role"] = role_payload
        if self._micro_state:
            payload["micro_state"] = {
                "state": self._micro_state,
                "target": list(self._micro_target) if self._micro_target else None,
                "retreat_vec": list(self._micro_retreat_vec) if self._micro_retreat_vec else None,
                "suppressed_until": round(self._suppression_timer, 2),
            }
        return payload
    def nodes_with_any_tags(self, tags: Iterable[str], area: Optional[str] = None) -> List[TacticalNode]:
        index = self.nav_index
        if index is not None:
            return index.nodes_with_any_tags(tags, area)
        tags = [tag for tag in tags if tag]
        nodes = list(self.nav_nodes())
        out: List[TacticalNode] = []
        for node in nodes:
            node_tags = set(getattr(node, "tags", ()))
            if tags:
                if any(tag in node_tags for tag in tags):
                    if not area or area in node_tags:
                        out.append(node)
            elif not area or area in node_tags:
                out.append(node)
        return out
