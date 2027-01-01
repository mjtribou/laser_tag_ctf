"""Game mode base classes and helpers."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, TYPE_CHECKING

from game.blasters import BLASTERS, rules_for
from game.constants import TEAM_BLUE, TEAM_RED
from game.ecs import (
    CharacterBody,
    FlagCarrier,
    Health,
    MovementState,
    Physics,
    PlayerInfo,
    PlayerInput as ECSPlayerInput,
    PlayerStats,
    Position,
    Weapon,
)

if TYPE_CHECKING:  # pragma: no cover - imported for typing only
    from server import LaserTagServer
    from game.ecs import CombatSystem, CollisionSystem, MovementSystem
    from game.ecs.views import PlayerView, FlagView


@dataclass
class ModeSystems:
    """Container bundling the ECS systems a mode contributes."""

    pre_physics: List[Any]
    post_physics: List[Any]
    movement: Optional["MovementSystem"] = None
    combat: Optional["CombatSystem"] = None
    collision: Optional["CollisionSystem"] = None


class GameMode:
    """Abstract game mode facade used by the authoritative server."""

    uses_commanders = False  # whether their orders make sense in this mode

    def __init__(self, server: "LaserTagServer", cfg: Dict[str, Any]) -> None:
        self.server = server
        self.cfg = cfg

    # --- Lifecycle --------------------------------------------------
    def setup(self) -> None:
        """Called once the server has finished constructing core state."""

    def build_systems(self) -> ModeSystems:
        """Create the ECS systems this mode requires."""

        from game.ecs import CombatSystem, CollisionSystem, MovementSystem

        gameplay_cfg = self.server.cfg.get("gameplay", {})
        server_cfg = self.server.cfg.get("server", {})

        movement = MovementSystem(
            self.server.ecs, self.server.player_mover, self.server.arena_features, self.server.add_effect
        )
        combat = CombatSystem(
            self.server.ecs,
            gameplay_cfg,
            server_cfg,
            self.server.nav.solid,
            self.server.nav.cube,
            now_fn=time.time,
            sent_updates=self.server.sent_updates,
        )
        collision = CollisionSystem(self.server.ecs, self.server.player_mover)
        return ModeSystems(
            pre_physics=[movement, combat],
            post_physics=[movement, collision],
            movement=movement,
            combat=combat,
            collision=collision,
        )

    # --- Team & HUD data -------------------------------------------
    def teams(self) -> Iterable[int]:
        """Return the team identifiers the mode supports."""

        return (TEAM_RED, TEAM_BLUE)

    def team_snapshot(self) -> Dict[int, Dict[str, Any]]:
        """Return scoreboard payload for each team."""

        captures = self.server.team_captures
        return {int(team): {"captures": captures.get(team, 0)} for team in self.teams()}

    # --- Player lifecycle ------------------------------------------
    def select_team(self) -> int:
        """Choose the team for a newly joining player.

        Humans are balanced first, since bots make room for them.
        """

        def load(team: int) -> Tuple[int, int]:
            members = [p for p in self.server.player_views.values() if p.team == team]
            return sum(1 for p in members if not p.is_bot), len(members)

        return TEAM_RED if load(TEAM_RED) <= load(TEAM_BLUE) else TEAM_BLUE

    def spawn_location(self, team: int) -> Tuple[float, float, float, float]:
        """Return (x, y, z, yaw_rad) for the given team."""

        base = self.server.mapdata.red_base if team == TEAM_RED else self.server.mapdata.blue_base
        x, y, z = self.server._find_safe_spawn_near(base)
        yaw_rad = 0.0 if team == TEAM_RED else math.pi
        return x, y, z, yaw_rad

    def create_player_info(self, pid: int, name: str, team: int, is_bot: bool) -> PlayerInfo:
        return PlayerInfo(pid=pid, name=name, team=team, is_bot=is_bot)

    def create_weapon(self, team: int, is_bot: bool) -> Weapon:
        gameplay = self.server.cfg.get("gameplay", {})
        shots_per_mag = int(gameplay.get("shots_per_mag", 20))
        return Weapon(
            shots_remaining=shots_per_mag,
            shots_per_mag=shots_per_mag,
            spread_deg=float(gameplay.get("base_spread_deg", 1.0)),
            grenades=int(gameplay.get("grenade_supply", 1)),
        )

    def create_health(self, team: int, is_bot: bool) -> Health:
        hits = max(1, int(self.server.cfg.get("gameplay", {}).get("hits_to_tag", 1)))
        return Health(hp=hits, max_hp=hits, alive=True, respawn_at=0.0)

    def create_player_stats(self) -> PlayerStats:
        return PlayerStats()

    def create_flag_carrier(self) -> FlagCarrier:
        return FlagCarrier(flag_team=None)

    def capture_under_way(self) -> Optional[Tuple[int, int, float]]:
        """Return which team is on a capture point with a flag, which point, and the seconds left, in modes that have them."""
        return None

    def bots_may_change(self) -> bool:
        """Return True if bots may be added or removed right now, to make up the teams."""

        return True

    def add_player(self, name: str, is_bot: bool = False, team: Optional[int] = None) -> int:
        """Create a new player controlled by a client or bot."""

        if team is None:
            team = self.select_team()
        pid = self.server.next_pid
        self.server.next_pid += 1

        x, y, z, yaw_rad = self.spawn_location(team)

        entity = self.server.ecs.create_entity()
        self.server.pid_to_entity[pid] = entity
        self.server.entity_to_pid[entity] = pid

        position = Position(x=x, y=y, z=z, yaw=yaw_rad, pitch=0.0)
        physics = Physics(vx=0.0, vy=0.0, vz=0.0, on_ground=True)
        movement = MovementState()
        inputs = ECSPlayerInput(yaw=math.degrees(yaw_rad), pitch=0.0)
        info = self.create_player_info(pid, name, team, is_bot)
        weapon = self.create_weapon(team, is_bot)
        health = self.create_health(team, is_bot)
        stats = self.create_player_stats()
        carrier = self.create_flag_carrier()

        self.server.ecs.add_component(entity, position)
        self.server.ecs.add_component(entity, physics)
        self.server.ecs.add_component(entity, movement)
        self.server.ecs.add_component(entity, inputs)
        self.server.ecs.add_component(entity, info)
        self.server.ecs.add_component(entity, weapon)
        self.server.ecs.add_component(entity, health)
        self.server.ecs.add_component(entity, stats)
        self.server.ecs.add_component(entity, carrier)

        from game.ecs.views import PlayerView

        player_view = PlayerView(
            pid=pid,
            info=info,
            position=position,
            physics=physics,
            movement=movement,
            weapon=weapon,
            health=health,
            stats=stats,
            flag_carrier=carrier,
        )
        self.server.player_views[pid] = player_view

        self.server._create_character(entity, pid, (x, y, z))

        if is_bot:
            brain = self.create_bot_brain(player_view)
            if brain is not None:
                self.server.bot_brains[pid] = brain

        print(f"[join] {'bot ' if is_bot else ''}pid={pid} name={name} team={'RED' if team==TEAM_RED else 'BLUE'}")
        return pid

    def create_bot_brain(self, player: "PlayerView"):
        """Return an optional bot brain for ``player``."""

        if not player.is_bot:
            return None

        from game.bot_ai import AStarBotBrain
        from game.bot_skill import roll
        from game.reflexes import Reflex

        team = player.team
        base_pos = self.server.mapdata.red_base if team == TEAM_RED else self.server.mapdata.blue_base
        enemy_base = self.server.mapdata.blue_base if team == TEAM_RED else self.server.mapdata.red_base

        bot_cfg = self.server.cfg.get("server", {}).get("bot", {})
        target_players = bool(bot_cfg.get("target_players", True))
        turn_cfg = bot_cfg.get("turn_rates", {})
        idle_turn = float(turn_cfg.get("idle", 240.0))
        engaged_turn = float(turn_cfg.get("engaged", 420.0))
        engagement_range = float(bot_cfg.get("engagement_range_m", 40.0))
        target_acquire_range = float(bot_cfg.get("target_acquire_range_m", max(engagement_range, 45.0)))
        if target_acquire_range < engagement_range:
            target_acquire_range = engagement_range

        dealt = self.server.dealt_skills.get(team)
        brain = AStarBotBrain(
            team,
            base_pos,
            enemy_base,
            target_players=target_players,
            nav_graph=self.server.nav_graph,
            idle_turn_rate_deg=idle_turn,
            engaged_turn_rate_deg=engaged_turn,
            engagement_range_m=engagement_range,
            target_acquire_range_m=target_acquire_range,
            fov_deg=bot_cfg.get("fov_deg", (90.0, 60.0)),
            skill=dealt.pop() if dealt else roll(self._skill_settings(bot_cfg, team)),
            gameplay=self.server.cfg.get("gameplay", {}) if bot_cfg.get("grenades", True) else None,
        )
        reflexes = self.server.reflexes[team]
        brain.reflex = Reflex(reflexes) if reflexes is not None else None
        return brain

    @staticmethod
    def _skill_settings(bot_cfg: Dict[str, Any], team: int) -> Optional[Dict[str, Any]]:
        """Return the settings for a team's bots, which may be the same for both or given by colour."""
        skill = bot_cfg.get("skill") or {}
        return skill.get("red" if team == TEAM_RED else "blue", skill)

    def may_change_blaster(self, pid: int) -> bool:
        """Return whether someone can take another blaster right now. In any case they can on coming back."""

        return False

    def _same_blaster_limit(self, members: int) -> int:
        """Return how many in a team may have the same blaster. Big teams need more, or there would not be enough for all."""

        limit = int(self.server.cfg.get("gameplay", {}).get("same_blaster_limit", 0))
        return max(limit, math.ceil(members / len(BLASTERS))) if limit > 0 else members

    def blasters_left(self, team: int) -> Tuple[int, ...]:
        """Return how many of a team's bots can have each blaster once its people have theirs, or nothing if there is no limit."""

        if int(self.server.cfg.get("gameplay", {}).get("same_blaster_limit", 0)) <= 0:
            return ()
        members = [pid for pid, p in self.server.gs.players.items() if p.team == team]
        have, limit = self.shares(team), self._same_blaster_limit(len(members))
        people = Counter(have[pid] for pid in members if pid not in self.server.bot_brains)
        return tuple(limit - people[b] for b in BLASTERS)

    def shares(self, team: int, changing: Optional[int] = None) -> Dict[int, str]:
        """Return who in a team gets which blaster: what they want, as long as there is one left.

        Those who can not change now keep theirs, except for whoever is ``changing``
        anyway. Then people come before bots, and among people whoever asked first.
        """

        def part(pid: int, kind: Any) -> Any:
            return self.server.ecs.get_component(self.server.pid_to_entity[pid], kind)

        def turn(pid: int) -> Tuple[bool, float, int]:
            bot = pid in self.server.bot_brains
            return bot, 0.0 if bot else part(pid, PlayerInfo).asked_at, pid

        members = {pid: p for pid, p in self.server.gs.players.items() if p.team == team}
        limit = self._same_blaster_limit(len(members))
        out = {pid: part(pid, Weapon).blaster for pid, p in members.items() if p.alive and pid != changing and not self.may_change_blaster(pid)}
        for pid in sorted(members.keys() - out.keys(), key=turn):
            have, wanted = Counter(out.values()), part(pid, PlayerInfo).wants
            out[pid] = wanted if have[wanted] < limit else min(BLASTERS, key=lambda b: have[b])
        return out

    def share_out_blasters(self, team: int) -> None:
        """Give everyone in a team who can change the blaster that is theirs now."""

        for pid, blaster in self.shares(team).items():
            if self.may_change_blaster(pid) and self.server.ecs.get_component(self.server.pid_to_entity[pid], Weapon).blaster != blaster:
                self._hand_out(pid, blaster)

    def hand_out_blaster(self, pid: int) -> None:
        """Give a player the blaster they want, or another if too many in their team have that one."""

        team = self.server.gs.players[pid].team
        self._hand_out(pid, self.shares(team, pid)[pid])

    def _hand_out(self, pid: int, blaster: str) -> None:
        entity = self.server.pid_to_entity[pid]
        weapon, info = (self.server.ecs.get_component(entity, kind) for kind in (Weapon, PlayerInfo))
        rules = rules_for(self.server.cfg.get("gameplay", {}), blaster)
        weapon.blaster, weapon.gadget = blaster, info.wants_gadget
        weapon.shots_per_mag = weapon.shots_remaining = int(rules.get("shots_per_mag", 20))
        weapon.reload_end = weapon.recoil_accum = weapon.last_fire_time = 0.0
        weapon.spread_deg = float(rules.get("base_spread_deg", 1.0))

    def respawn_player(self, pid: int) -> None:
        """Reset state and move the player to a spawn location."""

        player = self.server.gs.players.get(pid)
        if not player:
            return

        self.server._remove_corpse(pid)

        x, y, z, yaw_rad = self.spawn_location(player.team)
        player.x, player.y, player.z = x, y, z
        player.yaw_rad = yaw_rad
        player.pitch_rad = 0.0
        player.vx = player.vy = player.vz = 0.0
        player.on_ground = True
        player.crouching = False
        player.walking = False
        player.carrying_flag = None
        player.alive = True
        player.respawn_at = 0.0

        self.hand_out_blaster(pid)
        player.grenades = int(self.server.cfg.get("gameplay", {}).get("grenade_supply", 1))

        mover = getattr(self.server.bot_brains.get(pid), "mover", None)
        if mover is not None:
            mover.new_life()
            if self.server.bot_brains[pid].reflex is not None:
                self.server.bot_brains[pid].reflex.forget()
            if self.server.bot_brains[pid].hands is not None:
                self.server.bot_brains[pid].hands.drop_it()

        entity = self.server.pid_to_entity.get(pid)
        if entity is not None:
            inputs = self.server.ecs.get_component(entity, ECSPlayerInput)
            if inputs:
                inputs.yaw = math.degrees(yaw_rad)
                inputs.pitch = 0.0
                inputs.mx = 0.0
                inputs.mz = 0.0
                inputs.fire = False
                inputs.jump = False
                inputs.walk = False
                inputs.crouch = False
                inputs.shots.clear()

            body = self.server.ecs.get_component(entity, CharacterBody)
            if body is None:
                self.server._create_character(entity, pid, (x, y, z))
            else:
                body.nodepath.setPos(x, y, z)

            health = self.server.ecs.get_component(entity, Health)
            if health:
                max_hp = getattr(health, "max_hp", 1) or 1
                health.hp = max(1, int(max_hp))
                health.alive = True
                health.respawn_at = 0.0

    # --- Match lifecycle ---------------------------------------------
    def reset_match(self) -> None:
        """Clear scores, stats and flags, and respawn everyone for a new match."""

        for team in self.server.team_captures:
            self.server.team_captures[team] = 0
        for flag in self.server.gs.flags.values():
            flag.carried_by = None
            flag.at_base = True
            flag.x, flag.y, flag.z = self.server._flag_home_pos(flag)
            flag.dropped_at_time = flag.away_until = 0.0
        for pid, player in list(self.server.gs.players.items()):
            player.tags = player.outs = player.captures = player.defences = 0
            self.respawn_player(pid)

    # --- Per-frame hooks ---------------------------------------------
    def pre_tick(self, now_t: float) -> None:
        """Called at the start of each simulation tick."""

    def after_flag_interactions(self, dt: float) -> None:
        """Called after flag touch checks each tick."""

    # --- Core behaviour ----------------------------------------------
    def handle_flag_touch(self, player: "PlayerView", team_flag: int, flag: "FlagView") -> bool:
        """Return True if the mode consumed the interaction with ``flag``."""

        return False

    def respawns_locked(self) -> bool:
        """Return True if players should not respawn this frame."""

        return False

    def may_shoot(self) -> bool:
        """Return whether shots and grenades count at this moment."""
        return True

    def frozen(self, pid: Optional[int] = None) -> bool:
        """Return True while everyone has to wait where they are."""

        return False

    def flag_return_seconds(self) -> float:
        """Return how long a dropped flag lies about before it goes home. 0 for not at all."""

        return float(self.server.cfg["server"]["flag_return_seconds"])

    def check_objectives(self) -> None:
        """Evaluate win conditions and objective progress for the mode."""

    def snapshot(self, now_t: float) -> Optional[Dict[str, Any]]:
        """Return the state of the round for clients, in modes that have them."""

        return None

    # --- Extension points used by derived modes ----------------------
    def on_neutral_flag_delivered(self, carrier: "PlayerView", flag: "FlagView") -> bool:
        """Hook when a neutral flag carrier reaches their home base."""

        return False
