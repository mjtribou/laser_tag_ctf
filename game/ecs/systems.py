"""ECS systems executed by the authoritative server loop."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from game.arena_features import ArenaFeatures
from game.blasters import rules_for
from game.gadgets import USUAL as USUAL_GADGET, rules_for as rules_for_gadget
from game.player_movement import PlayerMover
from game.prediction import carry_out
from game.rewind import SentUpdates
from game.shooting import (
    EYE_HEIGHT, recoil_after_shot, recoil_after_time, shot_chance, shot_direction, spread_degrees, trace,
)
from game.transform import deg_to_rad, wrap_pi

from .components import (
    CharacterBody,
    Health,
    MovementState,
    Physics,
    PlayerInfo,
    PlayerInput,
    PlayerStats,
    Position,
    Projectile,
    QueuedShot,
    Weapon,
)
from .world import System, World


CARRY_OVER = 0.05  # seconds that a shot may come early after a late one


@dataclass
class HitEvent:
    attacker_entity: int
    victim_entity: int
    hit_point: Optional[Tuple[float, float, float]]
    shot_dir: Optional[Tuple[float, float, float]]
    cause: str = "beam"
    out: bool = True  # or they can take more
    cost: float = 1.0  # how much of what they could take, in hits of the usual blaster


@dataclass
class GrenadeRequest:
    entity: int
    owner_pid: int
    power: float
    gadget: str = USUAL_GADGET


def whole(hits: float) -> float:
    """Return a number of hits without a fraction if it has none, as nobody wants to read 2.0."""
    return int(hits) if hits == int(hits) else hits


class MovementSystem(System):
    """Moves living players according to their input."""

    def __init__(
        self,
        world: World,
        mover: PlayerMover,
        features: ArenaFeatures,
        show_effect: Callable[[str, Sequence[float]], None],
    ) -> None:
        super().__init__(world)
        self.mover, self.features, self.show_effect = mover, features, show_effect

    def update(self, dt: float) -> None:
        for entity, (pos, phys, inputs, body, health) in self.world.query(
            Position, Physics, PlayerInput, CharacterBody, Health
        ):
            if not health.alive:
                continue
            move_state = self.world.get_component(entity, MovementState)
            if move_state:
                move_state.walking = bool(inputs.walk)
                move_state.crouching = bool(inputs.crouch)
            pos.yaw = wrap_pi(deg_to_rad(float(inputs.yaw)))
            pos.pitch = wrap_pi(deg_to_rad(float(inputs.pitch)))
            if inputs.moves is not None:
                effects = []
                for move in inputs.moves.take(time.time()):
                    effects += carry_out(move, self.mover, self.features, pos, phys)
            else:
                self.mover.step(
                    pos,
                    phys,
                    float(inputs.mx),
                    float(inputs.mz),
                    pos.yaw,
                    dt,
                    jump=bool(inputs.jump),
                    walk=bool(inputs.walk),
                    crouch=bool(inputs.crouch),
                )
                effects = self.features.apply(pos, phys)
            for kind, spot in effects:
                self.show_effect(kind, spot)
            body.nodepath.setPos(pos.x, pos.y, pos.z)


class CombatSystem(System):
    """Handles weapon firing, recoil, and combat resolution."""

    # Queued client shots older than this are dropped rather than fired late.
    MAX_SHOT_AGE = 0.25

    def __init__(
        self,
        world: World,
        gameplay_cfg: Dict[str, float],
        server_cfg: Dict[str, float],
        solid: Set[Tuple[int, int, int]],
        cube: float,
        now_fn = time.time,
        sent_updates: Optional[SentUpdates] = None,
    ) -> None:
        super().__init__(world)
        self.gameplay_cfg = gameplay_cfg
        self._rules: Dict[str, Dict[str, Any]] = {}
        self.server_cfg = server_cfg
        self.solid, self.cube = solid, cube
        self._now = now_fn
        self.sent_updates = sent_updates
        self.respawn_seconds = float(server_cfg.get("respawn_seconds", 5.0))
        self.grenade_supply = int(gameplay_cfg.get("grenade_supply", 1))
        self.beam_events: List[Dict[str, float]] = []
        self.hit_events: List[HitEvent] = []
        self.grenade_requests: List[GrenadeRequest] = []

    def update(self, dt: float) -> None:
        self.beam_events.clear()
        self.hit_events.clear()
        self.grenade_requests.clear()

        friendly_fire = bool(self.server_cfg.get("friendly_fire", False))

        now_t = self._now()

        ready = list(self.world.query(Position, Physics, PlayerInput, Weapon, Health, PlayerInfo))
        # Two who shoot each other at the same moment both get their shot, whoever is first in the list.
        standing = {entity for entity, comps in ready if comps[4].alive}
        for entity, comps in ready:
            pos, phys, inputs, weapon, health, info = comps
            rules = self.rules(weapon.blaster)

            if weapon.shots_remaining <= 0 and now_t >= weapon.reload_end:
                weapon.shots_remaining = weapon.shots_per_mag

            weapon.recoil_accum = recoil_after_time(rules, weapon.recoil_accum, dt)

            if entity not in standing:
                while inputs.shots:
                    self._drop_shot(inputs, weapon)
                if inputs.grenade_charge and inputs.grenade_charge > 0.0:
                    inputs.grenade_charge = 0.0
                continue

            if weapon.next_grenade_at and now_t >= weapon.next_grenade_at:
                weapon.grenades += 1
                weapon.next_grenade_at = now_t + self.wait_for(weapon.gadget) if weapon.grenades < self.grenade_supply else 0.0
            if inputs.grenade_charge and inputs.grenade_charge > 0.0:
                if weapon.grenades > 0:
                    self.grenade_requests.append(GrenadeRequest(entity, info.pid, float(inputs.grenade_charge), weapon.gadget))
                    weapon.grenades -= 1
                    weapon.next_grenade_at = weapon.next_grenade_at or now_t + self.wait_for(weapon.gadget)
                inputs.grenade_charge = 0.0

            spread_deg = spread_degrees(rules, math.hypot(phys.vx, phys.vy), phys.on_ground, weapon.recoil_accum)
            weapon.spread_deg = spread_deg

            # Bots hold ``fire``; clients queue individual shots.
            while inputs.shots and now_t - inputs.shots[0].received_at > self.MAX_SHOT_AGE:
                self._drop_shot(inputs, weapon)
            fire_pressed = bool(inputs.fire) or bool(inputs.shots)

            if fire_pressed and weapon.shots_remaining > 0 and now_t >= weapon.reload_end:
                min_dt = 1.0 / max(1e-6, float(rules.get("rapid_fire_rate_hz", 8.0)))
                if now_t - weapon.last_fire_time >= min_dt - 1e-6:
                    # Carry a little over, so that tick rounding does not lower the average fire rate.
                    weapon.last_fire_time = max(weapon.last_fire_time + min_dt, now_t - min(CARRY_OVER, 0.5 * min_dt))
                    aim = pos
                    shown = number = None  # bots react to where players are now
                    if inputs.shots:
                        shot = self._drop_shot(inputs, weapon)
                        number = shot.number
                        if self.sent_updates is not None:
                            shown = self.sent_updates.shown_at(shot.fire_timestamp, now_t)
                        aim = replace(pos, yaw=deg_to_rad(shot.yaw), pitch=deg_to_rad(shot.pitch))
                    weapon.shots_remaining = max(0, weapon.shots_remaining - 1)

                    hits: Dict[int, List[Any]] = {}  # by victim: how often, where, and from which way
                    for pellet in range(max(1, int(rules.get("pellets", 1)))):
                        hit_entity, hit_point, direction = self._apply_hitscan(entity, aim, spread_deg, number, shown, friendly_fire, weapon.blaster, pellet)
                        if hit_entity is not None:
                            hits.setdefault(hit_entity, [0, hit_point, direction])[0] += 1

                    weapon.recoil_accum = recoil_after_shot(rules, weapon.recoil_accum)
                    if weapon.shots_remaining == 0:
                        weapon.reload_end = now_t + float(rules.get("reload_seconds", 1.5))

                    if hits:
                        stats = self.world.get_component(entity, PlayerStats)
                        if stats is not None:
                            stats.landed += 1
                    for hit_entity, (times, hit_point, direction) in hits.items():
                        cost, out = times * float(rules.get("hit_cost", 1.0)), True
                        victim_health = self.world.get_component(hit_entity, Health)
                        if victim_health and victim_health.alive:
                            cost = min(cost, victim_health.hp)
                            victim_health.hp = whole(victim_health.hp - cost)
                            out = victim_health.hp <= 0
                            if out:
                                victim_health.alive = False
                                victim_health.respawn_at = now_t + self.respawn_seconds
                        self.hit_events.append(
                            HitEvent(
                                attacker_entity=entity,
                                victim_entity=hit_entity,
                                hit_point=hit_point,
                                shot_dir=direction,
                                cause="beam",
                                out=out,
                                cost=cost,
                            )
                        )

        # Late reload check (e.g. if mag emptied this frame)
        now_t = self._now()
        for _, weapon in self.world.components_of_type(Weapon).items():
            if weapon.shots_remaining <= 0 and now_t >= weapon.reload_end:
                weapon.shots_remaining = weapon.shots_per_mag

    def wait_for(self, gadget: str) -> float:
        """Return the seconds until there is another gadget after one was thrown."""
        return float(rules_for_gadget(self.gameplay_cfg, gadget).get("grenade_wait_seconds", 15.0))

    def rules(self, blaster: str) -> Dict[str, Any]:
        """Return the rules for a blaster."""
        if blaster not in self._rules:
            self._rules[blaster] = rules_for(self.gameplay_cfg, blaster)
        return self._rules[blaster]

    @staticmethod
    def _drop_shot(inputs: PlayerInput, weapon: Weapon) -> QueuedShot:
        """Take the next shot off the queue, whether or not it gets fired."""
        shot = inputs.shots.pop(0)
        if shot.number is not None:
            weapon.last_number = max(weapon.last_number, shot.number)
        return shot

    def _apply_hitscan(
        self,
        shooter_entity: int,
        aim: Position,
        spread_deg: float,
        shot_number: Optional[int],
        shown: Optional[Dict[int, Tuple[float, float, float]]],
        friendly_fire: bool,
        blaster: str,
        pellet: int = 0,
    ) -> Tuple[Optional[int], Optional[Tuple[float, float, float]], Tuple[float, float, float]]:
        """Fire one shot. Returns who it hit, where on them, and its direction."""
        shooter = self.world.get_component(shooter_entity, PlayerInfo)
        height = float(self.gameplay_cfg.get("player_height", 1.8))
        start = (aim.x, aim.y, aim.z + EYE_HEIGHT * height)
        direction = shot_direction(aim.yaw, aim.pitch, spread_deg, shot_chance(shooter.pid, shot_number, pellet))

        now_at: Dict[int, Tuple[float, float, float]] = {}
        seen_at: Dict[int, Tuple[float, float, float]] = {}
        for entity, (pos, health, info) in self.world.query(Position, Health, PlayerInfo):
            if entity == shooter_entity or not health.alive or (info.team == shooter.team and not friendly_fire):
                continue
            now_at[entity] = (pos.x, pos.y, pos.z)
            if shown is None:
                seen_at[entity] = now_at[entity]
            elif info.pid in shown:  # otherwise the shooter could not see them yet
                seen_at[entity] = shown[info.pid]

        end, victim, hit_something = trace(
            self.solid, self.cube, start, direction, float(self.gameplay_cfg.get("laser_range_m", 80.0)),
            seen_at.items(), float(self.gameplay_cfg.get("player_radius", 0.5)), height,
        )
        self._register_beam(shooter_entity, start, end, hit_something, blaster, pellet)
        if victim is None:
            return None, None, direction
        # The ragdoll is knocked back from where the player is now.
        return victim, tuple(e + n - s for e, n, s in zip(end, now_at[victim], seen_at[victim])), direction

    def _register_beam(
        self,
        shooter_entity: int,
        start: Tuple[float, float, float],
        end: Tuple[float, float, float],
        hit: bool,
        blaster: str,
        pellet: int,
    ) -> None:
        shooter_info = self.world.get_component(shooter_entity, PlayerInfo)
        if shooter_info is None:
            team = -1
            pid = None
        else:
            team = shooter_info.team
            pid = shooter_info.pid

        sx, sy, sz = start
        ex, ey, ez = end
        dx, dy, dz = ex - sx, ey - sy, ez - sz
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        self.beam_events.append(
            {
                "team": team,
                "sx": sx,
                "sy": sy,
                "sz": sz,
                "ex": ex,
                "ey": ey,
                "ez": ez,
                "len": length,
                "t": self._now(),
                "owner": pid,
                "hit": hit,
                "kind": blaster,
                "pellet": pellet,  # 0 for the first; they make one noise together
            }
        )


class CollisionSystem(System):
    """Keeps players from overlapping, and clears away old projectiles."""

    def __init__(self, world: World, mover: PlayerMover) -> None:
        super().__init__(world)
        self.mover = mover

    def late_update(self, dt: float) -> None:
        near = 2.0 * self.mover.radius * 0.98
        players = [
            (pos, body)
            for _, (pos, health, body) in self.world.query(Position, Health, CharacterBody)
            if health.alive
        ]
        for i, (a, body_a) in enumerate(players):
            for b, body_b in players[i + 1 :]:
                dx, dy = b.x - a.x, b.y - a.y
                apart = math.hypot(dx, dy)
                if apart >= near or abs(b.z - a.z) >= self.mover.height:
                    continue
                if apart < 1e-3:  # in exactly the same spot, so pick a direction
                    dx, dy, apart = 1e-3, 0.0, 1e-3
                share = 0.5 * (near - apart) / apart
                self.mover.push(a, -dx * share, -dy * share)
                self.mover.push(b, dx * share, dy * share)
                body_a.nodepath.setPos(a.x, a.y, a.z)
                body_b.nodepath.setPos(b.x, b.y, b.z)

        # Cull expired projectiles
        now_t = time.time()
        ttl_map = list(self.world.components_of_type(Projectile).items())
        for entity, projectile in ttl_map:
            if projectile.ttl > 0.0 and now_t - projectile.spawn_time >= projectile.ttl:
                self.world.remove_entity(entity)
