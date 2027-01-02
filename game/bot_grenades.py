"""What bots do about grenades: when to throw one and where, and how to get away from others."""
from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .bot_skill import BotSkill
from .bot_vision import open_between
from .constants import PLAYER_HEIGHT
from .gadgets import BLAST, GADGETS, SENSOR, SMOKE, rules_for
from .surface_nav import SurfaceNav
from .throw_book import adjust
from .throwing import Arm, Throw, aim, flight

Point = Tuple[float, float, float]

NEAREST, FARTHEST = 8.0, 28.0  # metres to a target worth a grenade
CLOSE_ENOUGH = 0.45  # of the blast's radius: how far off the target one may go off
SMOKE_WITHIN, SENSOR_WITHIN = 2.0, 3.0  # metres from where they should be that are good enough
THINK_AGAIN = 0.5  # seconds between looking for something to throw at
WARM = (0.4, 3.0)  # seconds since an enemy was last seen: long enough to have lost them, not so long that they are gone
STANDING = 2.5  # metres a second; faster ones will be elsewhere when it goes off
SAME_SPOT, SAME_TIME = 7.0, 4.0  # one grenade there is enough
HEARING = 14.0  # metres at which a bot hears a grenade land
MARGIN = 1.0  # metres it likes to be outside of a blast
CLEARLY = math.radians(1.5)  # how well it has to be aimed before letting go
PRACTISED = 0.4  # of their usual error is left for throws that they know by heart
EXACTLY = math.radians(0.2)  # the same for a throw that somebody worked out
SLID = 0.25  # metres from where the throw was planned, before it has to be planned again
FLEEING = 6.0  # metres a second
SEARCH = 500  # places to look at for shelter

_THROWN: Dict[int, List[Tuple[float, Point]]] = defaultdict(list)  # by team: when and at what


def forget_grenades() -> None:
    _THROWN.clear()


class Grenade:
    """One that has been thrown. Everyone who notices it expects it to end up in the same place."""

    def __init__(self, gid: int, team: int, owner: int, spot: Point, speed: Point, goes_off_at: float, gadget: str = BLAST) -> None:
        self.gid, self.team, self.owner, self.goes_off_at = gid, team, owner, goes_off_at
        self.spot, self.speed, self.gadget = spot, speed, gadget
        self._guess: Optional[Point] = None
        self._guessed_at = -math.inf

    def ends(self, nav: SurfaceNav, now: float) -> Point:
        if self._guess is None or now - self._guessed_at > 0.4:
            self._guess = flight(nav.solid, nav.cube, self.spot, self.speed, max(0.0, self.goes_off_at - now))[-1]
            self._guessed_at = now
        return self._guess


def blast_reaches(nav: SurfaceNav, blast: Point, feet: Sequence[float], radius: float) -> bool:
    """Return True if someone standing there would be tagged, as in the server's rules."""
    x, y, z = feet[0], feet[1], feet[2] + 0.5 * PLAYER_HEIGHT
    if math.dist(blast, (x, y, z)) > radius:
        return False
    return any(open_between(nav.solid, nav.cube, blast, (x, y, z + part * PLAYER_HEIGHT)) for part in (0.3, 0.0, -0.4))


def shelter(nav: SurfaceNav, feet: Point, blast: Point, radius: float, seconds: float) -> Optional[Point]:
    """Return the nearest place that a blast does not reach, or the farthest from it there is time to get to."""
    start = nav.nearest(feet)
    if start is None:
        return None
    limit = max(2.0, FLEEING * seconds)
    todo, seen, best = [(0.0, start)], {start}, (math.dist(feet, blast), None)
    for _ in range(SEARCH):
        if not todo:
            break
        run, cell = heapq.heappop(todo)
        spot = nav.point(cell)
        away = math.dist(spot, blast)
        if away > best[0]:
            best = away, spot
        if (cell[0] + cell[1]) % 2 == 0 and not blast_reaches(nav, blast, spot, radius + MARGIN):
            return spot
        for onward, cost, how in nav.moves(cell):
            if onward not in seen and how in ("walk", "hop", "drop") and run + cost <= limit:
                seen.add(onward)
                heapq.heappush(todo, (run + cost, onward))
    return best[1]


def _along(start: Sequence[float], path: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    """Return places every few metres along the first part of a route."""
    out, at = [], (start[0], start[1])
    for x, y in path[:4]:
        pieces = max(1, int(math.dist(at, (x, y)) / 3.0))
        out += [(at[0] + (x - at[0]) * i / pieces, at[1] + (y - at[1]) * i / pieces) for i in range(1, min(pieces, 4) + 1)]
        at = (x, y)
    return out


class Hands:
    """One bot's grenades: what it is about to throw, and those it has noticed."""

    def __init__(self, skill: BotSkill, gameplay: Mapping[str, Any]) -> None:
        self.skill = skill
        self._arms = {gadget: Arm(rules_for(gameplay, gadget)) for gadget in GADGETS}
        self.arm, self.gadget = self._arms[BLAST], BLAST
        self.radius = float(gameplay.get("grenade_radius", 5.0))
        self.throw: Optional[Throw] = None
        self._plan: Tuple[Point, Point, Tuple[float, float, float]] = ((0.0, 0.0, 0.0),) * 3  # from where, at what, and how far off
        self._guess: Optional[Tuple[float, float]] = None  # the pitch and the power of a throw that works from close by, if there is one
        self._let_go_at = 0.0
        self._think_at = 0.0
        self._noticed: Dict[int, float] = {}
        self._refuge: Tuple[Optional[int], Optional[Point]] = (None, None)

    # ---------- Getting away ----------
    def danger(self, me: Any, team: int, grenades: Sequence[Grenade], nav: SurfaceNav, now: float, friendly_fire: bool = False) -> Optional[Tuple[Grenade, Point]]:
        """Return the grenade that will tag this bot if it does nothing, and where that goes off."""
        self._noticed = {g.gid: self._noticed[g.gid] for g in grenades if g.gid in self._noticed}
        for g in grenades:
            if g.gadget != BLAST or g.owner == me.pid or (g.team == team and not friendly_fire):
                continue
            if g.gid not in self._noticed:
                eye = (me.x, me.y, me.z + 0.3 * PLAYER_HEIGHT)
                if math.dist(eye, g.spot) > HEARING and not open_between(nav.solid, nav.cube, eye, g.spot):
                    continue
                self._noticed[g.gid] = now
            if now - self._noticed[g.gid] < 0.25 + self.skill.reaction:
                continue
            blast = g.ends(nav, now)
            if math.dist((me.x, me.y), blast[:2]) < self.radius + 6.0:
                return g, blast
        return None

    def refuge(self, me: Any, found: Tuple[Grenade, Point], nav: SurfaceNav, now: float, path: Sequence[Sequence[float]] = ()) -> Optional[Point]:
        """Return where to go: away from the blast, or no farther than here if the way on leads into it. None if it does not matter."""
        grenade, blast = found
        gid, place = self._refuge
        if gid == grenade.gid and place is not None and not blast_reaches(nav, blast, place, self.radius):
            return place
        feet = (me.x, me.y, me.z - 0.5 * PLAYER_HEIGHT)
        if blast_reaches(nav, blast, feet, self.radius + MARGIN):
            place = shelter(nav, feet, blast, self.radius, grenade.goes_off_at - now)
        elif any(math.dist(feet[:2], p[:2]) < 8.0 and blast_reaches(nav, blast, (p[0], p[1], feet[2]), self.radius) for p in _along(feet, path)):
            place = feet
        else:
            return None
        self._refuge = grenade.gid, place
        return place

    # ---------- Throwing ----------
    def take(self, gadget: str) -> None:
        """Have another gadget to throw."""
        if gadget != self.gadget:
            self.gadget, self.arm, self.throw = gadget, self._arms[gadget], None

    def ready_to_think(self, now: float) -> bool:
        if now < self._think_at:
            return False
        self._think_at = now + THINK_AGAIN
        return True

    def prepare(self, me: Any, team: int, target: Point, nav: SurfaceNav, now: float) -> bool:
        """Get ready to throw one at a target, whose feet are given. Returns False if that cannot be done from here."""
        return NEAREST <= math.dist((me.x, me.y), target[:2]) <= FARTHEST and self._prepare(me, team, target, None, nav, now)

    def lob(self, me: Any, team: int, target: Point, guess: Tuple[float, float], nav: SurfaceNav, now: float) -> bool:
        """The same for a place that somebody chose, with the pitch and the power that work from close by. It may be any distance away, and round corners."""
        return self._prepare(me, team, target, guess, nav, now)

    def _prepare(self, me: Any, team: int, target: Point, guess: Optional[Tuple[float, float]], nav: SurfaceNav, now: float) -> bool:
        thrown = _THROWN[team] = [t for t in _THROWN[team] if now - t[0] < SAME_TIME]
        if any(math.dist(spot, target) < SAME_SPOT for _, spot in thrown):
            return False
        off, self._guess = math.radians(self.skill.aim_error) * (PRACTISED if guess is not None else 1.0), guess
        if not self._aim(me, target, (random.gauss(0.0, off), random.gauss(0.0, 0.5 * off), random.gauss(1.0, 0.6 * off)), nav):
            return False
        thrown.append((now, target))
        self._let_go_at = now + self.throw.power
        return True

    def _aim(self, me: Any, target: Point, off: Tuple[float, float, float], nav: SurfaceNav) -> bool:
        here = (me.x, me.y, me.z)
        near = {SMOKE: SMOKE_WITHIN, SENSOR: SENSOR_WITHIN}.get(self.gadget, CLOSE_ENOUGH * self.radius)
        if self._guess is not None:
            t = self.throw = adjust(self.arm, nav.solid, nav.cube, here, target, self._guess)
        else:
            t = self.throw = aim(self.arm, nav.solid, nav.cube, here, target, near, lambda end: blast_reaches(nav, end, target, self.radius))
        if t is None:
            return False
        self._plan = here, target, off
        self.throw = t._replace(yaw=t.yaw + off[0], pitch=t.pitch + off[1], power=max(0.05, t.power * off[2]))
        return True

    def drop_it(self) -> None:
        self.throw = None

    def let_go(self, me: Any, now: float, nav: SurfaceNav) -> float:
        """Return how hard to throw it right now, or 0 to hold on to it."""
        t = self.throw
        if t is None or now < self._let_go_at:
            return 0.0
        turn = (t.yaw - me.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        enough = CLEARLY if self._guess is None else EXACTLY
        if abs(turn) * math.cos(t.pitch) > enough or abs(t.pitch - me.pitch_rad) > enough:
            return 0.0
        start, target, off = self._plan
        if math.dist(start, (me.x, me.y, me.z)) > SLID:  # it was running when it made up its mind
            self._aim(me, target, off, nav)
            return 0.0
        self.throw = None
        return t.power
