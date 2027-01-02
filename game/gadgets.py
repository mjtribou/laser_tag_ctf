"""What players take along besides a blaster, and what is left of it in the arena: clouds of smoke, and sensors.

A gadget is thrown like a grenade. Which numbers each has is under "gadgets" in
the settings for gameplay, where it only says how it differs from the blast.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .bot_vision import body_points

Point = Tuple[float, float, float]
Clear = Callable[[Point, Point], bool]

BLAST, SMOKE, SENSOR = "blast", "smoke", "sensor"
GADGETS = (BLAST, SMOKE, SENSOR)  # in the order in which they are listed, and in which networks know them
USUAL = BLAST
ABOUT = {  # for those who have to choose
    BLAST: ("Blast", "takes two bars from whoever is near when it goes off"),
    SMOKE: ("Smoke", "nobody sees through the cloud"),
    SENSOR: ("Sensor", "shows enemies near it on your team's map"),
}
GROWS, FADES = 0.5, 1.0  # seconds until a cloud is there, and in which it goes
THICK = 1.0  # metres of smoke that nobody sees through
LOOKS_EVERY = 0.2  # seconds between a sensor's looks around
STANDS = 0.3  # metres from the floor to a sensor's eye
HIT_WITHIN = 0.35  # metres from it at which a shot breaks a sensor


def rules_for(gameplay: Mapping[str, Any], gadget: str) -> Dict[str, Any]:
    """Return the rules of the game for whoever has this gadget."""
    return {**gameplay, **(gameplay.get("gadgets") or {}).get(gadget, {})}


def allowed(gameplay: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return the gadgets there are to choose from."""
    return tuple(g for g in GADGETS if g == USUAL or g in (gameplay.get("gadgets") or {}))


@dataclass
class Cloud:
    cid: int
    at: Point
    began: float
    radius: float
    seconds: float

    def size(self, now: float) -> float:
        """Return how far it goes from its middle at the moment, or 0 where one can see through it."""
        age = now - self.began
        if not 0.0 <= age < self.seconds - 0.5 * FADES:
            return 0.0
        return self.radius * min(1.0, age / GROWS)


@dataclass
class Sensor:
    sid: int
    team: int
    owner: int
    at: Point  # of its eye
    until: float
    reach: float
    sees: bool = False
    looks_at: float = field(default=0.0, repr=False)  # when it looks next


NOTICED = 25.0  # metres at which a robot sees a sensor being put down


def smoke_between(a: Sequence[float], b: Sequence[float], middle: Sequence[float], radius: float) -> float:
    """Return how many metres of the way from ``a`` to ``b`` are within a ball."""
    way = [q - p for p, q in zip(a, b)]
    length = math.sqrt(sum(v * v for v in way))
    if length < 1e-6 or radius <= 0.0:
        return 0.0
    nearest = sum(w * (m - p) for w, m, p in zip(way, middle, a)) / length  # from a, along the way
    off = sum((m - p) ** 2 for m, p in zip(middle, a)) - nearest * nearest
    if off >= radius * radius:
        return 0.0
    half = math.sqrt(radius * radius - off)
    return max(0.0, min(length, nearest + half) - max(0.0, nearest - half))


class Field:
    """The smoke and the sensors in an arena."""

    def __init__(self, now: Callable[[], float]) -> None:
        self._now = now
        self.clouds: List[Cloud] = []
        self.sensors: List[Sensor] = []
        self.noticed: Dict[int, List[Tuple[str, Point]]] = {}  # by team: what the other one has thrown in this round, and where it went off

    def clear(self) -> None:
        self.noticed.clear()
        self.clouds.clear()
        self.sensors.clear()

    def add_smoke(self, cid: int, at: Point, rules: Mapping[str, Any]) -> None:
        self.clouds.append(Cloud(cid, at, self._now(), float(rules.get("smoke_radius", 4.5)), float(rules.get("smoke_seconds", 8.0))))

    def add_sensor(self, sid: int, team: int, owner: int, at: Point, rules: Mapping[str, Any]) -> None:
        """Put one down. Everyone has only one at a time, so an earlier one goes."""
        self.sensors = [s for s in self.sensors if s.owner != owner]
        self.sensors.append(Sensor(sid, team, owner, at, self._now() + float(rules.get("sensor_seconds", 30.0)), float(rules.get("sensor_reach", 9.0))))

    def notice(self, team: int, gadget: str, at: Point) -> None:
        """A team has seen or heard something of the other one's go off."""
        self.noticed.setdefault(team, []).append((gadget, at))

    # ---------- Smoke ----------
    def hides(self, a: Sequence[float], b: Sequence[float]) -> bool:
        """Return whether there is too much smoke between two places to see from one to the other."""
        if not self.clouds:
            return False
        now = self._now()
        return sum(smoke_between(a, b, c.at, c.size(now)) for c in self.clouds) > THICK

    def through(self, clear: Clear) -> Clear:
        """Return a test for whether one can see from place to place, from one that only knows walls."""
        return (lambda a, b: not self.hides(a, b) and clear(a, b)) if self.clouds else clear

    # ---------- Sensors ----------
    def update(self, players: Iterable[Any], clear: Clear, report: Callable[[int, Any, float], None]) -> None:
        """Let smoke go and sensors look around. ``report`` is told the team, the enemy it found and when."""
        now = self._now()
        self.clouds = [c for c in self.clouds if now < c.began + c.seconds]
        self.sensors = [s for s in self.sensors if now < s.until]
        for s in self.sensors:
            if now < s.looks_at:
                continue
            s.looks_at, s.sees = now + LOOKS_EVERY, False
            sees = self.through(clear)
            for p in players:
                if p.team != s.team and p.alive and math.dist(s.at, (p.x, p.y, p.z)) <= s.reach and any(sees(s.at, q) for q in body_points(s.at, p)):
                    s.sees = True
                    report(s.team, p, now)

    def shot(self, team: int, start: Point, end: Point) -> None:
        """Break the sensors of the other team that a shot touches."""
        self.sensors = [s for s in self.sensors if s.team == team or _off_line(s.at, start, end) > HIT_WITHIN]

    def blast(self, team: Optional[int], at: Point, radius: float, clear: Clear) -> None:
        """Break the sensors of the other team near a blast."""
        self.sensors = [s for s in self.sensors if s.team == team or math.dist(s.at, at) > radius or not clear(at, s.at)]

    def snapshot(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return what clients need to show it. Empty most of the time."""
        now, out = self._now(), {}

        def place(at: Point) -> Dict[str, float]:
            return {k: round(float(v), 2) for k, v in zip("xyz", at)}

        if self.clouds:
            out["smoke"] = [{"id": c.cid, **place(c.at), "r": c.radius, "age": round(now - c.began, 2), "of": c.seconds} for c in self.clouds]
        if self.sensors:
            out["sensors"] = [{"id": s.sid, "team": s.team, **place(s.at), "reach": s.reach, "sees": s.sees} for s in self.sensors]
        return out


def _off_line(p: Point, a: Point, b: Point) -> float:
    """Return how far a place is from the line between two others."""
    way = [q - o for o, q in zip(a, b)]
    length = sum(v * v for v in way)
    share = 0.0 if length < 1e-9 else max(0.0, min(1.0, sum(w * (v - o) for w, v, o in zip(way, p, a)) / length))
    return math.dist(p, [o + share * w for o, w in zip(a, way)])
