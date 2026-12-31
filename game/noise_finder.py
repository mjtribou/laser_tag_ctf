"""Works out what was to be heard from the updates that the server sends anyway.

Give it every update once, in order. The Android app does the same in
NoiseFinder.kt, and a test there checks that both find the same noises.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from game.blasters import NOISES, known
from game.noise import QUIETEST_FALL, Cell, Noise, Point, landing, rolling

GRAVITY = 9.81
TELEPORT = 3.0  # metres between two updates
HARDEST_BOUNCE = 12.0  # metres a second that a grenade's speed changes by
SOFTEST_BOUNCE = 2.0
BOUNCE_GAP = 0.12  # seconds between two bounces of a grenade
CAPTURE_BEAT = 0.5  # seconds
LAST_SECONDS = 5  # of a round, that are counted aloud
SAME_PLACE = 4.0  # metres between where you were when you made a noise, and where the server says it was
STALE = 2.0  # seconds


def _at(m: Mapping[str, Any]) -> Point:
    return (float(m.get("x", 0.0)), float(m.get("y", 0.0)), float(m.get("z", 0.0)))


class Wheels:
    """How fast one robot moves, and whether it falls, from where it was in each update."""

    def __init__(self) -> None:
        self.at: Optional[Point] = None
        self.speed = 0.0
        self._fall = 0.0  # the fastest it has fallen since it left the floor

    def move(self, at: Point, dt: float) -> float:
        """Take the next place. Returns how fast it hit the floor, or 0."""
        before, self.at = self.at, at
        if before is None or dt <= 0.0 or math.dist(before, at) > TELEPORT:
            self._fall = 0.0
            return 0.0
        speed = math.hypot(at[0] - before[0], at[1] - before[1]) / dt
        self.speed += (speed - self.speed) * (1.0 - math.exp(-dt / 0.08))
        up = (at[2] - before[2]) / dt
        if up < -1.0:
            self._fall = max(self._fall, -up)
            return 0.0
        fall, self._fall = self._fall, 0.0
        return fall if up < 1.5 and fall >= QUIETEST_FALL else 0.0  # going up, it was a launch pad


class NoiseFinder:
    def __init__(self, solid: Set[Cell], cube: float, capture_points: Sequence[Point], run_speed: float,
                 me: Optional[int] = None, team: Optional[int] = None) -> None:
        self._solid, self._cube, self._points = solid, cube, tuple(tuple(p) for p in capture_points)
        self._run = run_speed
        self.me, self.team = me, team  # None for someone who only watches
        self.motors: Dict[int, Tuple[Point, float]] = {}  # where each living robot is, and how loud it rolls
        self._time: Optional[float] = None
        self._beam = 0.0  # when the newest shot was
        self._told: Dict[Tuple[Any, ...], float] = {}  # what was heard already, and when
        self._wheels: Dict[int, Wheels] = {}
        self._reloading: Set[int] = set()
        self._gadgets: Set[Tuple[str, int]] = set()  # the smoke and the sensors that were there last time
        self._grenades: Dict[int, Tuple[Point, Point, float]] = {}  # where it is, how fast, and when it bounced
        self._count: Optional[Tuple[str, int]] = None
        self._beat: Optional[Tuple[int, int, int]] = None
        self._own: List[Tuple[str, Point, float]] = []

    def already(self, kind: str, at: Point) -> None:
        """Leave out a noise of your own that you have heard already, once the server tells of it."""
        self._own.append((kind, at, self._time or 0.0))

    def hear(self, update: Mapping[str, Any]) -> List[Noise]:
        """Return the noises of the time between the last update and this one."""
        now = float(update.get("time", 0.0))
        first = self._time is None
        dt = 0.0 if first else now - self._time
        if not first and dt <= 0.0:
            return []
        self._time = now
        self._own = [o for o in self._own if now - o[2] < STALE]
        out: List[Noise] = []
        self._shots(update, out)
        self._robots(update, dt, out)
        self._thrown(update, now, dt, out)
        self._features(update, out)
        self._feeds(update, now, out)
        self._round(update.get("rounds") or {}, out)
        self._told = {k: t for k, t in self._told.items() if now - t < 30.0}
        return [] if first else out  # the first one also tells of what was before you came

    # ---------- One kind after the other ----------
    def _new(self, now: float, *what: Any) -> bool:
        fresh = what not in self._told
        self._told[what] = now
        return fresh

    def _mine(self, kind: str, at: Point) -> bool:
        for own in self._own:
            if own[0] == kind and math.dist(own[1], at) < SAME_PLACE:
                self._own.remove(own)
                return True
        return False

    def _shots(self, update: Mapping[str, Any], out: List[Noise]) -> None:
        new = sorted((b for b in update.get("beams", ()) if b["t"] > self._beam and not b.get("pellet")), key=lambda b: b["t"])
        for beam in new:
            self._beam = beam["t"]
            start, end, owner = (beam["sx"], beam["sy"], beam["sz"]), (beam["ex"], beam["ey"], beam["ez"]), beam.get("owner")
            if owner is not None and owner == self.me:
                continue  # heard when you fired
            out.append(Noise(NOISES[known(beam.get("kind"))], start, 1.0, owner))
            if beam.get("hit", True):
                out.append(self.struck(start, end, None, update.get("players", ())))

    def struck(self, start: Point, end: Point, victim: Optional[int], players: Sequence[Mapping[str, Any]] = ()) -> Noise:
        """Return the noise at the far end of a shot that hit something: a wall, or else a robot."""
        far = max(1e-6, math.dist(start, end))
        way = tuple((e - s) / far for s, e in zip(start, end))
        inside = tuple(math.floor((e + 0.02 * w) / self._cube) for e, w in zip(end, way))
        if victim is None and inside in self._solid:
            return Noise("wall_hit", end)
        if victim is None:
            victim = min(((math.dist(_at(p), end), p["pid"]) for p in players), default=(0.0, None))[1]
        if victim is not None and victim == self.me:  # you hear which side it came from
            end = tuple(e - min(2.0, far) * w for e, w in zip(end, way))
        return Noise("robot_hit", end, 1.0, victim)

    def _robots(self, update: Mapping[str, Any], dt: float, out: List[Noise]) -> None:
        self.motors = {}
        wheels: Dict[int, Wheels] = {}
        for p in update.get("players", ()):
            pid = p["pid"]
            if pid == self.me or not p.get("alive", True):
                continue
            at = _at(p)
            mine = wheels[pid] = self._wheels.get(pid) or Wheels()
            fell = mine.move(at, dt)
            if fell:
                out.append(Noise("landing", at, landing(fell), pid))
            self.motors[pid] = (at, rolling(mine.speed, self._run, bool(p.get("crouching"))))
            if float(p.get("reload", 0.0)) > 0.0:
                if pid not in self._reloading:
                    out.append(Noise("reload", at, 1.0, pid))
                self._reloading.add(pid)
            else:
                self._reloading.discard(pid)
        self._wheels = wheels

    def _thrown(self, update: Mapping[str, Any], now: float, dt: float, out: List[Noise]) -> None:
        grenades = {}
        for g in update.get("grenades", ()):
            at, was = _at(g), self._grenades.get(g["id"])
            if was is None:
                if not self._mine("throw", at):
                    out.append(Noise("throw", at))
                grenades[g["id"]] = (at, None, now)
                continue
            before, speed, bounced = was
            going = tuple((a - b) / max(1e-3, dt) for a, b in zip(at, before))
            if speed is not None:
                expected = (speed[0], speed[1], speed[2] - GRAVITY * dt)
                hard = math.dist(going, expected)
                if hard >= SOFTEST_BOUNCE and now - bounced >= BOUNCE_GAP:
                    out.append(Noise("bounce", at, min(1.0, hard / HARDEST_BOUNCE)))
                    bounced = now
            grenades[g["id"]] = (at, going, bounced)
        self._grenades = grenades
        for e in update.get("explosions", ()):
            if e.get("id") is None or self._new(now, "blast", e["id"]):
                out.append(Noise("blast", _at(e)))
        there = {(kind, thing["id"]): _at(thing) for kind, key in (("smoke", "smoke"), ("sensor", "sensors")) for thing in update.get(key, ())}
        out += [Noise(kind, at) for (kind, number), at in there.items() if (kind, number) not in self._gadgets]
        self._gadgets = set(there)

    def _features(self, update: Mapping[str, Any], out: List[Noise]) -> None:
        for e in update.get("effects", ()):
            if e.get("kind") in ("launch", "portal") and not self._mine(e["kind"], _at(e)):
                out.append(Noise(e["kind"], _at(e)))

    def _feeds(self, update: Mapping[str, Any], now: float, out: List[Noise]) -> None:
        players = {p["pid"]: p for p in update.get("players", ())}

        def place(pid: Any) -> Optional[Point]:
            return _at(players[pid]) if pid in players else None

        for e in update.get("killfeed", ()):
            victim, attacker = e.get("victim"), e.get("attacker")
            if not self._new(now, "out", e["t"], victim):
                continue
            if place(victim) is not None:
                out.append(Noise("out", place(victim), 1.0, victim))
            if attacker is not None and attacker == self.me and victim != self.me:
                out.append(Noise("tagged", None, 1.0, victim))
        for e in update.get("messages", ()):
            actor, event = e.get("actor"), e.get("event")
            if not self._new(now, "news", e["t"], event, actor):
                continue
            if event in ("pickup", "drop") and place(actor) is not None:
                out.append(Noise("flag_taken" if event == "pickup" else "flag_dropped", place(actor), 1.0, actor))
            elif event == "round_start" or (event == "match_start" and not update.get("rounds")):
                out.append(Noise("round_start"))
            elif event == "round_draw":
                out.append(Noise("round_drawn"))
            elif event in ("round_win", "capture"):
                team = e.get("team") if event == "round_win" else players.get(actor, {}).get("team")
                out.append(Noise("round_won" if self.team is None or team == self.team else "round_lost"))

    def _round(self, rounds: Mapping[str, Any], out: List[Noise]) -> None:
        """Count down to the start and the end of a round, and beat time while someone captures."""
        phase, left = rounds.get("phase"), float(rounds.get("seconds", 0.0))
        count = (phase, math.ceil(left)) if phase == "ready" or (phase == "live" and left <= LAST_SECONDS) else None
        if count is not None and count != self._count and count[1] > 0:
            out.append(Noise("countdown"))
        self._count = count
        capture = rounds.get("capture") if phase == "live" else None
        if not capture:
            self._beat = None
            return
        whole, point = max(0.1, float(capture.get("of", 5.0))), int(capture.get("point") or 0)
        held = whole - float(capture["seconds"])
        beat = (int(capture["team"]), point, int(held / CAPTURE_BEAT))
        if beat != self._beat and point < len(self._points):
            x, y, z = self._points[point]
            out.append(Noise("capturing", (x, y, z + 1.0), 0.5 + 0.5 * min(1.0, held / whole)))
        self._beat = beat


class OwnNoises:
    """What you do yourself, from where your own game has you, so that you hear it at once."""

    def __init__(self, run_speed: float, jump_speed: float) -> None:
        self._run, self._jump = run_speed, jump_speed
        self._before: Optional[Tuple[Point, Point]] = None  # where, and how fast
        self.motor = 0.0

    def stop(self) -> None:
        """You are out, or have yet to come back."""
        self._before, self.motor = None, 0.0

    def move(self, at: Point, speed: Point, crouching: bool) -> List[Noise]:
        """Take where you are now, and return what noise it made to get there."""
        before, self._before = self._before, (at, speed)
        self.motor = rolling(math.hypot(speed[0], speed[1]), self._run, crouching)
        if before is None:
            return []
        (was, went), out = before, []
        if math.dist(was, at) > TELEPORT:
            out += [Noise("portal", was), Noise("portal", at)]
        elif speed[2] > self._jump + 1.0 and speed[2] > went[2] + 1.0:
            out.append(Noise("launch", at))
        elif went[2] < -QUIETEST_FALL and speed[2] > -1.0:
            out.append(Noise("landing", at, landing(-went[2])))
        return out
