"""What robots hear: enemies' motors, shots and so on, roughly from where they came.

game/noise.py says how loud things are and game/noise_finder.py what there is
to hear, as for players. So what gives a player away gives a robot away. Nobody
is told who made a noise or exactly where, only a guess that is worse for faint
noises and through walls.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from game.blasters import NOISES
from game.noise import Noise, Point, heard, wall_between
from game.noise_finder import NoiseFinder
from game.shooting import EYE_HEIGHT
from game.constants import PLAYER_HEIGHT

LISTEN_SECONDS = 0.1  # between two times of listening
CLEAR = 0.4  # how strong a noise has to be to be placed as well as can be
DIRECTION = (4.0, 30.0)  # degrees off, typically, for a clear noise and for the faintest
BEHIND_WALLS = 15.0  # degrees more
DISTANCE = (1.2, 1.8)  # by what factor the distance is off, typically
KEEP_ERROR = 1.0  # seconds; or else listening again and again would average it away
DROWNS = 1.0 / 3.0  # of how loud a robot's own motor is to itself: what is fainter than that, it misses
FORGET = {"motor": 4.0}  # seconds
FORGET_OTHERS = 6.0
GIVE_AWAY = ("motor", "landing", *NOISES.values(), "reload", "launch", "portal", "throw")  # where someone is
BESIDE = 2.5  # metres; how near someone is to a noise that was theirs


class Rumour(NamedTuple):
    """An enemy who was heard."""

    spot: Point  # about where
    radius: float  # how sure that is, in metres
    kind: str
    at: float  # when
    since: float  # from when on
    strength: float


class Hearing:
    def __init__(self, nav: Any, run_speed: float, capture_points: Sequence[Point] = ()) -> None:
        self._solid, self._cube, self._run, self._points = nav.solid, nav.cube, run_speed, capture_points
        self.forget()

    def forget(self) -> None:
        """Start afresh, as for a new round."""
        self._finder = NoiseFinder(self._solid, self._cube, self._points, self._run)
        self._next = 0.0
        self._shots: List[Mapping[str, Any]] = []
        self._effects: List[Mapping[str, Any]] = []
        self._errors: Dict[Tuple[int, int], Tuple[float, float, float]] = {}  # until when, and how far off
        self._heard: Dict[int, Dict[int, Rumour]] = {}  # by listener, then by whom; which nobody is told

    def shots(self, beams: Iterable[Mapping[str, Any]]) -> None:
        """Take note of shots. The lists for players are no use, as practice matches do not keep them."""
        self._shots += beams

    def effect(self, effect: Mapping[str, Any]) -> None:
        """Take note of a launch pad or portal at work."""
        self._effects.append(effect)

    def listen(self, server: Any, now: float) -> None:
        """Have everyone listen, if it is time to."""
        if now < self._next:
            return
        self._next = now + LISTEN_SECONDS
        players = [p for p in server.gs.players.values() if p.alive]
        shots, effects, self._shots, self._effects = self._shots, self._effects, [], []
        noises = self._finder.hear({
            "time": now, "beams": shots, "effects": effects,
            "players": [{"pid": p.pid, "x": p.x, "y": p.y, "z": p.z, "crouching": p.crouching or p.walking, "reload": max(0.0, p.reload_end - now)} for p in players],
            "grenades": [{"id": g.gid, "x": g.spot[0], "y": g.spot[1], "z": g.spot[2]} for g in server.thrown()],
        })
        made = [(whose, n) for n in noises if n.kind in GIVE_AWAY and (whose := self._whose(n, players)) is not None]
        by_pid = {p.pid: p for p in players}
        made += [(by_pid[pid], Noise("motor", at, much, pid)) for pid, (at, much) in self._finder.motors.items() if much > 0.0 and pid in by_pid]
        for me in players:
            mine = self._heard.setdefault(me.pid, {})
            for pid in [pid for pid, r in mine.items() if now - r.at > FORGET.get(r.kind, FORGET_OTHERS) or pid not in by_pid]:
                del mine[pid]
            ear = (me.x, me.y, me.z + EYE_HEIGHT * PLAYER_HEIGHT)
            own = heard("motor", 0.0, 0.0, self._finder.motors.get(me.pid, (ear, 0.0))[1]).strength * DROWNS
            best: Dict[int, Tuple[float, float, Noise]] = {}
            for whose, noise in made:
                if whose.team != me.team and not (noise.pid is None and self._beside(noise, players, me.team)):
                    strength, wall = self._reaches(noise, ear, own)
                    if strength > best.get(whose.pid, (0.0,))[0]:
                        best[whose.pid] = strength, wall, noise
            for pid, (strength, wall, noise) in best.items():
                before = mine.get(pid)
                spot, radius = self._guess(me.pid, pid, ear, noise.at, strength, wall, now)
                since = before.since if before is not None and now - before.at < 1.0 else now
                mine[pid] = Rumour(spot, radius, noise.kind, now, since, strength)

    @staticmethod
    def _beside(noise: Noise, players: Iterable[Any], team: int) -> bool:
        """Return whether anyone of a team is so near a noise that the team would put it down to them."""
        return any(p.team == team and math.dist((p.x, p.y, p.z), noise.at) < BESIDE for p in players)

    def _whose(self, noise: Noise, players: Iterable[Any]) -> Optional[Any]:
        near = (p for p in players if (p.pid == noise.pid if noise.pid is not None else math.dist((p.x, p.y, p.z), noise.at) < BESIDE))
        return min(near, key=lambda p: math.dist((p.x, p.y, p.z), noise.at), default=None)

    def _reaches(self, noise: Noise, ear: Point, own: float) -> Tuple[float, float]:
        """Return how much of a noise gets to an ear, and through how much wall."""
        far = math.dist(ear, noise.at)
        strength = heard(noise.kind, far, 0.0, noise.much).strength
        if strength <= own:
            return 0.0, 0.0  # looking for walls takes longer
        wall = wall_between(self._solid, self._cube, ear, noise.at)
        if wall > 0.0:
            strength = heard(noise.kind, far, wall, noise.much).strength
        return (strength, wall) if strength > own else (0.0, wall)

    def _guess(self, me: int, whose: int, ear: Point, at: Point, strength: float, wall: float, now: float) -> Tuple[Point, float]:
        until, turn, factor = self._errors.get((me, whose), (0.0, 0.0, 0.0))
        if now >= until:
            until, turn, factor = self._errors[me, whose] = now + KEEP_ERROR, random.gauss(0.0, 1.0), random.gauss(0.0, 1.0)
        faint = 1.0 - min(1.0, strength / CLEAR)
        off = math.radians(DIRECTION[0] + (DIRECTION[1] - DIRECTION[0]) * faint + (BEHIND_WALLS if wall > 0.0 else 0.0))
        times = DISTANCE[0] + (DISTANCE[1] - DISTANCE[0]) * faint
        dx, dy = at[0] - ear[0], at[1] - ear[1]
        far, angle = math.hypot(dx, dy), math.atan2(dy, dx) + max(-2.0, min(2.0, turn)) * off
        guess = far * times ** max(-1.5, min(1.5, factor))
        return (ear[0] + guess * math.cos(angle), ear[1] + guess * math.sin(angle), at[2]), max(1.5, far * (off + 0.5 * (times - 1.0)))

    # ---------- For the robots ----------
    def rumours(self, pid: int) -> List[Rumour]:
        """Return what a robot has heard lately, one for each enemy."""
        return list(self._heard.get(pid, {}).values())

    def newest(self, team: Iterable[int]) -> Optional[Rumour]:
        """Return the latest that any of these heard, and of those the one that is surest where it was."""
        return max((r for pid in team for r in self.rumours(pid)), key=lambda r: (round(r.at, 1), -r.radius), default=None)
