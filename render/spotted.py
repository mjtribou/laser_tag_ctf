"""Robots that fade away once they are out, and marks for enemies whom your teammates see but you do not.

The Android app has the same in Spotted.kt.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from panda3d.core import NodePath, Point3, TransparencyAttrib

from game.gadgets import smoke_between
from game.shooting import distance_to_wall

from . import icons
from .canvas import Canvas, Color, Part
from .guide import on_screen
from .mini_map import FADES

Point = Tuple[float, float, float]
GONE, WHOLE = 1.5, 0.7  # seconds after which someone who is out cannot be seen any more, and until when they can be seen well
FRESH = 0.25  # seconds since an enemy was seen, up to which they are where they are now
FAINTEST = 0.2
THICK = 1.0  # metres of smoke that nobody sees through


class Fading:
    """Knows how well those who are out can still be seen."""

    def __init__(self) -> None:
        self._there: Set[int] = set()  # who has been seen in one piece
        self._out: Dict[int, float] = {}  # since when they are not

    def share(self, pid: int, alive: bool, now: float) -> float:
        """Return how much there is to see of someone, from 0 to 1. Whoever was out before we came is gone already."""
        if alive:
            self._there.add(pid)
            self._out.pop(pid, None)
            return 1.0
        if pid not in self._out:
            self._out[pid] = now if pid in self._there else -math.inf
            self._there.discard(pid)
        return max(0.0, min(1.0, (GONE - (now - self._out[pid])) / (GONE - WHOLE)))

    def forget(self, pid: int) -> None:
        self._there.discard(pid)
        self._out.pop(pid, None)


class Spotted(NamedTuple):
    pid: int
    at: Point
    strength: float  # less, the longer ago it was


def spotted(snapshot: Mapping[str, Any], team: Optional[int], now_at: Mapping[int, Point], eye: Point, solid: Set[Tuple[int, int, int]], cube: float) -> List[Spotted]:
    """Return where to mark enemies: those whom the team sees or just did, but you do not see from ``eye``. ``now_at`` is where robots are on the screen."""
    if team is None or (snapshot.get("rounds") or {}).get("phase", "live") != "live":
        return []
    alive = {p["pid"] for p in snapshot.get("players", []) if p.get("alive") and p.get("team") != team}
    clouds = [((c["x"], c["y"], c["z"]), float(c.get("r", 4.5))) for c in snapshot.get("smoke") or []]
    found = []
    for (pid, x, y, age), z in zip(snapshot.get("seen") or [], snapshot.get("seen_z") or []):
        if pid not in alive or age >= FADES:
            continue
        at = now_at.get(pid, (x, y, z)) if age < FRESH else (x, y, z)
        far = math.dist(eye, at)
        if age < FRESH and far > 0.1:
            way = tuple((b - a) / far for a, b in zip(eye, at))
            if distance_to_wall(solid, cube, eye, way, far) is None and sum(smoke_between(eye, at, middle, r) for middle, r in clouds) < THICK:
                continue  # you can see for yourself
        found.append(Spotted(int(pid), at, max(FAINTEST, 1.0 - age / FADES)))
    return found


class SpottedView:
    """Draws the marks, which show through walls."""

    def __init__(self, app: Any, parent: NodePath, color_of: Callable[[int], Color]) -> None:
        self._app, self._color_of = app, color_of
        self.root = parent.attachNewNode("spotted")
        self._parts: Dict[int, Part] = {}
        self._seen: Dict[int, float] = {}  # how clear each is, which goes up and down rather than to and fro
        self._last: Dict[int, Point] = {}

    def update(self, marks: Sequence[Spotted], team: Optional[int], dt: float) -> None:
        app, wanted = self._app, {m.pid: m for m in marks}
        tan_half, aspect = math.tan(math.radians(app.camLens.getVfov()) / 2), app.getAspectRatio()
        for pid in {*wanted, *self._seen}:
            mark = wanted.get(pid)
            if mark is not None:
                self._last[pid] = mark.at
            spot = app.cam.getRelativePoint(app.render, Point3(*self._last[pid]))
            at = on_screen(spot.x, spot.y, spot.z, tan_half, aspect)
            # Faint around the crosshair, so that they never hide whom you aim at.
            free = 0.3 + 0.7 * max(0.0, min(1.0, (math.hypot(at.x, at.y) - 0.06) / 0.2))
            want = mark.strength * free if mark is not None and at.angle is None else 0.0
            seen = self._seen.get(pid, 0.0)
            seen = self._seen[pid] = seen + (want - seen) * (1.0 - math.exp(-12.0 * dt))
            part = self._parts.get(pid)
            if seen < 0.02 and mark is None:
                del self._seen[pid], self._last[pid]
            if seen < 0.02 or at.angle is not None:
                if part is not None:
                    part.at.hide()
                continue
            if part is None:
                part = self._parts[pid] = Part(self.root)
                part.at.setTransparency(TransparencyAttrib.MAlpha)
            part.show(team, lambda c: self._draw(c, self._color_of(1 - team)))
            part.at.show()
            part.at.setPos(at.x, 0, at.y)
            part.at.setScale(max(0.75, min(1.2, 18.0 / max(1.0, spot.y))))
            part.at.setAlphaScale(seen)

    @staticmethod
    def _draw(c: Canvas, color: Color) -> None:
        for size, paint in ((0.1, (0, 0, 0, 0.9)), (0.088, color), (0.064, (0.05, 0.05, 0.12, 1.0))):
            c.image(icons.rounded(0.2, 0.2, 0.03), 0, 0, size, size, paint).setR(45)
        c.icon("robot", 0, 0, 0.058, (1, 1, 1, 1))

    @property
    def shown(self) -> int:
        return sum(seen >= 0.1 for seen in self._seen.values())
