"""The way through an arena, from the red base to the blue one, so that a bent arena can be treated as a straight one.

A position becomes how far along the path it is and how far to its left. Turned
half way round, for blue, an arena's path is the same, so both teams can use it.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple


class ArenaPath:
    def __init__(self, points: Sequence[Sequence[float]], half_width: float) -> None:
        self.points = [(float(p[0]), float(p[1])) for p in points]
        self.half_width = max(1.0, float(half_width))
        self._starts: List[float] = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self._starts.append(self._starts[-1] + math.dist(a, b))
        self.length = max(1e-6, self._starts[-1])

    def locate(self, x: float, y: float) -> Tuple[float, float]:
        """Return how far along the path a position is, and how far to its left, in metres."""
        best: Optional[Tuple[float, float, float]] = None
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            leg = math.hypot(dx, dy)
            if leg < 1e-6:
                continue
            ux, uy = dx / leg, dy / leg
            t = (x - a[0]) * ux + (y - a[1]) * uy
            # The first and last legs go on beyond the bases.
            low = -math.inf if i == 0 else 0.0
            high = math.inf if i == len(self.points) - 2 else leg
            on = max(low, min(high, t))
            away = math.hypot(x - a[0] - ux * on, y - a[1] - uy * on)
            if best is None or away < best[0] - 1e-9:
                left = (y - a[1]) * ux - (x - a[0]) * uy
                best = (away, self._starts[i] + on, math.copysign(away, left))
        return (best[1], best[2]) if best is not None else (0.0, 0.0)

    def point(self, along: float, left: float = 0.0) -> Tuple[float, float]:
        """Return the position ``along`` metres down the path and ``left`` metres to its left."""
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            leg = math.dist(a, b)
            if leg < 1e-6:
                continue
            if along <= self._starts[i] + leg or i == len(self.points) - 2:
                ux, uy = (b[0] - a[0]) / leg, (b[1] - a[1]) / leg
                t = along - self._starts[i]
                return a[0] + ux * t - uy * left, a[1] + uy * t + ux * left
        return self.points[0]

    def share_across(self, x: float, y: float) -> float:
        """Return which side of the path a position is on: 1 at the far left, -1 at the far right."""
        return max(-1.0, min(1.0, self.locate(x, y)[1] / self.half_width))
