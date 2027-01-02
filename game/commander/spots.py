"""An arena as a commander knows it: a couple of hundred spots, how far apart they are to walk, and which see which.

Everything is as red sees it. The arena is the same for blue with x the other
way round, so the numbers of the spots mean the same to both teams. Where the
halves are not alike, nothing is turned round for blue.
"""
from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np

from game.bot_vision import open_between
from game.constants import CAPTURE_POINT_RADIUS, PLAYER_HEIGHT, TEAM_RED
from game.gadgets import GADGETS
from game.shooting import EYE_HEIGHT
from game.throw_book import book_for

Point = Tuple[float, float, float]

SPOTS = 160
APART = 1.2  # metres, at least
EYE = (0.5 + EYE_HEIGHT) * PLAYER_HEIGHT  # above the floor
STANDING, CROUCHING = (1.0, 1.6), (0.5, 0.9)  # what to look for of a robot, above the floor
SPOT = 16  # numbers for each spot that stay the same
FAR = 3.0  # as many lengths of the arena, for places that cannot be reached
NEAR = 8.0  # metres; neighbours are about this close
OUTLOOK = 4.0  # metres; watching anything closer makes no sense
STEPS_ASIDE = 10.0  # metres that a robot may walk to where it can throw something from
_ENDS = [(6, 7), (8, 9), (10, 11)]  # numbers that are about one end and then the other: flags first


class SpotMap:
    def __init__(self, nav: Any, ground: Any) -> None:
        self.nav, self.length, self.alike = nav, ground.length, ground.alike
        self.half, self.wide = 0.5 * ground.length, ground.half_width
        self.swaps = _ENDS[1:] if ground.flags_at_home else _ENDS
        ends = range(len(ground.points))
        chosen = self._choose(ground)
        self.places = np.array(chosen, np.float32)  # on the floor
        n = len(chosen)
        self.walk = np.array(nav.distances(chosen), np.float32)  # metres, from each to each
        self.walk = np.minimum(self.walk, FAR * self.length)
        self.see, self.see_low = self._sight(STANDING), self._sight(CROUCHING)  # how much of a robot shows, from each to each
        self.own = np.zeros((len(ground._spots), n), bool)  # which belong to each named place
        self.pull = np.zeros((len(ground._spots), n), np.float32)  # how well each suits it: 0 at best
        for number, spots in enumerate(ground._spots):
            mine = sorted({self.nearest(p) for p in spots})
            self.own[number, mine] = True
            self.pull[number] = np.where(self.own[number], 0.0, -2.0 - np.maximum(0.0, self.walk[mine].min(axis=0) - 2.0) / 2.0)
        self.near = self._shares(np.exp(-self.walk / NEAR) * (1 - np.eye(n, dtype=np.float32)))
        self.sight = self._shares(self.see * (1 - np.eye(n, dtype=np.float32)))
        apart = np.linalg.norm(self.places[:, None] - self.places[None], axis=2)
        self.outlook = (self.see > 0) & (apart >= OUTLOOK)  # what can be watched from each
        flags = [ground.flags[min(e, len(ground.flags) - 1)] for e in ends]
        base, theirs = self.nearest(ground.base), self.nearest((-ground.base[0], *ground.base[1:]) if self.alike else ground.bases[1])
        portals = [self.nearest(nav.point(c)) for c in nav.portal_cells]
        by_portal = self.walk[:, portals].min(axis=1) if portals else np.full(n, 99.0, np.float32)
        x, y, z = self.places.T
        self.throws = None if ground.alike else book_for(ground.name, nav.solid, nav.cube, self.places)
        # Where each gadget can be thrown to, from somewhere a few steps from each spot: gadgets x spots x spots.
        close = (self.walk <= STEPS_ASIDE).astype(np.float32)
        self.lands = np.stack([close @ self.throws.can[g] > 0 if self.throws is not None else np.zeros((n, n), bool) for g in GADGETS])
        self.facts = np.stack([
            x / self.half, y / self.wide, z / 5.0, self.see.mean(axis=0) * 8.0, self.see_low.mean(axis=0) * 8.0, np.exp(-by_portal / 4.0),
            *(self.walk[self.nearest(flag)] / self.length for flag in flags), *(self.walk[self.nearest(ground.points[e])] / self.length for e in ends),
            *((np.hypot(x - ground.points[e][0], y - ground.points[e][1]) < CAPTURE_POINT_RADIUS).astype(np.float32) for e in ends),
            self.walk[base] / self.length, self.walk[theirs] / self.length, self.outlook.sum(axis=1) / 20.0, np.ones(n),
        ], axis=1).astype(np.float32)

    # ---------- Looking things up ----------
    def nearest(self, p: Sequence[float]) -> int:
        """Return the spot closest to a place, as red sees it, counting height double."""
        return int(np.argmin(np.hypot(self.places[:, 0] - p[0], self.places[:, 1] - p[1]) + 2.0 * np.abs(self.places[:, 2] - p[2])))

    def stand(self, team: int, spot: int, turn: int = 0) -> Point:
        """Return where a spot is, for a team. ``turn`` gives those sent to the same one neighbouring places."""
        if turn:
            spot = int(np.argsort(self.walk[spot], kind="stable")[min(turn, len(self.places) - 1)])
        x, y, z = (float(v) for v in self.places[spot])
        return (x if team == TEAM_RED or not self.alike else -x), y, z

    def told(self, mirror: bool) -> np.ndarray:
        """Return the numbers for every spot, with the two ends swapped if mirrored."""
        if not mirror:
            return self.facts
        out = self.facts.copy()
        out[:, 1] *= -1.0
        for a, b in self.swaps:
            out[:, [a, b]] = out[:, [b, a]]
        return out

    # ---------- Making it ----------
    def _choose(self, ground: Any) -> List[Point]:
        """Pick the flags, the points and the named places first, and then whatever is furthest from any of those."""
        chosen: List[Point] = []

        def take(p: Sequence[float]) -> None:
            cell = self.nav.nearest(p)
            p = self.nav.point(cell) if cell is not None else p
            if len(chosen) < SPOTS and all(math.dist(p, q) >= APART for q in chosen):
                chosen.append(tuple(float(v) for v in p))

        sides = [lambda p: p, lambda p: (-p[0], p[1], p[2])][:2 if self.alike else 1]  # so that both teams have the same
        for p in [*ground.flags, *ground._holding, *ground.points, ground.base, *(() if self.alike else ground.bases[1:]), *(s for rank in range(3) for spots in ground._spots for s in spots[rank:rank + 1])]:
            for side in sides:
                take(side(p))
        cells = np.array([self.nav.point(c) for c in sorted(self.nav.reachable)], np.float64)
        gap = np.min([np.linalg.norm(cells - p, axis=1) for p in np.array(chosen)], axis=0)
        while len(chosen) < SPOTS:
            i = int(np.argmax(gap))
            for side in sides:
                p = side(cells[i])
                if len(chosen) < SPOTS:
                    chosen.append(tuple(float(v) for v in p))
                    gap = np.minimum(gap, np.linalg.norm(cells - np.array(p), axis=1))
        return chosen

    def _sight(self, heights: Sequence[float]) -> np.ndarray:
        solid, cube, n = self.nav.solid, self.nav.cube, len(self.places)
        places = [tuple(float(v) for v in p) for p in self.places]
        out = np.zeros((n, n), np.float32)
        for i, (x, y, z) in enumerate(places):
            eye = (x, y, z + EYE)
            for j, (a, b, c) in enumerate(places):
                out[i, j] = 1.0 if i == j else sum(open_between(solid, cube, eye, (a, b, c + h)) for h in heights) / len(heights)
        return out

    @staticmethod
    def _shares(weights: np.ndarray) -> np.ndarray:
        return (weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)
