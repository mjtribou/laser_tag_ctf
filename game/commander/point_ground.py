"""Where bots can be sent in an arena with a capture point.

Both teams share the flag and the point, so the arena is a mirror image. Each
commander sees it as if its own base were on the left: x runs from our side to
theirs, and y from the point (low) to the flag (high).
"""
from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from game.bot_vision import open_between
from game.constants import CAPTURE_POINT_RADIUS, PLAYER_HEIGHT, TEAM_RED
from game.shooting import EYE_HEIGHT

from .orders import SPOTS, Job, Lane, Order, Stance

Point = Tuple[float, float, float]


class Place(IntEnum):
    OUR_BASE = 0
    OUR_STREET = 1  # half way to the crossing
    CROSSING = 2
    THEIR_STREET = 3
    THEIR_BASE = 4
    FLAG_FRONT = 5  # towards the crossing
    FLAG_OURS = 6
    FLAG_THEIRS = 7
    FLAG_BACK = 8
    POINT_FRONT = 9
    POINT_OURS = 10
    POINT_THEIRS = 11
    POINT_BACK = 12
    OUR_WAY_TO_POINT = 13  # half way there from our base, by our side
    THEIR_WAY_TO_POINT = 14
    OUR_WAY_TO_FLAG = 15
    THEIR_WAY_TO_FLAG = 16


class Route(IntEnum):
    """How to travel. The same numbers as Lane, which orders are given in."""

    OURS = int(Lane.LEFT)  # round our side
    MIDDLE = int(Lane.CENTRE)
    THEIRS = int(Lane.RIGHT)


FRONT, SIDE, BACK = 0.35, 11.0, 8.0  # share of the way to the crossing, metres to a side, metres behind
FAR = 16.0  # metres
STRETCH = 20  # steps of 2 m before the flag or the point to keep an eye on
NEAREST = 7.0  # metres; watching anything closer means looking away from where enemies come from


def go(place: Place, stance: Stance = Stance.STEADY, by: Route = Route.MIDDLE) -> Order:
    return Order(Job.GO, int(place), Lane(int(by)), stance)


class PointGround:
    def __init__(self, nav: Any, mapdata: Any, cover: Iterable[Sequence[float]]) -> None:
        self.nav, self.path = nav, nav.path
        self.base, self.flag, self.point = (tuple(float(v) for v in p) for p in (mapdata.red_base, mapdata.neutral_flag_stand, mapdata.capture_point))
        self.length = 2.0 * abs(self.base[0])  # from base to base
        self.half_width = 0.5 * abs(self.flag[1] - self.point[1])
        cover = [tuple(p) for p in cover]
        self._all, self._seen = cover, {}
        self._spots: List[List[Point]] = []
        self._centres: List[Point] = []
        self._watch: List[List[List[Tuple[Point, Sequence[Point]]]]] = []  # what to keep an eye on from each spot
        theirs = (-self.base[0], *self.base[1:])
        ways = {"FLAG": self._ways(theirs, self.flag), "POINT": self._ways(self.flag, self.point)}
        self._ways_in = [p for p, _ in self._outlooks(self.point, ways["POINT"])]
        self._holding = self._sheltered()
        for place, (x, y) in self._targets().items():
            worth = ways.get(place.name.split("_")[0], [])
            near = sorted((p for p in cover if math.dist(p[:2], (x, y)) <= 9.0),
                          key=lambda p: (-len(self._outlooks(p, worth)), self._in_view(p)))
            spots: List[Point] = []
            for p in near:
                if len(spots) < SPOTS and all(math.dist(p, q) >= 3.0 for q in spots):
                    spots.append(p)
            if not spots:
                cell = nav.nearest((x, y, 0.0), reach=20)
                spots = [nav.point(cell) if cell is not None else self.base]
            self._spots.append(spots)
            self._watch.append([self._outlooks(p, worth) for p in spots])
            self._centres.append((x, y, spots[0][2]))

    def _ways(self, start: Point, goal: Point) -> List[List[Point]]:
        """Return the last stretch of each way to somewhere, in steps, from the goal back."""
        ways = []
        for lane in (-1, 0, 1):
            here, way = goal, []
            for pos in [*(s.pos for s in reversed(self.nav.route(start, goal, lane))), start]:
                steps = max(1, round(math.dist(here, pos) / 2.0))
                way.extend(tuple(a + (b - a) * i / steps for a, b in zip(here, pos)) for i in range(1, steps + 1))
                here = pos
            ways.append([(x, y, z + 1.2) for x, y, z in way[:STRETCH]])
        return ways

    def _outlooks(self, spot: Point, ways: Sequence[Sequence[Point]]) -> List[Tuple[Point, Sequence[Point]]]:
        """Return where someone would first come into sight from a spot, and on which way. Ways out of sight are left out."""
        eye = (spot[0], spot[1], spot[2] + (0.5 + EYE_HEIGHT) * PLAYER_HEIGHT)
        found: List[Tuple[Point, Sequence[Point]]] = []
        for way in ways:
            first = next((p for p in reversed(way) if math.dist(p, eye) >= NEAREST and open_between(self.nav.solid, self.nav.cube, eye, p)), None)
            if first is not None and all(math.dist(first, p) > 3.0 for p, _ in found):
                found.append((first, way))
        return found

    def watch(self, team: int, number: int, turn: int = 0, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        """Return what to look at from a spot. There is nothing special to see from some.

        ``coming`` is where the enemy with the flag is thought to be. Every other bot looks that way.
        """
        options = self._watch[number][turn % len(self._watch[number])]
        if not options:
            return None
        if coming is not None and (number + turn) % 2 == 0:
            seen = self.seen_by(team, *coming)
            x, y, z = min(options, key=lambda o: min(math.dist(p[:2], seen[:2]) for p in o[1]))[0]
        else:
            x, y, z = options[(number + turn) % len(options)][0]
        return (x if team == TEAM_RED else -x), y, z

    def _sheltered(self) -> Point:
        """Return where on the point someone who keeps low is seen from the fewest places around."""
        near = [(p[0], p[1], p[2] + 1.5) for p in self._all if math.dist(p[:2], self.point[:2]) < 25.0]
        on = [p for p in map(self.nav.point, self.nav.reachable)
              if math.dist(p[:2], self.point[:2]) <= CAPTURE_POINT_RADIUS - 0.5 and abs(p[2] - self.point[2]) < 1.0]

        def seen(p: Point) -> Tuple[int, float]:
            low = (p[0], p[1], p[2] + 0.9)
            return sum(open_between(self.nav.solid, self.nav.cube, q, low) for q in near), math.dist(p[:2], self.point[:2])

        return min(on, key=lambda p: (*seen(p), p)) if on else self.point

    def holding(self, team: int) -> Point:
        """Return where to stand with the flag to capture it."""
        x, y, z = self._holding
        return (x if team == TEAM_RED else -x), y, z

    def ways_in(self, team: int) -> List[Point]:
        """Return where enemies come from when they want the point."""
        return [((x if team == TEAM_RED else -x), y, z) for x, y, z in self._ways_in]

    def _in_view(self, spot: Point) -> int:
        """Return from how many places far away someone in this spot can be seen. Lying in wait takes few."""
        if spot not in self._seen:
            solid, cube, eye = self.nav.solid, self.nav.cube, (spot[0], spot[1], spot[2] + 1.2)
            far = (p for p in self._all if math.dist(p, spot) > FAR)
            self._seen[spot] = sum(open_between(solid, cube, eye, (p[0], p[1], p[2] + 1.5)) for p in far)
        return self._seen[spot]

    def _targets(self) -> Dict[Place, Tuple[float, float]]:
        """Return the middle of every place, as red sees it."""
        (bx, by, _), (fx, fy, _), (px, py, _) = self.base, self.flag, self.point
        up = 1.0 if fy >= py else -1.0

        def half_way(goal: Point, side: int) -> Tuple[float, float]:
            left, here = 0.5 * self.nav.route_length(self.base, self.nav.route(self.base, goal, side)), self.base
            for step in self.nav.route(self.base, goal, side):
                leg = math.dist(here, step.pos)
                if leg >= left > 0.0:
                    t = left / leg
                    return here[0] + (step.pos[0] - here[0]) * t, here[1] + (step.pos[1] - here[1]) * t
                left, here = left - leg, step.pos
            return here[0], here[1]

        ours = self.side(TEAM_RED)
        to_point, to_flag = half_way(self.point, ours), half_way(self.flag, ours)
        return {
            Place.OUR_BASE: (bx, by), Place.OUR_STREET: (0.5 * bx, by), Place.CROSSING: (0.0, by),
            Place.THEIR_STREET: (-0.5 * bx, by), Place.THEIR_BASE: (-bx, by),
            Place.FLAG_FRONT: (fx, fy + (by - fy) * FRONT), Place.FLAG_OURS: (fx - SIDE, fy), Place.FLAG_THEIRS: (fx + SIDE, fy),
            Place.FLAG_BACK: (fx, fy + up * BACK),
            Place.POINT_FRONT: (px, py + (by - py) * FRONT), Place.POINT_OURS: (px - SIDE, py), Place.POINT_THEIRS: (px + SIDE, py),
            Place.POINT_BACK: (px, py - up * BACK),
            Place.OUR_WAY_TO_POINT: to_point, Place.THEIR_WAY_TO_POINT: (-to_point[0], to_point[1]),
            Place.OUR_WAY_TO_FLAG: to_flag, Place.THEIR_WAY_TO_FLAG: (-to_flag[0], to_flag[1]),
        }

    # ---------- The same as Ground has ----------
    @staticmethod
    def side(team: int) -> int:
        """Return what to multiply (1 - lane) by to get the lane for finding a route."""
        return -1 if team == TEAM_RED else 1  # going from the flag to the point, red's side is on the right

    def spot(self, team: int, number: int, turn: int = 0) -> Point:
        """Return where to stand in a place. ``turn`` tells bots sent to the same one apart."""
        x, y, z = self._spots[number][turn % len(self._spots[number])]
        return (x if team == TEAM_RED else -x), y, z

    def centre(self, number: int) -> Point:
        return self._centres[number]

    def seen_by(self, team: int, x: float, y: float, z: float) -> Point:
        return (x if team == TEAM_RED else -x), y, z

    def nearest_place(self, x: float, y: float) -> int:
        return min(Place, key=lambda n: math.dist((x, y), self._centres[n][:2]))

    @staticmethod
    def tell(order: Order) -> str:
        what = f"go to {Place(order.place).name.lower().replace('_', ' ')}" if order.job is Job.GO else order.job.name.lower()
        way = {Route.OURS: "our side", Route.MIDDLE: "the middle", Route.THEIRS: "their side"}[Route(int(order.lane))]
        return f"{what} (by {way}, {order.stance.name.lower()})"
