"""Where bots can be sent in an arena with two flags and two capture points.

Both teams share them, so the arena is a mirror image. Each commander sees it as
if its own base were on the left: x runs from our side to theirs, and y from
point B in the south (low) to point A in the north (high).

In most, there is a flag at each end. In some there is one beside each base
instead. Then a robot told to get a flag gets the nearest, the end in its order
is only where to bring it, and the places named after flags are where those
would be otherwise.
"""
from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from game.bot_vision import open_between
from game.constants import CAPTURE_POINT_RADIUS, PLAYER_HEIGHT, TEAM_RED
from game.shooting import EYE_HEIGHT

from .orders import SPOTS, Job, Lane, Order, Stance
from .spots import SpotMap

Point = Tuple[float, float, float]


class End(IntEnum):
    """An end of the arena, with a flag and a capture point. Their place in the map's lists."""

    A = 0
    B = 1

    @property
    def other(self) -> "End":
        return End(1 - self)


# The same at both ends
_AT_AN_END = (
    "FLAG_OURS", "FLAG_THEIRS",  # beside the flag, towards our side and towards theirs
    "POINT_FRONT",  # between the flag and the point
    "POINT_OURS", "POINT_THEIRS", "POINT_BACK",
    "OUR_WAY", "THEIR_WAY",  # half way from a base to the point, round the side
)
_MIDDLE = ("OUR_BASE", "OUR_STREET", "CENTRE", "THEIR_STREET", "THEIR_BASE")
Place = IntEnum("Place", [*_MIDDLE, *(f"{name}_{end.name}" for end in End for name in _AT_AN_END)], start=0)  # type: ignore[misc]


def at(end: End, name: str) -> Place:
    """Return one of the places at an end: at(End.A, "POINT_BACK")."""
    return Place[f"{name}_{End(end).name}"]


def end_of(place: int) -> Optional[End]:
    """Return which end a place is at, if it is not in the middle."""
    return End((place - len(_MIDDLE)) // len(_AT_AN_END)) if place >= len(_MIDDLE) else None


def other_end(place: int) -> int:
    """Return the matching place with the two ends swapped."""
    end = end_of(place)
    return place if end is None else place + len(_AT_AN_END) * (end.other - end)


class Route(IntEnum):
    """How to travel. The same numbers as Lane, which orders are given in."""

    OURS = int(Lane.LEFT)  # round our side
    MIDDLE = int(Lane.CENTRE)
    THEIRS = int(Lane.RIGHT)


FRONT, SIDE, BACK = 0.35, 11.0, 8.0  # share of the way to the middle, metres to a side, metres behind
WAY_OUT = 0.35  # share of the way from the middle to a point, where flags usually are
FAR = 16.0  # metres
STRETCH = 20  # steps of 2 m before a flag or a point to keep an eye on
LOOK_AT = 1.2  # metres above the floor, where most of a robot is
NEAREST = 7.0  # metres; watching anything closer means looking away from where enemies come from


def go(place: int, stance: Stance = Stance.STEADY, by: Route = Route.MIDDLE) -> Order:
    return Order(Job.GO, int(place), Lane(int(by)), stance)


def flag_job(job: Job, end: End, stance: Stance = Stance.RUSH, by: Route = Route.MIDDLE) -> Order:
    """Order a bot to do something about a flag.

    TAKE and ESCORT: get the flag at this end, and once someone has one, bring it to the point at this end.
    HUNT: stop an enemy with a flag on the way to the point at this end.
    """
    return Order(job, int(at(end, "FLAG_OURS")), Lane(int(by)), stance)


class PointGround:
    WORDS: Mapping[str, str] = {}  # what to call places here, where that is different
    alike = True  # whether the halves are mirror images, and seen from the left by both teams

    def __init__(self, nav: Any, mapdata: Any, cover: Iterable[Sequence[float]], name: str = "") -> None:
        self.nav, self.path, self.name = nav, nav.path, name
        self.base = tuple(float(v) for v in mapdata.red_base)
        self.flags, self.points = ([tuple(float(v) for v in p) for p in places] for places in (mapdata.flag_stands, mapdata.capture_points))
        self.flags_at_home = mapdata.flags_at_home
        self._posts = [(0.0, p[1] * WAY_OUT, p[2]) for p in self.points] if self.flags_at_home else self.flags
        self.length = 2.0 * abs(self.base[0])  # from base to base
        self.half_width = 0.5 * abs(self.points[End.A][1] - self.points[End.B][1])
        cover = [tuple(p) for p in cover]
        self._all, self._seen = cover, {}
        self._traits: Dict[int, Tuple[float, float, float, float]] = {}
        self._kept: Dict[Any, Any] = {}  # worked out when first needed, and shared by all copies
        self._worth: List[Sequence[Sequence[Point]]] = []  # for every place, the ways to keep an eye on
        self._spots: List[List[Point]] = []
        self._centres: List[Point] = []
        self._watch: List[List[List[Tuple[Point, Sequence[Point]]]]] = []  # what to keep an eye on from each spot
        theirs = (-self.base[0], *self.base[1:])
        ways = {}
        for end in End:
            ways["FLAG", end] = self._ways(theirs, self._on_floor(self._posts[end]))
            # The direct one is past the flag at this end.
            ways["POINT", end] = self._ways(self.flags[1] if self.flags_at_home else self.flags[end.other], self.points[end])
        self._ways_in = [[p for p, _ in self._outlooks(self.points[end], ways["POINT", end])] for end in End]
        self._holding = [self._sheltered(self.points[end]) for end in End]
        for place, (x, y) in self._targets().items():
            worth = ways.get((place.name.split("_")[0], end_of(place)), [])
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
            self._worth.append(worth)
            self._watch.append([self._outlooks(p, worth) for p in spots])
            self._centres.append((x, y, spots[0][2]))

    def _on_floor(self, p: Point) -> Point:
        cell = self.nav.nearest(p, reach=20) if self.flags_at_home else None
        return self.nav.point(cell) if cell is not None else p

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
        return self._pick(team, self._watch[number][turn % len(self._watch[number])], number + turn, coming)

    def _pick(self, team: int, options: Sequence[Tuple[Point, Sequence[Point]]], turn: int, coming: Optional[Sequence[float]]) -> Optional[Point]:
        if not options:
            return None
        if coming is not None and turn % 2 == 0:
            seen = self.seen_by(team, *coming)
            x, y, z = min(options, key=lambda o: min(math.dist(p[:2], seen[:2]) for p in o[1]))[0]
        else:
            x, y, z = options[turn % len(options)][0]
        return (x if team == TEAM_RED else -x), y, z

    # ---------- Spot by spot ----------
    @property
    def spots(self) -> SpotMap:
        if "spots" not in self._kept:
            self._kept["spots"] = SpotMap(self.nav, self)
        return self._kept["spots"]

    def stand(self, team: int, order: Order, turn: int) -> Point:
        """Return where an order sends a bot, to the metre if it says so."""
        return self.spots.stand(team, order.spot, turn) if order.spot >= 0 else self.spot(team, order.place, turn)

    def look_out(self, team: int, order: Order, turn: int, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        """Return what to keep an eye on from there: what the order says, or else where enemies would come into sight."""
        if order.watch >= 0:
            x, y, z = self.spots.stand(team, order.watch)
            return x, y, z + LOOK_AT
        if order.spot < 0:
            return self.watch(team, order.place, turn, coming)
        key = order.spot, order.place
        if key not in self._kept:
            self._kept[key] = self._outlooks(self.spots.stand(TEAM_RED, order.spot), self._worth[order.place])
        return self._pick(team, self._kept[key], order.place + turn, coming)

    def _sheltered(self, point: Point) -> Point:
        """Return where on a capture point someone who keeps low is seen from the fewest places around."""
        near = [(p[0], p[1], p[2] + 1.5) for p in self._all if math.dist(p[:2], point[:2]) < 25.0]
        on = [p for p in map(self.nav.point, self.nav.reachable)
              if math.dist(p[:2], point[:2]) <= CAPTURE_POINT_RADIUS - 0.5 and abs(p[2] - point[2]) < 1.0]

        def seen(p: Point) -> Tuple[int, float]:
            low = (p[0], p[1], p[2] + 0.9)
            return sum(open_between(self.nav.solid, self.nav.cube, q, low) for q in near), math.dist(p[:2], point[:2])

        return min(on, key=lambda p: (*seen(p), p)) if on else point

    def traits(self, end: End) -> Tuple[float, float, float, float]:
        """Return what sets a capture point apart: how far it is from a base, its flag and the other flag, and how open it is.

        Where the flags belong to the bases, that is our flag and theirs.
        """
        if end not in self._traits:
            def way(a: Point, b: Point) -> float:
                return self.nav.route_length(a, self.nav.route(a, b)) / self.length

            x, y, z = self._holding[end]
            near = [p for p in self._all if math.dist(p[:2], (x, y)) < 25.0]
            seen = sum(open_between(self.nav.solid, self.nav.cube, (p[0], p[1], p[2] + 1.5), (x, y, z + 0.9)) for p in near)
            one, other = self.flags if self.flags_at_home else (self.flags[end], self.flags[end.other])
            traits = (way(self.base, self.points[end]), way(one, self.points[end]), way(other, self.points[end]), seen / max(1, len(near)))
            self._traits = {**self._traits, end: traits}  # a new one, as copies share the old
        return self._traits[end]

    def holding(self, team: int, end: int) -> Point:
        """Return where to stand with a flag to capture it at an end."""
        x, y, z = self._holding[end]
        return (x if team == TEAM_RED else -x), y, z

    def ways_in(self, team: int, end: int) -> List[Point]:
        """Return where enemies come from when they want the point at an end."""
        return [((x if team == TEAM_RED else -x), y, z) for x, y, z in self._ways_in[end]]

    def _in_view(self, spot: Point) -> int:
        """Return from how many places far away someone in this spot can be seen. Lying in wait takes few."""
        if spot not in self._seen:
            solid, cube, eye = self.nav.solid, self.nav.cube, (spot[0], spot[1], spot[2] + 1.2)
            far = (p for p in self._all if math.dist(p, spot) > FAR)
            self._seen[spot] = sum(open_between(solid, cube, eye, (p[0], p[1], p[2] + 1.5)) for p in far)
        return self._seen[spot]

    def _targets(self) -> Dict[int, Tuple[float, float]]:
        """Return the middle of every place, as red sees it."""
        bx, by, _ = self.base

        def half_way(goal: Point, side: int) -> Tuple[float, float]:
            left, here = 0.5 * self.nav.route_length(self.base, self.nav.route(self.base, goal, side)), self.base
            for step in self.nav.route(self.base, goal, side):
                leg = math.dist(here, step.pos)
                if leg >= left > 0.0:
                    t = left / leg
                    return here[0] + (step.pos[0] - here[0]) * t, here[1] + (step.pos[1] - here[1]) * t
                left, here = left - leg, step.pos
            return here[0], here[1]

        out = {Place["OUR_BASE"]: (bx, by), Place["OUR_STREET"]: (0.5 * bx, by), Place["CENTRE"]: (0.0, by),
               Place["THEIR_STREET"]: (-0.5 * bx, by), Place["THEIR_BASE"]: (-bx, by)}
        for end in End:
            (fx, fy, _), (px, py, _) = self._posts[end], self.points[end]
            up = 1.0 if py >= by else -1.0
            wx, wy = half_way(self.points[end], self.side(TEAM_RED))
            for name, spot in (
                ("FLAG_OURS", (fx - 0.7 * SIDE, fy)), ("FLAG_THEIRS", (fx + 0.7 * SIDE, fy)), ("POINT_FRONT", (px, py + (by - py) * FRONT)),
                ("POINT_OURS", (px - SIDE, py)), ("POINT_THEIRS", (px + SIDE, py)), ("POINT_BACK", (px, py + up * BACK)),
                ("OUR_WAY", (wx, wy)), ("THEIR_WAY", (-wx, wy)),
            ):
                out[at(end, name)] = spot
        return dict(sorted(out.items()))

    # ---------- The same as Ground has ----------
    @staticmethod
    def side(team: int) -> int:
        """Return what to multiply (1 - lane) by to get the lane for finding a route."""
        return -1 if team == TEAM_RED else 1  # going from point A to point B, red's side is on the right

    def nearest_end(self, x: float, y: float) -> End:
        """Return which capture point a position is nearest to."""
        return min(End, key=lambda end: math.dist((x, y), self.points[end][:2]))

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
    def at_point(place: int) -> bool:
        return Place(place).name.startswith("POINT")

    @staticmethod
    def end_of(place: int) -> Optional[int]:
        return end_of(place)

    @staticmethod
    def tell(order: Order) -> str:
        """Put an order in words."""
        end = end_of(order.place)
        letter = end.name if end is not None else "?"
        if order.job is Job.GO:
            name = Place(order.place).name.lower().replace("_", " ")
            what = f"go to {name[:-1] + letter if end is not None else name}" + (f", spot {order.spot}" if order.spot >= 0 else "")
        else:
            what = {Job.TAKE: f"flag {letter}, or bring it to {letter}", Job.ESCORT: f"escort towards {letter}", Job.HUNT: f"stop them on the way to {letter}"}[order.job]
        way = {Route.OURS: "our side", Route.MIDDLE: "the middle", Route.THEIRS: "their side"}[Route(int(order.lane))]
        return f"{what} (by {way}, {order.stance.name.lower()}{order.extras})"
