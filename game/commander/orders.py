"""What a commander can ask of a bot.

Everything is seen from the team's own side: its base is at the back, the enemy
ahead, and left is left when facing them. So a commander plays red and blue alike.
Where the way from base to base bends, so do lanes and depths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from game.arena_path import ArenaPath
from game.constants import TEAM_RED

Point = Tuple[float, float, float]


class Job(IntEnum):
    TAKE = 0  # get the flag, or bring it home
    ESCORT = 1  # stay with whoever has it, or is closest to it
    HUNT = 2  # stop whoever took it, or go after enemies seen lately
    GO = 3  # to a place, and keep watch there


class Lane(IntEnum):
    LEFT = 0
    CENTRE = 1
    RIGHT = 2


class Stance(IntEnum):
    RUSH = 0  # keep moving, and shoot on the way
    STEADY = 1  # stop to shoot, which is more accurate
    AMBUSH = 2  # stay low, and hold fire until they are close


class Fire(IntEnum):
    FREE = 0  # as the stance says
    CLOSE = 1  # hold it until they are close, on the way as well
    HOLD = 2  # hold it until the time to arrive, or until found out
    COVER = 3  # keep shooting at what it was told to watch


DEPTHS = ("our base", "our side", "middle", "their side", "their base")
DEPTH_SHARES = (0.06, 0.28, 0.5, 0.72, 0.94)  # of the way from our base to theirs
PLACES = len(DEPTHS) * len(Lane)
LANE_REACH = 0.62  # of half the arena's width, from the middle to a side lane
SPOTS = 5  # different spots in one place, so that bots sent there spread out


def place(depth: int, lane: int) -> int:
    """Return the number of a place: 0-4 from our base to theirs, and a lane."""
    return depth * len(Lane) + int(lane)


def depth_of(number: int) -> int:
    return number // len(Lane)


def lane_of(number: int) -> Lane:
    return Lane(number % len(Lane))


def place_name(number: int) -> str:
    return f"{DEPTHS[depth_of(number)]}, {lane_of(number).name.lower()}"


@dataclass(frozen=True)
class Order:
    job: Job = Job.TAKE
    place: int = 7  # only matters for GO
    lane: Lane = Lane.CENTRE  # which way round to travel
    stance: Stance = Stance.RUSH
    grenade: bool = False  # send one ahead, to where it is going
    together: bool = False  # wait for the others who are going there, too
    # Finer orders, for commanders that know the arena spot by spot; see spots.py
    spot: int = -1  # exactly where to stand in or around the place
    watch: int = -1  # which spot to keep an eye on from there
    at: float = 0.0  # when to arrive, by the game's clock; 0 for as soon as possible
    fire: Fire = Fire.FREE
    land: int = -1  # the spot where its gadget should go off; -1 for wherever suits it

    def __str__(self) -> str:
        what = f"go to {place_name(self.place)}" if self.job is Job.GO else self.job.name.lower()
        return f"{what} ({self.lane.name.lower()} lane, {self.stance.name.lower()}{self.extras})"

    @property
    def extras(self) -> str:
        fire = {Fire.CLOSE: ", fire when close", Fire.HOLD: ", hold fire", Fire.COVER: ", covering fire"}.get(self.fire, "")
        return (((f", gadget to {self.land}" if self.land >= 0 else ", grenade first") if self.grenade else "") + (", together" if self.together else "")
                + (f", watching {self.watch}" if self.watch >= 0 else "") + (", on time" if self.at else "") + fire)


def go(depth: int, lane: int, stance: Stance = Stance.STEADY, by: Optional[int] = None) -> Order:
    """Send a bot to a place, travelling by the same lane unless told otherwise."""
    return Order(Job.GO, place(depth, lane), Lane(lane if by is None else by), stance)


class Ground:
    """Turns places into real spots on an arena, the same ones for both teams but half way round."""

    flags_at_home = False

    def __init__(self, nav, red_base: Sequence[float], blue_base: Sequence[float], flag: Sequence[float], cover: Iterable[Sequence[float]]) -> None:
        self.nav = nav
        width = max((abs(y + 0.5) for _, y, _ in nav.reachable), default=10.0) * nav.cube
        self.path = nav.path or ArenaPath((red_base, blue_base), width)
        self.length, self.half_width = self.path.length, self.path.half_width
        self.flag = tuple(flag)
        self._travel: Optional[List[float]] = None
        self._centres: List[Point] = []
        self._spots: List[List[Point]] = []
        cover = [tuple(p) for p in cover]
        for number in range(PLACES):
            along = DEPTH_SHARES[depth_of(number)] * self.length
            left = (1 - lane_of(number)) * LANE_REACH * self.half_width
            x, y = self.path.point(along, left)
            near = sorted(cover, key=lambda p: math.dist(p[:2], (x, y)))
            reach = max(8.0, 0.11 * self.length)
            spots: List[Point] = []
            for p in near:
                if math.dist(p[:2], (x, y)) > reach or len(spots) == SPOTS:
                    break
                if all(math.dist(p, q) >= 3.0 for q in spots):
                    spots.append(p)
            if not spots:
                cell = nav.nearest((x, y, 0.0), reach=20)
                spots = [nav.point(cell) if cell is not None else tuple(red_base)]
            self._spots.append(spots)
            self._centres.append((along - 0.5 * self.length, left, spots[0][2]))

    def travel_share(self, lane: int) -> float:
        """Return how long the way to the flag is by a lane, compared with the most direct one."""
        if self._travel is None:
            home = self.path.points[0]
            floor = self.nav.nearest((*home, 0.0), reach=20)
            start = self.nav.point(floor) if floor is not None else (*home, 0.0)
            lengths = [self.nav.route_length(start, self.nav.route(start, self.flag, 1 - each)) for each in Lane]
            shortest = min([n for n in lengths if n > 0.0], default=1.0)
            self._travel = [n / shortest if n > 0.0 else 2.0 for n in lengths]
        return self._travel[lane]

    @staticmethod
    def side(team: int) -> int:
        """1 for red and -1 for blue: multiply x and y by it to change between the arena's view and the team's."""
        return 1 if team == TEAM_RED else -1

    def spot(self, team: int, number: int, turn: int = 0) -> Point:
        """Return where to stand in a place. ``turn`` tells bots sent to the same one apart."""
        x, y, z = self._spots[number][turn % len(self._spots[number])]
        s = self.side(team)
        return s * x, s * y, z

    def centre(self, number: int) -> Point:
        """Return the middle of a place, as commanders see it."""
        return self._centres[number]

    def seen_by(self, team: int, x: float, y: float, z: float) -> Point:
        """Return a position as the team's commander sees it: metres past the middle of the way, metres to the left, and height.

        However the arena bends, a commander sees a straight one.
        """
        s = self.side(team)
        along, left = self.path.locate(s * x, s * y)
        return along - 0.5 * self.length, left, z

    def watch(self, team: int, number: int, turn: int = 0, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        """Return what to look at from a spot, if it is not simply the flag."""
        return None

    def stand(self, team: int, order: Order, turn: int) -> Point:
        """Return where an order sends a bot. Only arenas for rounds are known spot by spot."""
        return self.spot(team, order.place, turn)

    def look_out(self, team: int, order: Order, turn: int, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        return self.watch(team, order.place, turn, coming)

    @staticmethod
    def at_point(place: int) -> bool:
        """Return whether this is around a capture point."""
        return False

    @staticmethod
    def end_of(place: int) -> Optional[int]:
        """Return which of two flags and capture points a place belongs to. There is only one flag here."""
        return None

    @staticmethod
    def tell(order: Order) -> str:
        """Put an order in words."""
        return str(order)

    def nearest_place(self, x: float, y: float) -> int:
        """Return the place around a position, as commanders see it."""
        return min(range(PLACES), key=lambda n: math.dist((x, y), self._centres[n][:2]))


def turns(orders: Dict[int, Order]) -> Dict[int, int]:
    """Number the bots that have the same job, or the same place to go to: 0, 1, 2..."""
    counts: Dict[Tuple[int, int, int], int] = {}
    out = {}
    for pid in sorted(orders):
        order = orders[pid]
        key = (order.job, order.place if order.job is Job.GO and order.spot < 0 else -1, order.spot if order.job is Job.GO else -1)
        out[pid] = counts.get(key, 0)
        counts[key] = out[pid] + 1
    return out
