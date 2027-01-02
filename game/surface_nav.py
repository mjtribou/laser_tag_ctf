"""Finding a way around an arena, including up, down, across gaps and through portals.

Every block top with headroom is a place to stand. Moves between them are
worked out from what a player can really do: walk, hop up one block, drop,
jump a gap, ride a launch pad or step through a portal.
"""
from __future__ import annotations

import copy
import heapq
import math
from collections import OrderedDict
from typing import Any, Callable, Dict, Generator, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from game import route_book
from game.arena_path import ArenaPath

Cell = Tuple[int, int, int]  # x, y, and the height of the floor stood on
Point = Tuple[float, float, float]

MAX_DROP = 12  # blocks
MAX_GAP = 4  # cells from take-off to landing: three empty ones between
ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
RUN_SPEED = 7.0
AIR_ACCELERATION = 12.0
# The side lanes, as fractions of half the arena's width, and how strongly they draw.
LANE_CENTRE = 0.65
LANE_HALF_WIDTH = 0.3
LANE_PULL = 4.0
# What a robot likes, besides getting there soon: ways with walls close by, or ones with a view.
TIGHT, ANY, OPEN = -1, 0, 1
VIEW = 40.0  # metres; seeing further than that makes no difference
CLOSED_IN, WIDE_OPEN = 7.0, 15.0  # metres that one sees, as in SurfaceNav._views
DETOUR = {TIGHT: 0.8, OPEN: 0.6}  # how much further it goes for that, at most, as a share of the way
# Above 1, searches head for the goal more directly, for a slightly longer route.
EAGERNESS = 1.3
SEARCH_GAP = 0.012  # seconds between turns at searching, so that no tick has to do two
NOWHERE = 255  # on a sign, where there is no way
TURN_CELLS = 1500  # places looked at in one turn, about 5 ms; long searches take several


class Step(NamedTuple):
    """One leg of a route: how to get to ``pos``."""

    pos: Point
    move: str  # walk, hop, drop, gap, pad or portal


class SurfaceNav:
    def __init__(
        self,
        solid: Set[Cell],
        cube: float = 1.0,
        pads: Iterable = (),
        portals: Iterable = (),
        gravity: float = 9.81,
        run_speed: float = RUN_SPEED,
        path: Optional[ArenaPath] = None,
    ) -> None:
        self.solid, self.cube = solid, cube
        self._gravity, self._run_speed = gravity, run_speed
        self.cells: Set[Cell] = {
            (x, y, z + 1) for x, y, z in solid if (x, y, z + 1) not in solid and (x, y, z + 2) not in solid
        }
        self.path = path  # lanes follow it; without one, they run along x
        self._half_width = max((abs(y + 0.5) for _, y, _ in self.cells), default=1.0)
        self._columns: Dict[Tuple[int, int], List[int]] = {}
        for x, y, z in self.cells:
            self._columns.setdefault((x, y), []).append(z)
        for floors in self._columns.values():
            floors.sort()
        # Places that act on whoever steps there, so ordinary walking keeps off them.
        self._pads = {self.cell_at(pad.pos): float(pad.speed) for pad in pads}
        self._portals: Dict[Cell, Cell] = {}
        for portal in portals:
            a, b = self.cell_at(portal.a), self.cell_at(portal.b)
            self._portals[a], self._portals[b] = b, a
        self._special = set(self._pads) | set(self._portals)
        self._moves: Dict[Cell, List[Tuple[Cell, float, str]]] = {}
        self._reachable: Set[Cell] = self.cells
        self._searched_at = -math.inf
        self._walks: Dict[Tuple[Cell, Cell], bool] = {}
        self._links: List[List[Tuple[int, float, str]]] = []  # filled in by _prepare
        self._into: Optional[List[List[Tuple[int, float, int]]]] = None  # the same backwards, once it is needed
        self._routes: "OrderedDict[Tuple[Cell, Cell, int, int], List[Step]]" = OrderedDict()
        # For each place that is asked for a lot, lane and liking: the best next move from everywhere, as a number in _links.
        self._signs: Dict[Tuple[Cell, int, int], Sequence[int]] = {}
        self._signs_home: Dict[Tuple[Cell, int, int], Sequence[int]] = {}  # those to the bases alone
        self._reached: List[int] = []  # where the signs for each place are
        self.asked: Optional[Dict[Cell, int]] = None  # how often each place was, for those who want to know
        self._made: Optional[Tuple[Any, List[Tuple[Tuple[Cell, Cell, int, int], List[Step]]]]] = None  # by make_once

    def start_afresh(self) -> None:
        """Forget the routes found so far, so that a new match does not depend on the last one."""
        self._routes.clear()
        self._searched_at = -math.inf

    def make_once(self, make: Callable[[], Any]) -> Any:
        """Return a copy of what ``make`` returns, which is kept for later matches.

        The routes that were known afterwards are known again each time, as bots
        do not have to search for those. So a match does not depend on the last one.
        It is made without the book of routes, as commanders and throws go by the
        numbers of the spots, which must not change with it.
        """
        if self._made is None:
            signs, self._signs = self._signs, self._signs_home
            try:
                self._made = make(), list(self._routes.items())
            finally:
                self._signs = signs
        made, routes = self._made
        self._routes = OrderedDict(routes)
        return copy.copy(made)

    def limit_to(self, starts: Iterable[Sequence[float]], name: str = "") -> None:
        """Only treat places that can be reached from ``starts`` as destinations.

        Also works out the ways back to each start, as they are asked for all the time.
        ``name`` is that of the arena, if there may be a book with its routes.
        """
        homes = [cell for cell in (self.nearest(s) for s in starts) if cell is not None]
        todo = list(homes)
        seen = set(todo)
        while todo:
            for cell, _, _ in self.moves(todo.pop()):
                cell = self._portals.get(cell, cell)
                if cell not in seen:
                    seen.add(cell)
                    todo.append(cell)
        self._reachable = seen
        self._prepare()
        self._moves.clear()  # searches use the links made from them, and hardly anything else asks
        self._reached = [0] * len(self._ids)
        for number, cell in enumerate(sorted(seen)):
            self._reached[self._index[cell]] = number
        signs = route_book.signs_for(name, self) if name else {}
        self._signs_home = {(home, *wishes): row for home in homes for wishes, row in
                            (((w, signs[(home, *w)]) for w in self._costs) if (home, 0, ANY) in signs else self.signs_to(home).items())}
        self._signs = {**signs, **self._signs_home}

    @property
    def reachable(self) -> Set[Cell]:
        return self._reachable

    # ---------- Places ----------
    def cell_at(self, pos: Sequence[float]) -> Cell:
        c = self.cube
        return (math.floor(pos[0] / c), math.floor(pos[1] / c), round(pos[2] / c))

    def point(self, cell: Cell) -> Point:
        return ((cell[0] + 0.5) * self.cube, (cell[1] + 0.5) * self.cube, cell[2] * self.cube)

    def floor_below(self, x: float, y: float, z: float) -> Optional[float]:
        """Return the height of the first floor at or below ``z``, or None over a drop."""
        floors = self._columns.get((math.floor(x / self.cube), math.floor(y / self.cube)), ())
        below = [f for f in floors if f * self.cube <= z + 0.3]
        return below[-1] * self.cube if below else None

    def is_open_floor(self, column: Tuple[int, int], z: int) -> bool:
        """Return True for floor clear of pads and portals."""
        return (column[0], column[1], z) in self.cells and (column[0], column[1], z) not in self._special

    def is_narrow(self, pos: Sequence[float]) -> bool:
        """Return True if there is an edge or a wall next to this place."""
        return self._edge_cost(self.cell_at(pos)) > 0.0

    def nearest(self, pos: Sequence[float], reach: int = 12) -> Optional[Cell]:
        """Return the standing place closest to ``pos``, counting height double."""
        c, columns = self.cube, self._columns
        cx, cy = math.floor(pos[0] / c), math.floor(pos[1] / c)
        best, best_cost = None, math.inf
        for ring in range(reach + 1):
            if best_cost <= (ring - 1) * c:
                break
            for x in range(cx - ring, cx + ring + 1):
                edge = abs(x - cx) == ring
                for y in range(cy - ring, cy + ring + 1) if edge else (cy - ring, cy + ring):
                    if (x, y) not in columns:
                        continue
                    away = math.hypot((x + 0.5) * c - pos[0], (y + 0.5) * c - pos[1])
                    if away >= best_cost:
                        continue
                    for z in columns[x, y]:
                        cost = away + 2.0 * abs(z * c - pos[2])
                        if cost < best_cost and (x, y, z) in self._reachable and not (ring and (x, y, z) in self._special):
                            best, best_cost = (x, y, z), cost
        return best

    # ---------- Moves ----------
    def _open(self, x: int, y: int, z: int, height: int = 2) -> bool:
        return all((x, y, z + h) not in self.solid for h in range(height))

    def moves(self, cell: Cell) -> List[Tuple[Cell, float, str]]:
        """Return (destination, cost in metres, kind) for everything possible from a cell."""
        if cell not in self._moves:
            self._moves[cell] = self._pad_moves(cell) if cell in self._pads else self._foot_moves(cell)
        return self._moves[cell]

    def _edge_cost(self, cell: Cell) -> float:
        """Prefer keeping a step away from walls and drops."""
        x, y, z = cell
        near = sum((x + dx, y + dy, z) not in self.cells for dx, dy in ORTHOGONAL)
        return 0.25 * near

    def _foot_moves(self, cell: Cell) -> List[Tuple[Cell, float, str]]:
        x, y, z = cell
        out = []
        for dx, dy in ORTHOGONAL:
            level = (x + dx, y + dy, z)
            if level in self.cells:
                out.append((level, 1.0 + self._edge_cost(level), "walk"))
                continue
            up = (x + dx, y + dy, z + 1)
            if up in self.cells:
                if self._open(x, y, z, 3):
                    out.append((up, 2.0, "hop"))
                continue
            if not self._open(x + dx, y + dy, z):
                continue
            floors = [f for f in self._columns.get((x + dx, y + dy), ()) if f < z]
            if floors and z - floors[-1] <= MAX_DROP:
                landing = (x + dx, y + dy, floors[-1])
                height = z - floors[-1]
                # The higher the drop, the more a tight landing matters.
                out.append((landing, 1.5 + 0.25 * height + self._edge_cost(landing) * height, "drop"))
            out.extend(self._gap_moves(cell, dx, dy))
        for dx, dy in DIAGONAL:
            level = (x + dx, y + dy, z)
            # Both cells beside the diagonal must be floor, so nobody clips a corner or a drop.
            if level in self.cells and (x + dx, y, z) in self.cells and (x, y + dy, z) in self.cells:
                if (x + dx, y, z) not in self._special and (x, y + dy, z) not in self._special:
                    out.append((level, math.sqrt(2) + self._edge_cost(level), "walk"))
        return [(c, cost * self.cube, kind) for c, cost, kind in out]

    def _gap_moves(self, cell: Cell, dx: int, dy: int) -> Iterable[Tuple[Cell, float, str]]:
        x, y, z = cell
        if (x - dx, y - dy, z) not in self.cells or not self._open(x, y, z, 3):
            return  # needs a run-up and headroom
        for k in range(2, MAX_GAP + 1):
            nx, ny = x + dx * k, y + dy * k
            if not self._open(x + dx * (k - 1), y + dy * (k - 1), z, 3):
                return
            for rise in (0, 1) if k < MAX_GAP else (0,):
                if (nx, ny, z + rise) in self.cells:
                    yield (nx, ny, z + rise), k + 2.0, "gap"
                    return
            if k > 2:
                for rise in (-1, -2):
                    if (nx, ny, z + rise) in self.cells and self._open(nx, ny, z, 3):
                        yield (nx, ny, z + rise), k + 2.0, "gap"
                        break

    def _pad_moves(self, cell: Cell) -> List[Tuple[Cell, float, str]]:
        """Return where a launch can land, steering straight there once high enough."""
        x, y, z = cell
        speed, g = self._pads[cell], self._gravity
        top = speed * speed / (2.0 * g)
        head = 0
        while head < top / self.cube + 2 and (x, y, z + head) not in self.solid:
            head += 1
        top = min(top, (head - 2) * self.cube)
        out = []
        reach = int(self._run_speed * 2 * speed / g / self.cube) + 1
        for nx in range(x - reach, x + reach + 1):
            for ny in range(y - reach, y + reach + 1):
                for nz in self._columns.get((nx, ny), ()):
                    rise = (nz - z) * self.cube
                    if rise < 1.5 * self.cube or rise > top - 0.6 or (nx, ny, nz) in self._special:
                        continue
                    # Time spent above the landing height, less the time to get moving.
                    airtime = math.sqrt(speed * speed - 2 * g * rise) / g * 2
                    far = self._run_speed * (airtime - 0.25) - self._run_speed**2 / (2 * AIR_ACCELERATION)
                    distance = math.hypot(nx - x, ny - y) * self.cube
                    if distance <= 0.85 * far and self._clear_flight((x, y), (nx, ny), nz):
                        cost = distance + 0.5 * rise + 2.0 + 4.0 * self._edge_cost((nx, ny, nz))
                        out.append(((nx, ny, nz), cost, "pad"))
        return out

    def _clear_flight(self, start: Tuple[int, int], end: Tuple[int, int], z: int) -> bool:
        steps = 3 * max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
        for i in range(steps + 1):
            x = math.floor(start[0] + 0.5 + (end[0] - start[0]) * i / steps)
            y = math.floor(start[1] + 0.5 + (end[1] - start[1]) * i / steps)
            if not self._open(x, y, z, 3):
                return False
        return True

    # ---------- Distances ----------
    @property
    def run_speed(self) -> float:
        return self._run_speed

    @property
    def portal_cells(self) -> List[Cell]:
        return sorted(self._portals)

    def distances(self, places: Sequence[Sequence[float]]) -> List[List[float]]:
        """Return how far it is from each place to each other, by the quickest way, in metres of walking."""
        if not self._ids:
            self._prepare()
        cells = [self._index[self.nearest(p)] for p in places]
        out = []
        for start in cells:
            far, left, ends = [math.inf] * len(self._ids), [(0.0, start)], set(cells)
            far[start] = 0.0
            while left and ends:
                gone, here = heapq.heappop(left)
                if gone > far[here]:
                    continue
                ends.discard(here)
                for after, cost, _ in self._links[here]:
                    if gone + cost < far[after]:
                        far[after] = gone + cost
                        heapq.heappush(left, (gone + cost, after))
            out.append([far[c] for c in cells])
        return out

    # ---------- Routes ----------
    def route(self, start: Sequence[float], goal: Sequence[float], lane: int = 0, likes: int = ANY) -> List[Step]:
        """Return the steps from one position to another; empty if there is no way.

        Positions are at floor height. ``lane`` is -1 or 1 to prefer going round
        by the low-y or high-y side of the arena, or 0 for the quickest way.
        ``likes`` is TIGHT or OPEN to prefer such ways.
        """
        search = self.search(start, goal, lane, likes)
        while True:
            try:
                next(search)
            except StopIteration as found:
                return found.value

    def search(self, start: Sequence[float], goal: Sequence[float], lane: int = 0, likes: int = ANY) -> Generator[None, None, List[Step]]:
        """Like ``route``, but pauses after every turn's worth of work."""
        a, b = self.nearest(start), self.nearest(goal)
        if a is None or b is None:
            return []
        key = (a, b, lane, likes)
        if self.asked is not None:
            self.asked[b] = self.asked.get(b, 0) + 1
        steps = self._routes.get(key)
        if steps is None:
            signs = self._signs.get((b, lane, likes))
            if signs is not None:
                steps = self._smooth(a, self._follow(signs, a, b))
            else:
                steps = yield from self._search(a, b, lane, likes)
            self._routes[key] = steps
            if len(self._routes) > 512:
                self._routes.popitem(last=False)
        self._routes.move_to_end(key)
        return steps

    def signs_to(self, goal: Cell) -> Dict[Tuple[int, int], bytes]:
        """Search backwards from a place, to know the best move towards it from every other. By lane and liking."""
        into = self._into
        if into is None:
            into = self._into = [[] for _ in self._ids]
            for here, links in enumerate(self._links):
                for number, (after, cost, _) in enumerate(links):
                    into[after].append((here, cost, number))
        last, out, standing = self._index[goal], {}, [self._index[cell] for cell in sorted(self._reachable)]
        for wishes, dearer in self._costs.items():
            best, signs = [math.inf] * len(into), [NOWHERE] * len(into)
            best[last] = 0.0
            queue = [(0.0, last)]
            while queue:
                left, here = heapq.heappop(queue)
                if left > best[here]:
                    continue
                for before, cost, number in into[here]:
                    total = left + cost * dearer[before]
                    if total < best[before]:
                        best[before], signs[before] = total, number
                        heapq.heappush(queue, (total, before))
            out[wishes] = bytes(signs[i] for i in standing)
        return out

    def _follow(self, signs: Sequence[int], start: Cell, goal: Cell) -> List[Tuple[Cell, str]]:
        links, ids, reached = self._links, self._ids, self._reached
        legs, here, last = [], self._index[start], self._index[goal]
        while here != last:
            number = signs[reached[here]]
            if number == NOWHERE:
                return []
            here, _, kind = links[here][number]
            legs.append((ids[here], kind))
        return legs

    def take_turn(self, now: float) -> bool:
        """Return True if a bot may search now, or carry on searching. If not, it should ask again later."""
        if 0.0 <= now - self._searched_at < SEARCH_GAP:
            return False
        self._searched_at = now
        return True

    def _lane_cost(self, cell: Cell, lane: int) -> float:
        """Return how many times dearer a cell is for being outside the lane."""
        if not lane:
            if self.path is None:
                return 1.0
            # Back alleys beside the main way are for the side lanes.
            x, y, _ = self.point(cell)
            return 1.0 + 2.0 * max(0.0, abs(self.path.locate(x, y)[1]) / self.path.half_width - 1.0)
        if self.path is not None:
            across = self.path.share_across(*self.point(cell)[:2])
        else:
            across = (cell[1] + 0.5) / self._half_width
        return 1.0 + LANE_PULL * max(0.0, abs(across - LANE_CENTRE * lane) - LANE_HALF_WIDTH)

    def _views(self) -> np.ndarray:
        """Return how far one sees from each place, over all directions. Long views count for more: an avenue is no place to hide."""
        solid = np.array(list(self.solid))
        low = solid.min(axis=0)
        grid = np.zeros(solid.max(axis=0) - low + 2, bool)
        grid[tuple((solid - low).T)] = True
        cells = np.array(self._ids) - low
        eye = np.minimum(cells[:, 2] + 1, grid.shape[2] - 1)  # the second block above the floor, where a player's eyes are
        total, going = np.zeros(len(cells)), np.ones((32, len(cells)), bool)
        for far in range(1, int(VIEW / self.cube) + 1):
            for i in range(32):
                angle = 2.0 * math.pi * i / 32
                x, y = (np.floor(cells[:, axis] + 0.5 + far * way).astype(int) for axis, way in ((0, math.cos(angle)), (1, math.sin(angle))))
                inside = (0 <= x) & (x < grid.shape[0]) & (0 <= y) & (y < grid.shape[1])
                going[i] &= ~(inside & grid[np.where(inside, x, 0), np.where(inside, y, 0), eye])
            total += (2 * far - 1) * going.sum(axis=0)  # which adds up to the square of how far it goes
        return self.cube * np.sqrt(total / 32)

    def _prepare(self) -> None:
        """Work out every move once, so that searching is only looking things up."""
        self._ids = list(self.cells)
        self._into = None
        index = {cell: i for i, cell in enumerate(self._ids)}
        self._index = index
        ends = [self.point(cell) for cell in self._portals]
        self._spots = [self.point(cell) for cell in self._ids]
        self._to_portal = [min((math.dist(p, end) for end in ends), default=math.inf) for p in self._spots]
        open_ = np.clip((self._views() - CLOSED_IN) / (WIDE_OPEN - CLOSED_IN), 0.0, 1.0)
        dislikes = {ANY: 0.0 * open_, TIGHT: DETOUR[TIGHT] * open_, OPEN: DETOUR[OPEN] * (1.0 - open_)}
        lanes = {lane: np.array([self._lane_cost(cell, lane) for cell in self._ids]) for lane in (-1, 0, 1)}
        self._costs = {(lane, likes): (cost * (1.0 + more)).tolist() for lane, cost in lanes.items() for likes, more in dislikes.items()}  # how many times dearer each place is
        self._links = []
        for cell in self._ids:
            links = []
            for after, cost, kind in self.moves(cell):
                # Stepping on a portal means coming out of the other one.
                out = self._portals.get(after)
                if out is None:
                    links.append((index[after], cost, kind))
                elif out != cell:
                    links.append((index[out], cost, "portal"))
            self._links.append(links)

    def _search(self, start: Cell, goal: Cell, lane: int = 0, likes: int = ANY) -> Generator[None, None, List[Step]]:
        if not self._links:
            self._prepare()
        first, last = self._index[start], self._index[goal]
        links, spots, to_portal, lane_cost = self._links, self._spots, self._to_portal, self._costs[lane, likes]
        gx, gy, _ = spots[last]
        # The least it can take from any portal to the goal.
        from_portal = min((math.dist(self.point(end), spots[last]) for end in self._portals), default=math.inf)
        hypot, push, pop = math.hypot, heapq.heappush, heapq.heappop

        best = [math.inf] * len(links)
        came: Dict[int, Tuple[int, str]] = {}
        done = bytearray(len(links))
        best[first] = 0.0
        queue = [(0.0, first)]
        turn = TURN_CELLS
        while queue:
            _, here = pop(queue)
            if here == last:
                break
            if done[here]:
                continue
            done[here] = 1
            turn -= 1
            if not turn:
                turn = TURN_CELLS
                yield
            so_far, dearer = best[here], lane_cost[here]
            for after, cost, kind in links[here]:
                total = so_far + cost * dearer
                if total < best[after]:
                    best[after] = total
                    came[after] = (here, kind)
                    x, y, _ = spots[after]
                    left, by_portal = hypot(x - gx, y - gy), to_portal[after] + from_portal
                    push(queue, (total + EAGERNESS * (left if left < by_portal else by_portal), after))
        else:
            return []
        legs, here = [], last
        while here != first:
            before, kind = came[here]
            legs.append((self._ids[here], kind))
            here = before
        legs.reverse()
        return self._smooth(start, legs)

    def _smooth(self, start: Cell, legs: List[Tuple[Cell, str]]) -> List[Step]:
        """Turn a chain of neighbouring cells into as few straight walks as possible."""
        out: List[Step] = []
        anchor, i = start, 0
        while i < len(legs):
            cell, kind = legs[i]
            if kind != "walk":
                if kind == "portal":
                    out.append(Step(self.point(self._portals[cell]), "portal"))
                elif kind == "gap":
                    # Line up one cell back, so the take-off is straight and at speed.
                    dx = (cell[0] > anchor[0]) - (cell[0] < anchor[0])
                    dy = (cell[1] > anchor[1]) - (cell[1] < anchor[1])
                    run_up = (anchor[0] - dx, anchor[1] - dy, anchor[2])
                    if out and out[-1] == Step(self.point(anchor), "walk"):
                        came_from = self.cell_at(out[-2].pos) if len(out) > 1 else start
                        if self.straight_walk(came_from, run_up):
                            out.pop()  # go straight to the run-up, not to the edge first
                    out.append(Step(self.point(run_up), "walk"))
                    out.append(Step(self.point(anchor), "walk"))
                    out.append(Step(self.point(cell), kind))
                else:
                    out.append(Step(self.point(cell), kind))
                anchor = cell
                i += 1
                continue
            last = i
            while last + 1 < len(legs) and legs[last + 1][1] == "walk" and self.straight_walk(anchor, legs[last + 1][0]):
                last += 1
            anchor = legs[last][0]
            out.append(Step(self.point(anchor), "walk"))
            i = last + 1
        return out

    def portal_exit(self, pos: Sequence[float]) -> Point:
        return self.point(self._portals[self.cell_at(pos)])

    def straight_walk(self, a: Cell, b: Cell) -> bool:
        """Return True if a player can walk straight between two cells on one floor."""
        if a[2] != b[2]:
            return False
        known = self._walks.get((a, b))
        if known is None:
            if len(self._walks) >= 60_000:
                self._walks.clear()
            known = self._walks[(a, b)] = self._check_walk(a, b)
        return known

    def _check_walk(self, a: Cell, b: Cell) -> bool:
        z = a[2]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return True
        # Check both edges of the player's path as well as its middle.
        sx, sy = -dy / length * 0.42, dx / length * 0.42
        steps = int(length * 3) + 1
        cells, special, floor = self.cells, self._special, math.floor
        for ox, oy in ((sx, sy), (0.0, 0.0), (-sx, -sy)):
            x0, y0, last = a[0] + 0.5 + ox, a[1] + 0.5 + oy, None
            for i in range(steps + 1):
                t = i / steps
                cell = (floor(x0 + dx * t), floor(y0 + dy * t), z)
                if cell != last:
                    if cell not in cells or (cell in special and cell != b):
                        return False
                    last = cell
        return True

    def route_length(self, start: Sequence[float], steps: Sequence[Step]) -> float:
        total, here = 0.0, tuple(start)
        for step in steps:
            if step.move != "portal":
                total += math.dist(here, step.pos)
                here = step.pos
            else:
                total += math.dist(here, step.pos)
                here = self.portal_exit(step.pos)
        return total
