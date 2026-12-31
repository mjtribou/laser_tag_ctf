"""The ground of an arena from above, for the mini map: where robots can walk, and how high up.

The app draws the same map, see FloorPlan.kt.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, List, Set, Tuple

Cell = Tuple[int, int, int]
HEADROOM = 2  # cells
WALL = -128  # where nobody can walk
NEXT_TO = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class FloorPlan:
    """``floors[y][x]`` is the height of the highest floor in each column, in cells, or ``WALL``."""
    low_x: int
    low_y: int
    floors: List[List[int]]
    cube: float

    @property
    def width(self) -> int:
        return len(self.floors[0])

    @property
    def height(self) -> int:
        return len(self.floors)

    def heights(self) -> Tuple[int, int]:
        """Return the lowest and the highest floor."""
        all_floors = [f for row in self.floors for f in row if f != WALL]
        return min(all_floors), max(all_floors)


def starts_of(mapdata: Any) -> List[Tuple[float, float, float]]:
    """Return places in an arena that robots certainly get to."""
    ends = [end for portal in getattr(mapdata, "portals", ()) for end in (portal.a, portal.b)]
    stands = mapdata.flag_stands or (mapdata.neutral_flag_stand,)
    return [tuple(p[:3]) for p in (mapdata.red_base, mapdata.blue_base, *stands, *mapdata.capture_points, *ends)]


def floor_plan(solid: Set[Cell], cube: float, starts: Iterable[Tuple[float, float, float]]) -> FloorPlan:
    """Walk everywhere from ``starts``, up one cube at a time and down any drop, and draw what that covers."""
    lowest = min(z for _, _, z in solid)

    def free(x: int, y: int, z: int) -> bool:
        return all((x, y, z + up) not in solid for up in range(HEADROOM))

    def down(x: int, y: int, z: int) -> Any:
        """Return the floor someone in a free cell comes down on, or None if there is none."""
        while z > lowest:
            if (x, y, z - 1) in solid:
                return x, y, z
            z -= 1
        return None

    todo: deque = deque()
    for x, y, z in starts:
        cell = tuple(int((v / cube) // 1) for v in (x, y, z + 0.1 * cube))
        cell = next(((cell[0], cell[1], cell[2] + up) for up in range(4) if free(cell[0], cell[1], cell[2] + up)), None)
        if cell is not None:
            todo.append(down(*cell))
    seen: Set[Cell] = set()
    while todo:
        here = todo.popleft()
        if here is None or here in seen:
            continue
        seen.add(here)
        x, y, z = here
        for dx, dy in NEXT_TO:
            if free(x + dx, y + dy, z):
                todo.append(down(x + dx, y + dy, z))
            elif free(x + dx, y + dy, z + 1) and free(x, y, z + 1):
                todo.append(down(x + dx, y + dy, z + 1))
    if not seen:
        raise ValueError("nobody can walk anywhere in this arena")
    low_x, low_y = min(x for x, _, _ in seen), min(y for _, y, _ in seen)
    wide, deep = max(x for x, _, _ in seen) - low_x + 1, max(y for _, y, _ in seen) - low_y + 1
    floors = [[WALL] * wide for _ in range(deep)]
    for x, y, z in seen:
        floors[y - low_y][x - low_x] = max(floors[y - low_y][x - low_x], z)
    return FloorPlan(low_x, low_y, floors, cube)
