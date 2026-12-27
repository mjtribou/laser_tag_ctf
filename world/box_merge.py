"""Merge solid voxels into a small set of axis-aligned boxes for collision."""
from __future__ import annotations

from typing import Iterable, List, Set, Tuple

Cell = Tuple[int, int, int]
Box = Tuple[Cell, Cell]  # inclusive minimum, exclusive maximum


def merge_voxels(voxels: Iterable[Cell]) -> List[Box]:
    """Cover ``voxels`` exactly with non-overlapping boxes, greedily grown along x, y, z."""
    remaining: Set[Cell] = set(voxels)
    boxes: List[Box] = []
    for start in sorted(remaining, key=lambda c: (c[2], c[1], c[0])):
        if start not in remaining:
            continue
        low = list(start)
        high = [c + 1 for c in start]
        for axis in range(3):
            while True:
                spans = [range(low[i], high[i]) for i in range(3)]
                spans[axis] = range(high[axis], high[axis] + 1)
                if not all((x, y, z) in remaining for x in spans[0] for y in spans[1] for z in spans[2]):
                    break
                high[axis] += 1
        remaining.difference_update(
            (x, y, z)
            for x in range(low[0], high[0])
            for y in range(low[1], high[1])
            for z in range(low[2], high[2])
        )
        boxes.append((tuple(low), tuple(high)))
    return boxes
