"""The ways to the places in a town that robots go to a lot, worked out beforehand.

Searching for routes used to take a seventh of the time of a match. For each of
those places, a book has signs everywhere that say where to go next. The
searches remain for all other places.

    python -m tools.make_routes    # writes the books in configs/routes
"""
from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int, int]

FOLDER = Path(__file__).resolve().parent.parent / "configs" / "routes"


def mark_of(nav: Any) -> int:
    """Return a number that changes with anything that the best ways depend on."""
    mark, ids, order = 0, nav._ids, sorted(range(len(nav._ids)), key=nav._ids.__getitem__)
    for i in order:
        mark = zlib.crc32(repr((ids[i], [(ids[after], round(cost, 3), kind) for after, cost, kind in nav._links[i]])).encode(), mark)
    for wishes, dearer in sorted(nav._costs.items()):
        mark = zlib.crc32(np.round(np.array(dearer)[order], 3).astype(np.float32).tobytes(), zlib.crc32(repr(wishes).encode(), mark))
    return zlib.crc32(repr(sorted(nav.reachable)).encode(), mark)


def write(file: Path, nav: Any, signs: Dict[Cell, Dict[Tuple[int, int], bytes]]) -> None:
    """Write what ``nav.signs_to`` returned for each place."""
    file.parent.mkdir(parents=True, exist_ok=True)
    goals, wishes = sorted(signs), sorted(nav._costs)
    rows = np.stack([[np.frombuffer(signs[goal][w], np.uint8) for goal in goals] for w in wishes])
    np.savez_compressed(file, mark=mark_of(nav), goals=np.array(goals, np.int32), wishes=np.array(wishes, np.int8), signs=rows)
    _read.cache_clear()


@lru_cache(maxsize=None)
def _read(name: str) -> Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    file = FOLDER / f"{name}.npz"
    if not file.exists():
        return None
    with np.load(file) as data:
        return int(data["mark"]), data["goals"], data["wishes"], data["signs"]


def signs_for(name: str, nav: Any) -> Dict[Tuple[Cell, int, int], Sequence[int]]:
    """Return the signs in an arena by goal, lane and liking; none if there are none for it as it is now."""
    book = _read(name)
    if book is None or book[0] != mark_of(nav):
        return {}
    _, goals, wishes, signs = book
    return {(goal, lane, likes): memoryview(signs[i, k]) for i, (lane, likes) in enumerate(wishes.tolist()) for k, goal in enumerate(map(tuple, goals.tolist()))}
