"""The arenas as commanders with a map know them, for learning."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Sequence

import numpy as np

from game.commander.point_features import _place
from game.commander.point_ground import Place
from game.commander.spot_features import NOWHERE, SpotView, moving
from game.commander.spots import SpotMap

from .match import Match, Setup

TABLES = ("facts", "near", "sight", "walk", "outlook", "pull", "lands")


@lru_cache(maxsize=None)
def spot_map(arena: str) -> SpotMap:
    return Match(Setup(arena, "none", "none", seconds=1.0, per_team=1)).server.commander_desk.ground.spots


def pack_maps(views: Sequence[SpotView]) -> Dict[str, Any]:
    """Return the maps that these were seen on, each once, and what goes with every view."""
    seen = sorted({(v.arena, v.mirror) for v in views})
    out: Dict[str, List[np.ndarray]] = {name: [] for name in TABLES}
    for arena, mirror in seen:
        m = spot_map(arena)
        for name, table in zip(TABLES, (m.told(mirror), m.near, m.sight, m.walk / m.length, m.outlook, m.pull[[_place(p, mirror) for p in Place]], m.lands)):
            out[name].append(table)

    def padded(name: str, missing: float, dtype: Any) -> np.ndarray:
        rows = [getattr(v, name) for v in views]
        full = np.full((len(rows), max(map(len, rows))), missing, dtype)
        for i, r in enumerate(rows):
            full[i, :len(r)] = r
        return full

    which = np.array([seen.index((v.arena, v.mirror)) for v in views])
    at, bound, foes = (padded(name, NOWHERE, np.int64) for name in ("at", "bound", "foes"))
    fresh, flags = padded("fresh", 0.0, np.float32), np.stack([v.flags for v in views]).astype(np.int64)
    changes = np.zeros((len(views), *np.shape(out["facts"][0])[:1], 8), np.float32)
    sizes = np.array([len(v.at) for v in views])
    for i, (arena, _) in enumerate(seen):
        for size in np.unique(sizes[which == i]):  # shares are of the team
            rows = np.flatnonzero((which == i) & (sizes == size))
            for part in np.array_split(rows, max(1, len(rows) // 256)):
                changes[part] = moving(spot_map(arena), at[part, :size], bound[part, :size], foes[part], fresh[part], flags[part])
    return {"maps": {name: np.stack(tables) for name, tables in out.items()}, "which": which, "moving": changes, "at": at}
