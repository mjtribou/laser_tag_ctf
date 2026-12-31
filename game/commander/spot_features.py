"""The same as point_features.py, for commanders that know the arena spot by spot.

What they see and the choices they had come first and are the same, so that a
commander without a map can be upgraded; see training/upgrade.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import point_features as plain
from .features import MEMORY, Layout, View
from .orders import Fire, Job, Order, Stance
from .situation import Situation
from .spots import SPOT, SpotMap

WAITS = (0.0, 4.0, 8.0, 12.0)  # seconds until it is time to arrive; 0 for no matter
HEADS = {**plain.HEADS, "when": len(WAITS), "eyes": 2, "fire": len(Fire)}  # eyes: 1 to watch a spot of the commander's choice
MATTERS = {**plain.MATTERS, "when": (Job.TAKE, Job.GO), "eyes": (Job.GO,)}
SPOT_COLUMN, WATCH_COLUMN = len(HEADS), len(HEADS) + 1  # of an action, after the heads
MATE = plain.MATE + 4
MOVING = 8  # numbers for each spot that change all the time
EACH, KEY, HIDDEN = 48, 32, 128  # sizes of the part of the network that reads the map
MAP_LAYERS = {
    "map1": (SPOT, EACH), "map2": (EACH, EACH), "near2": (EACH, EACH), "sight2": (EACH, EACH), "map3": (EACH, EACH), "near3": (EACH, EACH), "sight3": (EACH, EACH),
    "now": (EACH + MOVING, EACH), "key": (EACH, KEY), "ask": (64, KEY), "told": (EACH, HIDDEN),
    "goto": (HIDDEN, KEY), "eye": (HIDDEN, KEY), "from": (EACH, KEY), "pull": (3, 1),
}
NOWHERE = -1


@dataclass
class SpotView(View):
    """The robots are given as the spots they are nearest to. The map itself is not copied into every view."""

    arena: str = ""
    mirror: bool = False
    at: Optional[np.ndarray] = None  # the spot of each mate, in the order of ``mates``
    bound: Optional[np.ndarray] = None  # and which it was sent to, or NOWHERE
    foes: Optional[np.ndarray] = None  # where each enemy was last seen, or NOWHERE
    fresh: Optional[np.ndarray] = None  # 1 for enemies in sight, down to 0 when forgotten
    flags: Optional[np.ndarray] = None


def see(s: Situation, mirror: bool = False) -> SpotView:
    spots: SpotMap = s.ground.spots
    view = plain.see(s, mirror)
    ordered = sorted(s.mates, key=lambda m: (not (m.ours_to_order and m.alive), m.pid))  # as there
    finer, at, bound = [], [], []
    for m in ordered:
        at.append(spots.nearest(m.spot) if m.alive else NOWHERE)
        o = m.order if m.alive else None
        going = o is not None and o.job is Job.GO and o.spot >= 0
        bound.append(o.spot if going else NOWHERE)
        finer.append([0.0] * 4 if o is None else [
            min(1.0, max(0.0, o.at - s.now) / WAITS[-1]) if o.at else 0.0, float(o.fire in (Fire.CLOSE, Fire.HOLD)), float(o.fire is Fire.COVER),
            min(1.0, float(spots.walk[at[-1], o.spot]) / s.ground.length) if going else 0.0,
        ])
    known = [e.alive and e.spot is not None and e.seen_ago <= MEMORY for e in s.enemies]
    return SpotView(
        view.pids, np.concatenate([view.mates, np.asarray(finer, np.float32).reshape(-1, 4)], axis=1), view.enemies, view.whole,
        s.ground.name, mirror, np.array(at, np.int16), np.array(bound, np.int16),
        np.array([spots.nearest(e.spot) if k else NOWHERE for e, k in zip(s.enemies, known)], np.int16),
        np.array([1.0 - e.seen_ago / MEMORY if k else 0.0 for e, k in zip(s.enemies, known)], np.float32),
        np.array([spots.nearest(p) for _, p in ((s.flags[::-1] if mirror and not s.ground.flags_at_home else s.flags) * 2)[:2]], np.int16),
    )


def moving(spots: SpotMap, at: np.ndarray, bound: np.ndarray, foes: np.ndarray, fresh: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Return the numbers that change for every spot. All arguments may have more dimensions in front."""
    walk, see_ = spots.walk, spots.see

    def rows(table: np.ndarray, which: np.ndarray, missing: float) -> np.ndarray:
        return np.where((which >= 0)[..., None], table[which], np.float32(missing))  # NOWHERE picks the last, to no effect

    ours, theirs, sent = rows(walk, at, 1e3), rows(walk, foes, 1e3), rows(walk, bound, 1e3)
    size = max(1, at.shape[-1])
    return np.stack([
        np.minimum(ours.min(axis=-2) / spots.length, 2.0), (ours < 10.0).sum(axis=-2) / size, rows(see_, at, 0.0).max(axis=-2),
        np.minimum((rows(see_, foes, 0.0) * fresh[..., None]).sum(axis=-2), 2.0), np.minimum(theirs.min(axis=-2) / spots.length, 2.0),
        (sent < 6.0).sum(axis=-2) / size, *(np.exp(-walk[flags[..., i]] / 6.0) for i in range(2)),
    ], axis=-1).astype(np.float32)


def to_order(action: Sequence[int], current: Optional[Order], mirror: bool = False, now: float = 0.0) -> Order:
    if action[0] and current is not None:
        return current
    order = plain.to_order(action[:len(plain.HEADS)], None, mirror)
    when, eyes, fire = (int(a) for a in action[len(plain.HEADS):SPOT_COLUMN])
    going = order.job is Job.GO
    return Order(
        order.job, order.place, order.lane, order.stance, order.grenade, order.together,
        int(action[SPOT_COLUMN]) if going else NOWHERE, int(action[WATCH_COLUMN]) if going and eyes else NOWHERE,
        now + WAITS[when] if when and order.job in MATTERS["when"] else 0.0, Fire(fire),
    )


SPOTS = Layout("rounds", 3, HEADS, MATE, plain.ENEMY, plain.WHOLE, see, to_order, plain.to_action, plain.describe, MATTERS, only_alive=True, more=MAP_LAYERS)
