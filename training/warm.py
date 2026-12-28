"""Loads every arena when imported, so that worker processes made from this one share them."""
import gc
import os

from .match import Match, Setup
from .plan import KINDS

if os.environ.get("LASER_TAG_WARM") == "1":
    for _kind in KINDS.values():
        for _arena in (*_kind.arenas, *_kind.held_back):
            Match(Setup(_arena, "random", "random", seconds=1.0, per_team=1))
    gc.collect()
    gc.freeze()  # so that tidying up does not touch, and so copy, what is shared
