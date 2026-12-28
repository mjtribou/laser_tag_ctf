"""Loads every arena when imported, so that worker processes made from this one share them."""
import gc
import os

from .match import Match, Setup
from .plan import ARENAS, HELD_BACK

if os.environ.get("LASER_TAG_WARM") == "1":
    for _arena in (*ARENAS, *HELD_BACK):
        Match(Setup(_arena, "Blitz", "Blitz", seconds=1.0, per_team=1))
    gc.collect()
    gc.freeze()  # so that tidying up does not touch, and so copy, what is shared
