"""Loads arenas when imported, so that worker processes made from this one share them. LASER_TAG_WARM says which."""
import gc
import os

from game.reflexes import surroundings_in

from .match import Match, Setup

if os.environ.get("LASER_TAG_WARM"):
    for _arena in os.environ["LASER_TAG_WARM"].split(","):
        _ground = Match(Setup(_arena, "random", "random", seconds=1.0, per_team=1)).server.commander_desk.ground  # which is kept, too
        if os.environ.get("LASER_TAG_SPOTS"):
            _ground.spots
        surroundings_in(_ground.nav).prepare(_ground.nav)
    gc.collect()
    gc.freeze()  # so that tidying up does not touch, and so copy, what is shared
