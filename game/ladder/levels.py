"""The levels of robots, from one for small children to the best there is, and how strong each has turned out to be.

How good robots of a level are is written down here. How strong that makes them
is measured by ``python -m training.levels``, which plays levels against each
other and writes ``configs/robot_ratings.json``. Do that again when the rules of
the game or the commanders change.
"""
from __future__ import annotations

import json
import math
from bisect import bisect
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

FILE = Path(__file__).resolve().parents[2] / "configs" / "robot_ratings.json"
SCALE = 400.0 / math.log(10.0)  # as in chess: 200 more is a chance of 76 %
SPREAD = 0.05  # robots of a level are never quite the same
SKILLS = (-0.95, -0.64, -0.34, -0.07, 0.16, 0.37, 0.55, 0.71, 0.86, 0.99)  # of levels 1 to 10, so that each is about as much better than the one before


class Level(NamedTuple):
    number: int  # from 1
    skill: float  # as "level" under "skill" in the settings for bots
    rating: float

    def settings(self) -> Dict[str, Any]:
        """Return what to put under "skill" for such robots."""
        return {"level": self.skill, "spread": SPREAD}


@lru_cache(maxsize=1)
def measured() -> Dict[str, Any]:
    """Return what was found out last: the rating of every level, and by how much attackers have it easier."""
    return json.loads(FILE.read_text())


@lru_cache(maxsize=1)
def levels() -> Tuple[Level, ...]:
    ratings = measured()["ratings"]
    return tuple(Level(i, skill, float(rating)) for i, (skill, rating) in enumerate(zip(SKILLS, ratings), 1))


def rating_of(skill: float) -> float:
    """Return how strong robots of a skill are, from the levels below and above it."""
    all_ = levels()
    below = max(0, min(len(all_) - 2, bisect(SKILLS, skill) - 1))
    a, b = all_[below], all_[below + 1]
    share = max(0.0, min(1.0, (skill - a.skill) / (b.skill - a.skill)))
    return a.rating + share * (b.rating - a.rating)


def chance(ours: float, theirs: float, ease: float = 0.0) -> float:
    """Return how likely those rated ``ours`` win a round. ``ease`` is how much easier their side has it."""
    return 1.0 / (1.0 + math.exp(-(ours - theirs + ease) / SCALE))
