"""Which matches to train on: varied arenas, team sizes and skills, so that commanders learn to play in general."""
from __future__ import annotations

import random
from typing import Any, Dict

from .match import Setup

# How often each arena comes up. The long ones are where commanders matter most.
ARENAS = {"frontier": 3, "switchback": 3, "canyon": 3, "trench": 1, "reactor": 1, "skyline": 1, "pinball": 1}
HELD_BACK = ("dockyard", "ziggurat", "warp_works")  # never trained on, to see how well it carries over
SECONDS = 150.0


def skills(dice: random.Random, uneven: float = 0.08) -> Dict[str, Any]:
    """Return how good the bots of each team are: much the same on average, but never the same bots."""
    level = dice.uniform(0.35, 0.85)
    return {side: {"level": round(min(0.95, max(0.15, level + dice.gauss(0.0, uneven))), 3), "spread": round(dice.uniform(0.08, 0.3), 3)}
            for side in ("red", "blue")}


def setup(dice: random.Random, seconds: float = SECONDS) -> Setup:
    return Setup(
        dice.choices(list(ARENAS), list(ARENAS.values()))[0], seed=dice.randrange(1, 2**31), seconds=seconds,
        per_team=dice.choice((4, 5, 5, 5, 6)), skill=skills(dice),
    )
