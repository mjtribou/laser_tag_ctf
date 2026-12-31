"""Chooses which robots to play with and against, so that a round could go either way."""
from __future__ import annotations

import math
from typing import List, NamedTuple, Sequence, Tuple

from .levels import SCALE, Level, chance, levels
from .rating import ease, strength

FAIR, KIND = 0.5, 0.6  # how likely people should win, usually, and if they are new or young
COMFORT, MOST = 0.05, 0.75  # more for each round lost in a row after the first, and how far that goes


class Robots(NamedTuple):
    mates: Tuple[Level, ...]
    foes: Tuple[Level, ...]
    odds: float  # how likely people win with these


def wanted(kind: bool, lost_in_a_row: int = 0) -> float:
    """Return how likely people should win. Losing again and again is no fun, so it gets easier for a while."""
    return min(MOST, (KIND if kind else FAIR) + COMFORT * max(0, lost_in_a_row - 1))


def near(rating: float, number: int) -> Tuple[Level, ...]:
    """Return so many robots that have this rating on average, or as near as there are."""
    every = levels()
    above = next((i for i, lv in enumerate(every) if lv.rating >= rating), len(every) - 1)
    low, high = every[max(0, above - 1)], every[above]
    if rating <= every[0].rating:
        return (every[0],) * number
    gap = high.rating - low.rating
    share = min(1.0, max(0.0, (rating - low.rating) / gap)) if gap > 0 else 1.0
    better = round(share * number)
    return (high,) * better + (low,) * (number - better)


def choose(people: Sequence[float], per_team: int, attacks: bool, odds: float = FAIR) -> Robots:
    """Return robots for both teams, for people with these ratings who play together.

    Teammates are about as good as the people are, so that everyone matters. Only
    if there are no robots weak or strong enough to play against, they are not.
    """
    if not people:
        raise ValueError("There is nobody to choose robots for")
    need = SCALE * math.log(odds / (1.0 - odds)) - ease(attacks)  # how much better the people's team has to be
    found: List[Robots] = []
    own = strength(people)
    for shift in range(0, 2 * len(levels()) + 1):
        for way in (1, -1) if shift else (1,):
            mates = near(own + 60.0 * shift * way, max(0, per_team - len(people)))
            ours = strength([*people, *(m.rating for m in mates)])
            foes = near(ours - need, per_team)
            found.append(Robots(mates, foes, chance(ours, strength([f.rating for f in foes]), ease(attacks))))
            if abs(found[-1].odds - odds) < 0.04:
                return found[-1]
    return min(found, key=lambda r: abs(r.odds - odds))
