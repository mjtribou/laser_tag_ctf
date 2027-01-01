"""Teams of robots that are about equally strong, though each robot is as good or bad as luck will have it.

Turned on with "even" under "skill" in the settings for bots. People count as no
better or worse than the robots in their team, as nobody knows how good they are.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Mapping, Sequence

from .bot_skill import BotSkill, roll
from .constants import TEAM_BLUE, TEAM_RED
from .ladder.levels import rating_of

DEALS = 40  # to choose from


def rating(skill: BotSkill) -> float:
    """Return how strong a robot is, which was measured in attack and defend."""
    return rating_of((skill.wits + skill.aim + skill.eyes) / 3.0)


def gap(ours: Sequence[float], theirs: Sequence[float]) -> float:
    """Return how far apart two teams are, by the average rating of their robots."""
    return abs(sum(ours) / len(ours) - sum(theirs) / len(theirs)) if ours and theirs else 0.0


def deal(cfg: Mapping[str, Any], have: Mapping[int, Sequence[float]], missing: Mapping[int, int], dice: Any = random) -> Dict[int, List[BotSkill]]:
    """Return the skills of the robots each team is missing, given the ratings of those it has.

    They are drawn as usual, but many times over, and the draw with the most even teams counts.
    """

    def unevenness(drawn: Dict[int, List[BotSkill]]) -> float:
        return gap(*([*have[team], *map(rating, drawn[team])] for team in (TEAM_RED, TEAM_BLUE)))

    return min(({team: [roll(cfg, dice) for _ in range(missing[team])] for team in (TEAM_RED, TEAM_BLUE)} for _ in range(DEALS)), key=unevenness)


def evener_without(ratings: Mapping[int, float], others: Sequence[float]) -> Dict[int, float]:
    """Return how far apart the teams would be without each robot of a team, by its number."""
    return {pid: gap([r for other, r in ratings.items() if other != pid], others) for pid in ratings}
