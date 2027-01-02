"""How good a player is thought to be, and how sure that is.

After every round this moves towards whatever explains best what happened: who
won, against which robots, and whom the player put out or was put out by. A
round won against the odds counts for more than one that was as good as won.
Players see their league (see leagues.py), and the number only if they turn that on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from .levels import SCALE, chance, levels, measured

NEW, YOUNG = 4, 1  # the levels that a new player is thought to be like, and one who says they are young
UNSURE, SUREST = 320.0, 55.0
DRIFT = 9.0  # how much a player may change from one round to the next
MOST = 150.0  # that one round may change it
PROVEN, CAUTION = 100.0, 3.0  # when unsure by more than this, leagues go by a lower rating, by so much for each point
SETTLED = 120.0  # as sure as this, the number is no longer a first guess
DUEL_WORTH = 0.5  # duels of one round are not independent of each other, nor all there is to playing well


@dataclass(frozen=True)
class Skill:
    """What is known about a player."""

    rating: float
    unsure: float = UNSURE

    @property
    def proven(self) -> float:
        """The rating, and less than that as long as it is mostly a guess. It rarely gets surer than 90, so this has to stop mattering before that."""
        return self.rating - CAUTION * max(0.0, self.unsure - PROVEN)

    def shown(self) -> Dict[str, Any]:
        """Return the number to show, and whether it is still a guess."""
        return {"rating": round(self.rating), "guess": self.unsure > SETTLED}


def fresh(young: bool = False) -> Skill:
    """Return what to think of someone who has not played yet."""
    return Skill(levels()[(YOUNG if young else NEW) - 1].rating)


@dataclass(frozen=True)
class Round:
    """How a round went for one player."""

    won: bool
    mates: Tuple[float, ...]  # ratings of the others in the team
    foes: Tuple[float, ...]
    attacked: bool
    put_out: Tuple[float, ...] = ()  # ratings of those whom the player put out, and of those who put the player out
    out_by: Tuple[float, ...] = ()


def strength(team: Sequence[float]) -> float:
    """Return how good a team is, on the scale of teams that are all of one level."""
    return sum(team) / len(team)


def ease(attacks: bool) -> float:
    """Return how much easier a side has it, in rating."""
    found = float(measured()["attackers"])
    return found if attacks else -found


def after(skill: Skill, played: Round) -> Skill:
    """Return what to think of a player after a round."""
    unsure = math.hypot(skill.unsure, DRIFT)
    pull, sure = 0.0, 1.0 / unsure**2

    def learn(slope: float, expected: float, happened: float, worth: float) -> None:
        nonlocal pull, sure
        slope /= SCALE
        pull += worth * slope * (happened - expected)
        sure += worth * slope**2 * expected * (1.0 - expected)

    team = (skill.rating, *played.mates)
    learn(1.0 / len(team), chance(strength(team), strength(played.foes), ease(played.attacked)), float(played.won), 1.0)
    share = float(measured()["duels"])
    for other, won in [(r, 1.0) for r in played.put_out] + [(r, 0.0) for r in played.out_by]:
        learn(share, chance(share * skill.rating, share * other), won, DUEL_WORTH)
    move = max(-MOST, min(MOST, pull / sure))
    return replace(skill, rating=skill.rating + move, unsure=max(SUREST, math.sqrt(1.0 / sure)))
