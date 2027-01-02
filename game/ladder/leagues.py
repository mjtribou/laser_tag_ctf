"""What players see of how good they are: a league, and stars in it.

It goes by the rating, down as well as up. Only newcomers, whose rating is a
first guess, stand lower than that and climb as it becomes surer. Who is a
little below where their league begins stays in it, so that a single round does
not send anyone back and forth between two leagues.
"""
from __future__ import annotations

from typing import Any, Dict, NamedTuple

from .levels import levels
from .rating import Skill

LEAGUES = ("Bronze", "Silver", "Gold", "Platinum", "Diamond", "Legend")
STARS = 3  # in each league
STAYS = 0.5  # of a star: how far below its beginning someone may be and still stay in a league


class Standing(NamedTuple):
    league: int  # of LEAGUES
    stars: int
    progress: float  # to the next star, or league, from 0 to 1

    def snapshot(self) -> Dict[str, Any]:
        return {"league": LEAGUES[self.league], "number": self.league, "stars": self.stars, "of": STARS, "progress": round(self.progress, 2)}


def floors() -> Dict[int, float]:
    """Return the rating at which each league begins. The last one begins where the best robots are."""
    low, high = levels()[0].rating, levels()[-1].rating
    return {i: low + (high - low) * (i - 1) / (len(LEAGUES) - 2) for i in range(1, len(LEAGUES))}


def standing(skill: Skill, was: int = 0) -> Standing:
    """Return where someone stands who was in the league ``was`` until now."""
    begins, at = floors(), skill.proven
    width = begins[2] - begins[1]
    stays = STAYS * width / (STARS + 1)
    league = max([0] + [i for i, floor in begins.items() if at >= floor - (stays if i <= was else 0.0)])
    done = max(0.0, min(1.0, (at - (begins[league] if league else begins[1] - width)) / width)) * (STARS + 1)
    stars = min(STARS, int(done))
    last = league == len(LEAGUES) - 1 and stars == STARS
    return Standing(league, stars, 1.0 if last else min(1.0, done - stars))
