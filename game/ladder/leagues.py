"""What players see of how good they are: a league, and stars in it. Nobody drops out of a league they have reached."""
from __future__ import annotations

from typing import Any, Dict, NamedTuple

from .levels import levels
from .rating import Skill

LEAGUES = ("Bronze", "Silver", "Gold", "Platinum", "Diamond", "Legend")
STARS = 3  # in each league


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


def standing(skill: Skill, best: int = 0) -> Standing:
    """Return where someone stands whose best league so far was ``best``."""
    begins, at = floors(), skill.safe
    league = max([best] + [i for i, floor in begins.items() if at >= floor])
    width = begins[2] - begins[1]
    done = max(0.0, min(1.0, (at - (begins[league] if league else begins[1] - width)) / width)) * (STARS + 1)
    stars = min(STARS, int(done))
    last = league == len(LEAGUES) - 1 and stars == STARS
    return Standing(league, stars, 1.0 if last else min(1.0, done - stars))
