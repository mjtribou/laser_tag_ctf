"""Which matches to train on: varied arenas, team sizes and skills, so that commanders learn to play in general."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from game.commander.features import CLASSIC, Layout
from game.commander.plans import LAYOUT
from game.commander.point_features import POINTS
from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.scripted import PERSONALITIES
from game.commander.spot_features import SPOTS

from .drills import MIXED, TIMES, TO_WIN, Collection
from .match import Setup

SECONDS = 180.0
STEPS = 30  # a second, where the game itself takes 60. Over 560 matches nobody could tell the difference, and it takes a third less time


@dataclass(frozen=True)
class Kind:
    """A kind of game to train for. Each has its own networks, scripted commanders and arenas."""

    layout: Layout
    scripted: Mapping[str, Any]
    arenas: Mapping[str, int]  # how often each comes up; 0 for those only played when asked for
    held_back: Tuple[str, ...] = ()  # never trained on, to see how well it carries over
    lengthy: Tuple[str, ...] = ()  # play these first, so that nobody waits for them
    seconds: float = SECONDS
    to_win: int = 3
    pauses: bool = True
    spots: bool = False  # whether commanders have a map
    sides: bool = False  # whether one team attacks and the other defends, each with commanders of its own

    @property
    def usual(self) -> Tuple[str, ...]:
        """The arenas that come up by themselves."""
        return tuple(a for a, often in self.arenas.items() if often)


KINDS: Dict[str, Kind] = {
    # The long arenas are where commanders matter most.
    "classic": Kind(CLASSIC, PERSONALITIES, {"frontier": 3, "switchback": 3, "canyon": 3, "trench": 1, "reactor": 1, "skyline": 1, "pinball": 1},
                    ("dockyard", "ziggurat", "warp_works"), ("canyon", "frontier", "switchback")),
    "rounds": Kind(POINTS, POINT_PERSONALITIES, {
        "homestretch": 1, "orbit": 1, "undertow": 1, "backstreets": 1,
        "crossroads": 0, "carousel": 0, "bearpit": 0, "stockyard": 0, "wormhole": 0, "longreach": 0,
    }, seconds=120.0, to_win=5, pauses=False),
}
KINDS["spots"] = replace(KINDS["rounds"], layout=SPOTS, spots=True)  # the same game, for commanders with a map
KINDS["plans"] = replace(KINDS["spots"], layout=LAYOUT)  # and for those that make plans as well
# One team attacks, and the other defends.
KINDS["assault"] = replace(KINDS["plans"], arenas={"saltmarket": 1, "terraces": 1, "quayside": 1}, seconds=180.0, to_win=4, sides=True)
KINDS["assault school"] = replace(KINDS["assault"], layout=POINTS, spots=False)  # to learn from the scripted ones, who have no map


def skills(dice: random.Random, uneven: float = 0.08) -> Dict[str, Any]:
    """Return how good the bots of each team are: much the same on average, but never the same bots."""
    level = dice.uniform(0.35, 0.85)
    return {side: {"level": round(min(0.95, max(0.15, level + dice.gauss(0.0, uneven))), 3), "spread": round(dice.uniform(0.1, 0.35), 3)}
            for side in ("red", "blue")}


def setup(dice: random.Random, seconds: float = 0.0, kind: str = "classic", arenas: Sequence[str] = (), drills: float = 0.0,
          moments: Optional[Collection] = None, drill: str = "") -> Setup:
    """Draw up a match. It is as long as is usual for its kind, unless ``seconds`` says otherwise.

    ``arenas`` leaves out all others, and ``drills`` is the share of matches that are one:
    from ``moments`` of other matches, if there are enough of them, or around a point if there are no ``moments`` at all.
    ``drill`` says which, or "mixed" for all of those where one team attacks.
    """
    k = KINDS[kind]
    k = replace(k, arenas={a: k.arenas[a] or 1 for a in arenas}) if arenas else k
    made = Setup(
        dice.choices(list(k.arenas), list(k.arenas.values()))[0], seed=dice.randrange(1, 2**31), seconds=seconds or k.seconds,
        per_team=dice.choice((4, 5, 5, 5, 6)), to_win=k.to_win, skill=skills(dice), pauses=k.pauses, hz=STEPS,
    )
    if not drills or dice.random() >= drills:
        return made
    if drill == "mixed":
        drill = dice.choices(list(MIXED), list(MIXED.values()))[0]
    if drill in TIMES:
        return replace(made, drill=drill, to_win=TO_WIN)
    if moments is None:
        return replace(made, drill="point", to_win=TO_WIN)
    some = moments.draw(dice, made.arena, made.per_team)
    return replace(made, drill="real", moments=some, to_win=TO_WIN) if some else made
