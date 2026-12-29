"""Short exercises for commanders: rounds that begin in the middle of things.

In a whole round one win or loss has to answer for hundreds of orders, too many
to find out what makes a good place to stand. Here one team is about to bring a
flag to a point and the other is around it already, so the round is decided
within seconds by where everyone goes. The teams take turns. Winning and losing
are what they always are, and so is a draw when time runs out.
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, List

import numpy as np

from game.constants import TEAM_BLUE, TEAM_RED

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .match import Match

DRILLS = ("point",)
SECONDS = 30.0  # a round
TO_WIN = 99  # as many rounds as fit into the time
AROUND = 25.0  # metres to walk to the point, for those who defend it
APART = 14.0  # metres between them and the flag, at the least
STAND = 0.95  # from the floor to a robot's middle


def attackers(match: "Match") -> int:
    """Return which team has the flag at the start of this round."""
    return (TEAM_RED, TEAM_BLUE)[(match.server.game_mode.round + match.setup.seed) % 2]


def arrange(match: "Match") -> None:
    """Put everyone in their places while a round is getting ready."""
    server = match.server
    dice = random.Random(f"{match.setup.seed}/{server.game_mode.round}")  # its own, to leave those of the match alone
    ground, spots, end = server.commander_desk.ground, server.commander_desk.ground.spots, dice.randrange(2)
    ours, players = attackers(match), server.gs.players
    flag, point = spots.nearest(ground.flags[end]), spots.nearest(ground.points[end])
    apart = np.linalg.norm(spots.places - spots.places[flag], axis=1)
    near = [int(i) for i in np.flatnonzero((spots.walk[point] <= AROUND) & (apart >= APART) & (spots.walk[point] < spots.walk[flag]))]
    # The attackers are on their own side of the flag. Spots are as each team sees them, and red's side is where x is negative.
    behind = [int(i) for i in np.argsort(spots.walk[flag], kind="stable") if spots.places[i][0] <= 0.5]
    size = dice.randint(2, match.setup.per_team)
    for team in (TEAM_RED, TEAM_BLUE):
        mine: List[int] = sorted(pid for pid, p in players.items() if p.team == team)
        dice.shuffle(mine)
        count = min(len(mine), size if team == ours else max(2, size + dice.choice((-1, 0, 0, 1))))
        places = behind[:count] if team == ours else dice.sample(near, min(count, len(near)))
        for pid, spot in zip(mine, places):
            x, y, z = spots.stand(team, spot)
            server.move_player(pid, x, y, z + STAND)
        for pid in mine[len(places):]:
            server.sit_out(pid)
        if team == ours:
            key, taken = list(server.gs.flags.items())[end]
            carrier = players[mine[0]]
            taken.carried_by, taken.at_base, carrier.carrying_flag = carrier.pid, False, key
            taken.x, taken.y, taken.z = carrier.x, carrier.y, carrier.z
