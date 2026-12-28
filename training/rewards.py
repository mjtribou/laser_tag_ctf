"""What commanders are trained for: to win, and a little for doing it in their own style.

How well a team stands is a number that both teams see with opposite signs. The
reward for a decision is how much it changed by the next one, so it always adds
up to the final standing: nothing can be gained by going back and forth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

from game.commander.orders import Job, Lane, Order, Stance, depth_of
from game.commander.situation import Situation, main_flag
from game.constants import TEAM_RED

CAPTURE = 1.0
WIN = 1.0
CARRY = 0.15  # for having the flag...
HOMEWARD = 0.35  # ...and as much again as this once it is home
TAG = 0.02
FALL = 0.03


def flag_standing(match, team: int) -> float:
    """Return how good the flag's position is for a team, from the truth and not what it knows."""
    server = match.server
    flag = main_flag(server.gs.flags)
    holder = server.gs.players.get(flag.carried_by) if flag.carried_by is not None else None
    if holder is None:
        return 0.0
    ground = server.commander_desk.ground
    points = server.mapdata.capture_points
    if points:  # how near it is to one of them
        away = min(math.dist((flag.x, flag.y), p[:2]) for p in points)
        return (1.0 if holder.team == team else -1.0) * (CARRY + HOMEWARD * max(0.0, 1.0 - away / ground.half_width))
    along = ground.seen_by(holder.team, flag.x, flag.y, flag.z)[0]
    home = min(1.0, max(-1.0, -along / (0.5 * ground.length)))
    return (1.0 if holder.team == team else -1.0) * (CARRY + HOMEWARD * home)


def standing(match, team: int) -> float:
    us, them = (0, 1) if team == TEAM_RED else (1, 0)
    r = match.result
    total = CAPTURE * (r.captures[us] - r.captures[them]) + TAG * (r.tags[us] - r.tags[them]) - FALL * (r.falls[us] - r.falls[them])
    if not match.over:
        return total + flag_standing(match, team)
    return total + (0.0 if r.winner is None else WIN if r.winner == team else -WIN)


# ---------- Style ----------
# Each is a share from 0 to 1, noted at every decision.
HABITS = ("rush", "ambush", "together", "sides", "forward", "guard", "escort", "hunt", "steadfast")


def habits(s: Situation, orders: Mapping[int, Order]) -> Dict[str, float]:
    """Return how a team is playing at this moment."""
    n = max(1, len(orders))
    alive = [m.spot for m in s.mates if m.alive]
    pairs = [math.dist(a[:2], b[:2]) for i, a in enumerate(alive) for b in alive[i + 1:]]
    before = {m.pid: m.order for m in s.bots}

    def share(test) -> float:
        return sum(bool(test(o)) for o in orders.values()) / n

    return {
        "rush": share(lambda o: o.stance is Stance.RUSH),
        "ambush": share(lambda o: o.stance is Stance.AMBUSH),
        "together": max(0.0, 1.0 - sum(pairs) / len(pairs) / (0.3 * s.ground.length)) if pairs else 0.0,
        "sides": share(lambda o: o.lane is not Lane.CENTRE),
        "forward": sum(a[0] > 0 for a in alive) / max(1, len(alive)),
        "guard": share(lambda o: o.job is Job.GO and depth_of(o.place) <= 1),
        "escort": share(lambda o: o.job is Job.ESCORT),
        "hunt": share(lambda o: o.job is Job.HUNT),
        "steadfast": sum(orders[pid] == before.get(pid) for pid in orders) / n,
    }


@dataclass(frozen=True)
class Style:
    """What a commander likes. A match played entirely to its taste is worth ``most``, against 2 or so for winning."""

    name: str
    about: str
    likes: Mapping[str, float]
    most: float = 0.6
    plenty: float = 0.35  # as training.taste measures it: beyond this, only winning counts

    def reward(self, now: Mapping[str, float], share_of_match: float) -> float:
        total = sum(abs(v) for v in self.likes.values()) or 1.0
        return self.most * share_of_match * sum(like * now[habit] for habit, like in self.likes.items()) / total


STYLES: Dict[str, Style] = {s.name: s for s in (
    Style("Viper", "Strikes fast and deep, and never sits still", {"rush": 1.0, "forward": 1.0, "guard": -0.5}, plenty=0.4),
    Style("Mantis", "Waits in the dark until you are too close", {"ambush": 1.0, "guard": 0.5, "rush": -0.5}),
    Style("Phalanx", "One team, one block, one direction", {"together": 1.0, "escort": 0.5, "steadfast": 0.3}, plenty=0.6),
    Style("Mirage", "Never where you are looking", {"sides": 1.0, "together": -0.7, "hunt": 0.3}, plenty=0.27),
)}
PLAIN: Optional[Style] = None
