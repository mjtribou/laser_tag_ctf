"""Does a commander make allowance for how good each of its bots is?

    python -m training.skill_use training/runs/first
    python -m training.skill_use learned --blind 40

First it is asked again about situations it has been in, with nothing changed
but how good one bot is: whatever it now orders differently is because of that.
With --blind it also plays a copy of itself that takes every bot for an average
one, on teams of very uneven bots, to see what knowing them is worth.
"""
from __future__ import annotations

import argparse
import random
from dataclasses import replace
from typing import Dict, List

import numpy as np

from game.commander.features import SKILL, SLICES, View
from game.commander.orders import DEPTHS, Job, Stance, depth_of
from game.commander.policy import Weights, load, run
from game.constants import TEAM_BLUE, TEAM_RED

from .plan import setup
from .crew import Crew
from .rollout import Game, Player
from .tournament import players

LOW, HIGH = 0.2, 0.9
SPREAD = 0.3  # of the bots' skills, about as wide as they come in training
WHAT = {"all of it": SKILL, **{name: slice(SKILL.start + i, SKILL.start + i + 1) for i, name in enumerate(("wits", "aim", "eyes"))}}


def orders_given(outputs: np.ndarray) -> Dict[str, float]:
    """Return how likely each kind of new order is, from the outputs for one bot."""
    def chances(head: str) -> np.ndarray:
        x = outputs[SLICES[head]]
        x = np.exp(x - x.max())
        return x / x.sum()

    job, places, stance = chances("job"), chances("place"), chances("stance")
    back = sum(p for i, p in enumerate(places) if depth_of(i) <= DEPTHS.index("our side"))
    go = job[Job.GO]
    return {"flag": job[Job.TAKE], "escort": job[Job.ESCORT], "hunt": job[Job.HUNT], "guard": go * back, "go ahead": go * (1 - back),
            **{s.name.lower(): stance[s] for s in Stance}}


def compare(weights: Weights, views: List[View], what: slice = SKILL) -> Dict[str, tuple]:
    """Return how likely each order is for a poor and for a good bot, all else being equal."""
    found: Dict[float, List[Dict[str, float]]] = {LOW: [], HIGH: []}
    for i, view in enumerate(views):
        bot = i % len(view.pids)
        for level, rows in found.items():
            mates = view.mates.copy()
            mates[bot, what] = level
            rows.append(orders_given(run(weights, replace(view, mates=mates))[0][bot]))
    return {k: tuple(float(np.mean([r[k] for r in rows])) for rows in found.values()) for k in found[LOW][0]}


def uneven(dice: random.Random):
    s = setup(dice)
    level = dice.uniform(0.45, 0.65)
    return replace(s, skill={side: {"level": level, "spread": SPREAD} for side in ("red", "blue")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", help="networks, runs or 'learned'")
    parser.add_argument("--matches", type=int, default=6, help="to take situations from, for each")
    parser.add_argument("--blind", type=int, default=0, help="pairs of matches against a copy that does not know its bots")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    who = [p for p in players(args.players) if p.file]
    dice = random.Random(args.seed)
    views: Dict[str, List[View]] = {p.name: [] for p in who}
    scores: Dict[str, List[float]] = {p.name: [] for p in who}
    with Crew(args.workers) as crew:
        for played in crew.play([Game(uneven(dice), p, p, keep=(TEAM_RED,)) for p in who for _ in range(args.matches)]):
            views[played.game.red.name] += [v for v in played.traces[TEAM_RED].views if len(v.pids) > 1]
        games = []
        for p in who:
            for _ in range(args.blind):
                s, blind = uneven(dice), replace(p, blind=True)
                games += [Game(s, p, blind), Game(s, blind, p)]
        for played in crew.play(games):
            scores[played.game.red.name].append(played.result.score(TEAM_BLUE if played.game.red.blind else TEAM_RED))
    for p in who:
        print(f"\n{p.name}: chance of each order for a poor bot ({LOW}) and a good one ({HIGH}), in % ({len(views[p.name])} situations)")
        weights, first = load(p.file)[0], True
        for name, what in WHAT.items():
            row = compare(weights, views[p.name], what)
            if first:
                print(" " * 10 + "".join(f"{k:>11}" for k in row))
                first = False
            print(f"{name:<10}" + "".join(f"{100 * a:>6.0f} →{100 * b:>3.0f}" for a, b in row.values()))
        if scores[p.name]:
            x = np.array(scores[p.name])
            print(f"Against a copy that does not know its bots: {100 * x.mean():.0f}% ± {100 * x.std() / len(x) ** 0.5:.0f} of {len(x)} matches")


if __name__ == "__main__":
    main()
