"""Teach a network to play like the scripted commanders, as a start for the league.

    python -m training.imitate --out training/runs/start.npz --matches 600

For the kind "assault school" it makes two, in a folder: attack.npz and
defend.npz, for training.league --kind assault --start. They learn from the
rounds that were won, and are given a map and plans.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from game.commander.desk import PARTS
from game.commander.policy import save
from game.constants import TEAM_BLUE, TEAM_RED

from .learn import imitate
from .net import Net
from .plan import KINDS, setup
from .crew import Crew
from .rollout import Game, Player, Trace, pack
from .upgrade import for_side


def won(trace: Trace) -> np.ndarray:
    """Return 1 for every decision of a round that was won."""
    last = {}
    for number, reward in zip(trace.rounds, trace.rewards):
        last[number] = last.get(number, 0.0) + reward
    # What a round is worth when it begins is close to nothing, so all that came after adds up to how it ended.
    return np.array([last[number] > 0.5 for number in trace.rounds], np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=600)
    parser.add_argument("--seconds", type=float, default=120.0, help="length of the matches")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kind", choices=KINDS, default="classic", help="of game")
    args = parser.parse_args()

    dice, names = random.Random(args.seed), list(KINDS[args.kind].scripted)
    torch.manual_seed(args.seed)
    games = [Game(setup(dice, args.seconds, args.kind), *(Player(n) for n in dice.sample(names, 2)), keep=(TEAM_RED, TEAM_BLUE)) for _ in range(args.matches)]
    traces, start = {TEAM_RED: [], TEAM_BLUE: []}, time.time()
    with Crew(args.workers, kind=args.kind) as crew:
        for i, played in enumerate(crew.play(games), 1):
            for team, trace in played.traces.items():
                traces[team].append(trace)
            if i % 50 == 0:
                print(f"{i} matches, {i / (time.time() - start) * 60:.0f} a minute", flush=True)
    if not KINDS[args.kind].sides:
        school([t for some in traces.values() for t in some], args)
    else:
        for team, part in PARTS.items():
            print(f"to {part}:", flush=True)
            school(traces[team], args, part)


def school(traces: List[Trace], args: argparse.Namespace, part: str = "") -> None:
    split = max(1, len(traces) // 10)
    data, unseen = pack(traces[split:]), pack(traces[:split])
    if part:
        for some, of in ((data, traces[split:]), (unseen, traces[:split])):
            some["copy"] = np.concatenate([won(t) for t in of])
    print(f"{len(data['whole'])} decisions to learn from", flush=True)
    layout = KINDS[args.kind].layout
    net = Net(layout)
    optimiser = torch.optim.Adam(net.parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.rounds)
    for i in range(args.rounds):
        log = imitate(net, optimiser, data)
        check = imitate(net, optimiser, unseen, train=False)
        plan.step()
        print(f"round {i + 1}: {log}, on unseen matches {check}", flush=True)
    weights, out = net.weights(), args.out
    if part:
        layout = KINDS["assault"].layout
        weights, out = for_side(weights, part, layout), out / f"{part}.npz"
    save(out, weights, {"name": "Student", "about": "Plays like the scripted commanders"}, layout)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
