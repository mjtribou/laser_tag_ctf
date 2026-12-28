"""Teach a network to play like the scripted commanders, as a start for the league.

    python -m training.imitate --out training/runs/start.npz --matches 600
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from game.commander.policy import save
from game.constants import TEAM_BLUE, TEAM_RED

from .learn import imitate
from .net import Net
from .plan import KINDS, setup
from .crew import Crew
from .rollout import Game, Player, pack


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
    traces, start = [], time.time()
    with Crew(args.workers, kind=args.kind) as crew:
        for i, played in enumerate(crew.play(games), 1):
            traces += played.traces.values()
            if i % 50 == 0:
                print(f"{i} matches, {i / (time.time() - start) * 60:.0f} a minute", flush=True)
    split = max(1, len(traces) // 10)
    data, unseen = pack(traces[split:]), pack(traces[:split])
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
    save(args.out, net.weights(), {"name": "Student", "about": "Plays like the scripted commanders"}, layout)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
