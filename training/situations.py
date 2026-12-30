"""What the agent for fights would do in the same moments, whatever it has learned: for the page about a run.

    python -m training.situations training/runs/first/moments_of_fights.npz    # collect them, once

They are from matches in which robots do as the plain rules say. So a change is
one of mind, and not of what robots get into.
"""
from __future__ import annotations

import argparse
import multiprocessing
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from game.duel import IN_VIEW, LAYERS, SAME, WHOM, Fight, Move, Trigger, Weights, run

FILE = "moments_of_fights.npz"  # in the folder of the run
A_MATCH = 100  # of them
HEALTH, OURS, THEIRS = 9, 26, 27  # columns of what a robot knows of itself
AWAY, FACES = 2, 11  # and of an enemy

# Each is a test of the robot's own numbers and of the enemies that it has in view
SITUATIONS: Dict[str, Callable[[np.ndarray, np.ndarray], bool]] = {
    "Any fight": lambda me, seen: True,
    "One hit from being out": lambda me, seen: me[HEALTH] < 0.4,
    "Not noticed yet": lambda me, seen: len(seen) > 0 and seen[:, FACES].max() < 0.7,
    "Enemy within 8 m": lambda me, seen: len(seen) > 0 and seen[:, AWAY].min() * 30.0 < 8.0,
    "Several enemies in view": lambda me, seen: len(seen) > 1,
    "Enemy just out of view": lambda me, seen: len(seen) == 0,
    "Fewer of us left": lambda me, seen: me[OURS] < me[THEIRS] - 0.01,
}


def plain(usually: float = 3.0, goes_on: float = 3.0) -> Weights:
    """Return an agent that has learned nothing, with the leanings that training.duel_net begins with."""
    w = {f"{n}.{part}": np.zeros((out, into) if part == "weight" else (out,), np.float32) for n, (into, out) in LAYERS.items() for part in ("weight", "bias")}
    lean = np.zeros(SAME + 1, np.float32)
    lean[Move.USUAL], lean[SAME], w["trigger.bias"][Trigger.USUAL] = usually, goes_on, usually
    return {**w, "lean": lean, "whom": np.array([usually], np.float32)}


def _one(match_setup: Any) -> List[Fight]:
    from .match import Match

    w, found = plain(), []
    match = Match(replace(match_setup, duels={"red": w, "blue": w, "warmth": 0.0}))
    for team in match.server.duellists.values():
        team.note = lambda pid, fight, chosen, likely, value: found.append(fight) if len(fight.moves) > 1 and match.server.game_mode.phase == "live" else None
    match.run()
    return random.Random(match_setup.seed).sample(found, min(A_MATCH, len(found)))


def collect(file: Path, matches: int, workers: int, seed: int = 1) -> int:
    """Play matches between the scripted commanders, and keep some moments of each. Return how many there are."""
    from .fights import DUEL_SIZES
    from .plan import KINDS, setup

    dice, kind = random.Random(seed), KINDS["plans"]
    todo = [replace(setup(dice, 0.0, "plans"), red=dice.choice(list(kind.scripted)), blue=dice.choice(list(kind.scripted))) for _ in range(matches)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        fights = [f for some in pool.imap(_one, todo) for f in some]
    out = {"me": np.stack([f.me for f in fights])}
    for name, most in DUEL_SIZES.items():
        out[name] = np.zeros((len(fights), most, getattr(fights[0], name).shape[1]), np.float32)
        for i, f in enumerate(fights):
            rows = getattr(f, name)[:most]
            out[name][i, :len(rows)] = rows
    np.savez_compressed(file, **out)
    return len(fights)


def moments(file: Path) -> List[Fight]:
    with np.load(file, allow_pickle=False) as data:
        rows = {name: data[name] for name in Fight._fields}
    return [Fight(rows["me"][i], *(rows[name][i][rows[name][i][:, -1] > 0.5] for name in Fight._fields[1:])) for i in range(len(rows["me"]))]


def _shares(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max())
    return e / e.sum()


def tendencies(w: Mapping[str, np.ndarray], fights: Sequence[Fight]) -> Dict[str, Dict[str, Tuple[float, int]]]:
    """Return how likely each choice is in each situation, among the moments in which there is that choice, and how many those are."""
    found: Dict[str, Dict[str, List[float]]] = {name: {} for name in SITUATIONS}
    for f in fights:
        scores, targets, triggers, _ = run(w, f)
        there = np.flatnonzero(f.foes[:, IN_VIEW] > 0.5)
        moves, says = _shares(scores), {}
        for kind in Move:
            rows = f.moves[:, int(kind)] > 0.5
            if rows.any():
                says[kind.name.lower()] = float(moves[rows].sum())
        if len(there):
            aims = _shares(targets[there])
            says["held"] = float(sum(a * _shares(triggers[i])[Trigger.HOLD] for a, i in zip(aims, there)))
            if len(there) > 1:
                says["others"] = float(aims[f.foes[there, WHOM] < 0.5].sum())
        for name, fits in SITUATIONS.items():
            if fits(f.me, f.foes[there]):
                for what, share in says.items():
                    found[name].setdefault(what, []).append(share)
    return {name: {what: (round(float(np.mean(v)), 4), len(v)) for what, v in row.items()} for name, row in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--matches", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(collect(args.file, args.matches, args.workers), "moments")


if __name__ == "__main__":
    main()
