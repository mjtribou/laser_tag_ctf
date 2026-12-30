"""What the agent for robots would do in the same moments, whatever it has learned: for the page about a run.

    python -m training.situations training/runs/first/moments_of_robots.npz    # collect them, once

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

from game.reflexes import IN_VIEW, LISTS, WHOM, Look, Move, Pace, Scene, Trigger, blank, run

from .fights import SIZES, busy

FILE = "moments_of_robots.npz"  # in the folder of the run
A_MATCH = 40  # of each sort
MOVING, HEALTH, OURS, THEIRS = 9, 12, 29, 30  # columns of what a robot knows of itself
AWAY, FACES, FRESH, HEARD = 2, 11, 17, 19  # and of an enemy
Test = Callable[[np.ndarray, np.ndarray], bool]

# Each is a test of the robot's own numbers and of enemies: in a fight the ones in view, or else all that it knows of
FIGHTS: Dict[str, Test] = {
    "Any fight": lambda me, foes: True,
    "One hit from being out": lambda me, foes: me[HEALTH] < 0.4,
    "Not noticed yet": lambda me, foes: len(foes) > 0 and foes[:, FACES].max() < 0.7,
    "Enemy within 8 m": lambda me, foes: len(foes) > 0 and foes[:, AWAY].min() * 30.0 < 8.0,
    "Several enemies in view": lambda me, foes: len(foes) > 1,
    "Enemy just out of view": lambda me, foes: len(foes) == 0,
    "Fewer of us left": lambda me, foes: me[OURS] < me[THEIRS] - 0.01,
}
QUIET: Dict[str, Test] = {
    "Nobody in view": lambda me, foes: True,
    "On its way": lambda me, foes: me[MOVING] > 0.5,
    "Holding a place": lambda me, foes: me[MOVING] < 0.5,
    "An enemy seen lately": lambda me, foes: ((foes[:, HEARD] < 0.5) & (foes[:, FRESH] > 0.26)).any(),  # within two seconds
    "An enemy heard lately": lambda me, foes: ((foes[:, HEARD] > 0.5) & (foes[:, FRESH] > 0.26)).any(),
    "Fewer of us left": lambda me, foes: me[OURS] < me[THEIRS] - 0.01,
}


def _one(match_setup: Any) -> List[Scene]:
    from .match import Match

    w, found = blank(), {True: [], False: []}
    match = Match(replace(match_setup, reflexes={"red": w, "blue": w, "warmth": 0.0}))

    def note(pid: int, scene: Scene, *rest: Any) -> None:
        if match.server.game_mode.phase == "live" and (len(scene.moves) > 1 or len(scene.looks)):
            found[busy(scene)].append(scene)

    for team in match.server.reflexes.values():
        team.note = note
    match.run()
    dice = random.Random(match_setup.seed)
    return [s for some in found.values() for s in dice.sample(some, min(A_MATCH, len(some)))]


def collect(file: Path, matches: int, workers: int, seed: int = 1) -> int:
    """Play matches between the scripted commanders, and keep some moments of each. Return how many there are."""
    from .plan import KINDS, setup

    dice, kind = random.Random(seed), KINDS["plans"]
    todo = [replace(setup(dice, 0.0, "plans"), red=dice.choice(list(kind.scripted)), blue=dice.choice(list(kind.scripted))) for _ in range(matches)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        write(file, scenes := [s for some in pool.imap(_one, todo) for s in some])
    return len(scenes)


def write(file: Path, scenes: Sequence[Scene]) -> None:
    out = {"me": np.stack([s.me for s in scenes])}
    for name, most in SIZES.items():
        out[name] = np.zeros((len(scenes), most, getattr(scenes[0], name).shape[1]), np.float32)
        for i, s in enumerate(scenes):
            rows = getattr(s, name)[:most]
            out[name][i, :len(rows)] = rows
    np.savez_compressed(file, **out)


def moments(file: Path) -> List[Scene]:
    with np.load(file, allow_pickle=False) as data:
        rows = {name: data[name] for name in Scene._fields}
    return [Scene(rows["me"][i], *(rows[name][i][rows[name][i][:, -1] > 0.5] for name in Scene._fields[1:])) for i in range(len(rows["me"]))]


def _shares(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max())
    return e / e.sum()


def _by_kind(kinds: Any, rows: np.ndarray, shares: np.ndarray) -> Dict[str, float]:
    """Return how likely each kind is, of those that there are in a list."""
    return {kind.name.lower(): float(shares[there].sum()) for kind in kinds if (there := rows[:, int(kind)] > 0.5).any()}


def tendencies(w: Mapping[str, np.ndarray], scenes: Sequence[Scene]) -> Dict[str, Dict[str, Dict[str, Tuple[float, int]]]]:
    """Return how likely each choice is in each situation, among the moments in which there is that choice, and how many those are. In fights, and otherwise."""
    found: Dict[str, Dict[str, Dict[str, List[float]]]] = {"fights": {name: {} for name in FIGHTS}, "quiet": {name: {} for name in QUIET}}
    for s in scenes:
        scores, there = run(w, s), np.flatnonzero(s.foes[:, IN_VIEW] > 0.5)
        if busy(s):
            sort, tests, foes = "fights", FIGHTS, s.foes[there]
            says = _by_kind(Move, s.moves[:, :LISTS["move"]], _shares(scores.lists["move"])) if len(s.moves) > 1 else {}
            if len(there):
                aims = _shares(scores.lists["target"][there])
                says["held"] = float(sum(a * _shares(scores.triggers[i])[Trigger.HOLD] for a, i in zip(aims, there)))
                if len(there) > 1:
                    says["others"] = float(aims[s.foes[there, WHOM] < 0.5].sum())
        else:
            sort, tests, foes = "quiet", QUIET, s.foes
            says = _by_kind(Look, s.looks[:, :LISTS["look"]], _shares(scores.lists["look"]))
            if s.me[MOVING] > 0.5:
                says["walk"] = float(_shares(scores.plain["pace"])[Pace.WALK])
        for name, fits in tests.items():
            if fits(s.me, foes):
                for what, share in says.items():
                    found[sort][name].setdefault(what, []).append(share)
    return {sort: {name: {what: (round(float(np.mean(v)), 4), len(v)) for what, v in row.items()} for name, row in rows.items()} for sort, rows in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--matches", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(collect(args.file, args.matches, args.workers), "moments")


if __name__ == "__main__":
    main()
