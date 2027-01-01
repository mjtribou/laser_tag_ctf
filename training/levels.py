"""Finds out how strong each level of robots is, by letting levels play each other.

    python -m training.levels --rounds 120 --workers 12

Teams are all of one level, and take turns to attack. Every level meets the one
above it and the one after that. Ratings are such that they explain who won the
rounds as well as possible, together with how much easier attackers have it.
How often robots of a level put those of another out is written down, too, as
that says something about a player much sooner than whole rounds do.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from game.constants import TEAM_RED
from game.ladder.levels import FILE, SCALE, SKILLS, SPREAD
from training.match import Match, Setup

TOWNS = ("saltmarket", "terraces", "quayside")
MIDDLE = 7  # the level that is given a rating of 1500, about as good as robots were before there were levels
SECONDS = 150.0  # of a match
LOOSE = 1000.0  # how far apart ratings may be without good reason
CURVE = 3  # the power of skill up to which ratings follow it


def play(job: Tuple[int, int, int]) -> Dict[str, Any]:
    """Let level ``a`` attack level ``b``. Returns the rounds and the duels that each won."""
    a, b, seed = job
    match = Match(Setup(
        random.Random(seed).choice(TOWNS), "learned", "learned", seed=seed, seconds=SECONDS, to_win=99, pauses=False, reflexes={"red": "learned", "blue": "learned"},
        skill={side: {"level": SKILLS[level - 1], "spread": SPREAD} for side, level in (("red", a), ("blue", b))},
    ))
    rounds, phase = [0, 0], [""]

    def look() -> None:
        mode = match.server.game_mode
        if mode.phase == "over" and phase[0] != "over" and mode.result["team"] is not None:
            rounds[0 if mode.result["team"] == TEAM_RED else 1] += 1
        phase[0] = mode.phase

    result = match.run(look)
    return {"a": a, "b": b, "rounds": rounds, "tags": list(result.tags)}


def fit(games: Sequence[Tuple[int, int, int, int]], skills: Sequence[float], middle: int, side: bool = True) -> Tuple[List[float], float, List[float]]:
    """Return ratings, how much easier the first of two has it, and how unsure each rating is.

    ``games`` has two levels from 1, and how often the first and the second won.
    Ratings lie on a smooth curve over ``skills``. Each level by itself would
    take many more matches: chance alone once made one step three times another.
    """
    levels, x = len(skills), np.asarray(skills, float) - skills[middle - 1]
    shape = np.zeros((levels + 1, CURVE + 1))
    shape[:levels, :CURVE] = x[:, None] ** np.arange(1, CURVE + 1)
    shape[levels, CURVE] = 1.0
    rows, wins, times = np.zeros((len(games), levels + 1)), np.zeros(len(games)), np.zeros(len(games))
    for i, (a, b, won, lost) in enumerate(games):
        rows[i, a - 1] += 1.0
        rows[i, b - 1] -= 1.0
        rows[i, levels] = float(side)
        wins[i], times[i] = won, won + lost
    rows = rows @ shape
    at, loose = np.zeros(shape.shape[1]), np.full(shape.shape[1], (SCALE / LOOSE) ** 2)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-rows @ at))
        curve = (rows * (times * p * (1 - p))[:, None]).T @ rows + np.diag(loose)
        step = np.linalg.solve(curve, rows.T @ (wins - times * p) - loose * at)
        at += np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-9:
            break
    against = shape[:levels]
    unsure = np.sqrt(np.maximum(0.0, np.diag(against @ np.linalg.inv(curve) @ against.T)))
    return [float(v) for v in against @ at * SCALE], float(at[CURVE] * SCALE), [float(v) for v in unsure * SCALE]


def totals(played: Iterable[Dict[str, Any]], what: str) -> List[Tuple[int, int, int, int]]:
    sums: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
    for r in played:
        for i in range(2):
            sums[r["a"], r["b"]][i] += r[what][i]
    return [(a, b, won, lost) for (a, b), (won, lost) in sorted(sums.items())]


def summary(played: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Return what to write down about these matches."""
    rounds, duels = totals(played, "rounds"), totals(played, "tags")
    ratings, ease, unsure = fit(rounds, SKILLS, MIDDLE)
    # A duel is less one-sided than a round, by the same factor everywhere.
    in_duels, _, _ = fit(duels, SKILLS, MIDDLE)
    share = float(np.dot(ratings, in_duels) / max(1e-9, np.dot(ratings, ratings)))
    # Someone better never has a lower rating.
    for i in range(1, len(ratings)):
        ratings[i] = max(ratings[i], ratings[i - 1])
    return {
        "about": "Written by python -m training.levels. ratings: of levels 1 to 10, 200 more wins 76% of rounds. unsure: give or take. attackers: how much easier they have it. duels: what a difference counts for when two robots meet, as a share.",
        "ratings": [round(1500.0 + r) for r in ratings], "unsure": [round(u) for u in unsure], "attackers": round(ease), "duels": round(share, 3),
        "rounds": sum(w + l for _, _, w, l in rounds),
    }


def jobs(rounds: int, seed: int) -> List[Tuple[int, int, int]]:
    """Return which matches to play for about so many rounds of each level against the next."""
    pairs = [(a, a + d) for d in (1, 2) for a in range(1, len(SKILLS) + 1 - d)]
    each = max(1, math.ceil(rounds / 5 / 2))  # a match is about 5 rounds, and both attack
    dice = random.Random(seed)
    return [(x, y, dice.randrange(1, 2**31)) for _ in range(each) for a, b in pairs for x, y in ((a, b), (b, a))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--try-out", action="store_true", help="only show what it found")
    args = parser.parse_args()
    todo, played = jobs(args.rounds, args.seed), []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(play, todo), 1):
            played.append(r)
            if i % 20 == 0:
                print(f"{i} of {len(todo)} matches", flush=True)
    found = summary(played)
    for a, b, won, lost in totals(played, "rounds"):
        print(f"level {a:2} attacks {b:2}: wins {won:3} of {won + lost}")
    print(json.dumps(found, indent=1))
    if not args.try_out:
        FILE.write_text(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
