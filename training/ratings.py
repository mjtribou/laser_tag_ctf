"""How strong everyone is, from who beat whom, and how sure that is.

Every player gets a number such that the difference between two of them gives
the chance that one beats the other (Elo's scale: 200 more means 76%). All
matches count at once, so it does not matter in which order they were played.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, NamedTuple, Tuple

import numpy as np

SCALE = 400.0 / np.log(10.0)
LOOSE = 300.0  # how far apart players are thought to be before they have played


class Rating(NamedTuple):
    rating: float
    unsure: float  # give or take this much, two times out of three
    matches: int


def rate(results: Iterable[Tuple[str, str, float]], anchors: Iterable[str] = ()) -> Dict[str, Rating]:
    """Rate everyone from (a, b, score of a). The ``anchors``, or everyone, average 0."""
    results = [r for r in results if r[0] != r[1]]
    names = sorted({n for a, b, _ in results for n in (a, b)})
    if not names:
        return {}
    index = {n: i for i, n in enumerate(names)}
    n = len(names)
    games, points = np.zeros((n, n)), np.zeros((n, n))
    for a, b, score in results:
        i, j = index[a], index[b]
        games[i, j] += 1
        games[j, i] += 1
        points[i, j] += score
        points[j, i] += 1.0 - score
    at, prior = np.zeros(n), (SCALE / LOOSE) ** 2
    for _ in range(60):
        chance = 1.0 / (1.0 + np.exp(at[None, :] - at[:, None]))
        slope = (points - games * chance).sum(1) - prior * at
        weight = games * chance * (1.0 - chance)
        curve = np.diag(weight.sum(1) + prior) - weight
        step = np.linalg.solve(curve, slope)
        at += np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-8:
            break
    pinned = [index[a] for a in anchors if a in index] or list(range(n))
    # How sure each is, compared with the average of the anchors
    against = np.eye(n)
    against[:, pinned] -= 1.0 / len(pinned)
    spread = np.sqrt(np.maximum(0.0, np.diag(against @ np.linalg.inv(curve) @ against.T)))
    at = at - at[pinned].mean()
    return {name: Rating(round(float(at[i] * SCALE), 1), round(float(spread[i] * SCALE), 1), int(games[i].sum())) for name, i in index.items()}


def table(results: Iterable[Tuple[str, str, float]]) -> Dict[str, Dict[str, Tuple[float, int]]]:
    """Return who scores how much against whom, and over how many matches."""
    sums: Dict[str, Dict[str, list]] = {}
    for a, b, score in results:
        for me, you, mine in ((a, b, score), (b, a, 1.0 - score)):
            cell = sums.setdefault(me, {}).setdefault(you, [0.0, 0])
            cell[0] += mine
            cell[1] += 1
    return {a: {b: (total / n, n) for b, (total, n) in row.items()} for a, row in sums.items()}


def print_ratings(ratings: Mapping[str, Rating]) -> str:
    rows = sorted(ratings.items(), key=lambda r: -r[1].rating)
    return "\n".join(f"{name:<16}{r.rating:>7.0f} ± {r.unsure:<4.0f}{r.matches:>7} matches" for name, r in rows)
