"""Works out the ways to the places in each town that robots go to a lot: all the spots that commanders know, and where they went in some matches.

    python -m tools.make_routes    # for all towns
    python -m tools.make_routes saltmarket

Make them anew after changing a town, or how robots move. Until then the robots search for each route, which works as well but takes longer.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from game import route_book
from game.route_book import Cell
from training.match import Match, Setup
from training.plan import KINDS
from training.rollout import Game, Player, play

PLACES = 600  # that there are signs to in each town
COMMANDERS = Path(__file__).resolve().parent.parent / "configs" / "commanders"
_KNOWN = {}


def _nav(arena: str):
    if arena not in _KNOWN:
        match = Match(Setup(arena, seed=1, seconds=60.0, per_team=1))
        _KNOWN[arena] = match.server.nav, [*map(tuple, match.server.commander_desk.ground.spots.places.astype(float)), *match.server.mapdata.places()]
    return _KNOWN[arena]


def _asked(job: Tuple[str, int]) -> Dict[Cell, int]:
    """Return where robots went in one match."""
    arena, seed = job
    nav, _ = _nav(arena)
    nav.asked = {}
    dice = random.Random(seed)
    sides = [dice.choice(sorted((COMMANDERS / side).glob("*.npz"))) for side in ("attack", "defend")]
    play(Game(Setup(arena, seed=seed, seconds=180.0, to_win=4, pauses=False, hz=30), *(Player(f.stem, str(f), f.stem) for f in sides)))
    return nav.asked


def _signs(job: Tuple[str, List[Cell]]):
    arena, goals = job
    nav, _ = _nav(arena)
    return [(goal, nav.signs_to(goal)) for goal in goals]


def make(arena: str, pool: ProcessPoolExecutor, matches: int) -> Tuple[int, float, float]:
    """Write the book of a town. Return how many places it has, and what share of the searches are for those: in the matches they come from, and in others."""
    nav, places = _nav(arena)
    asked = list(pool.map(_asked, [(arena, seed) for seed in range(matches)]))
    often, later = sum(map(Counter, asked[matches // 4:]), Counter()), sum(map(Counter, asked[:matches // 4]), Counter())
    goals = {nav.nearest(p) for p in places}
    for cell, _ in often.most_common():
        if len(goals) >= PLACES:
            break
        goals.add(cell)
    ordered = sorted(goals)
    signs = {goal: rows for some in pool.map(_signs, [(arena, ordered[i:i + 8]) for i in range(0, len(ordered), 8)]) for goal, rows in some}
    route_book.write(route_book.FOLDER / f"{arena}.npz", nav, signs)
    return len(goals), *(sum(n for cell, n in some.items() if cell in goals) / max(1, sum(some.values())) for some in (often, later))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arenas", nargs="*", default=list(KINDS["assault"].arenas))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--matches", type=int, default=48, help="to see where robots go, in each town")
    args = parser.parse_args()
    for arena in args.arenas or KINDS["assault"].arenas:
        with ProcessPoolExecutor(args.workers) as pool:
            places, known, new = make(arena, pool, args.matches)
        size = (route_book.FOLDER / f"{arena}.npz").stat().st_size / 1e6
        print(f"{arena}: signs to {places} places, which {100 * known:.0f}% of searches were for, and {100 * new:.0f}% in matches that were not looked at before; {size:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
