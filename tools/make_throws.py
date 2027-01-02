"""Works out how to throw a gadget from each spot of a town to each other one, and tries some of those throws out in the real game.

    python -m tools.make_throws                    # for all towns
    python -m tools.make_throws saltmarket --check 200

Make them anew after changing a town, or how far and how long gadgets fly. Takes a few minutes.
"""
from __future__ import annotations

import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple

import numpy as np

from game.gadgets import GADGETS, rules_for
from game.throw_book import FOLDER, NEAR_ENOUGH, Blocks, Book, adjust, book_for, find, mark_of, page
from game.throwing import RADIUS, Arm
from training.match import Match, Setup
from training.plan import KINDS


def _match(arena: str) -> Match:
    return Match(Setup(arena, seed=1, seconds=60.0, per_team=1))


def _ground(match: Match):
    return match.server.commander_desk.ground


_KNOWN = {}


def _rows(job: Tuple[str, float, List[int]]):
    arena, fuse, starts = job
    if arena not in _KNOWN:
        match = _match(arena)
        spots = _ground(match).spots
        _KNOWN[arena] = match.server.cfg["gameplay"], spots.places.astype(np.float64), Blocks(spots.nav.solid, spots.nav.cube)
    gameplay, places, blocks = _KNOWN[arena]
    arm = Arm({**gameplay, "grenade_fuse": fuse})
    return [(i, *page(*find(arm, blocks, places[i], places), arm.longest)) for i in starts]


def make(arena: str, pool: ProcessPoolExecutor) -> Book:
    match = _match(arena)
    gameplay, spots = match.server.cfg["gameplay"], _ground(match).spots
    fuses, n = sorted({round(Arm(rules_for(gameplay, g)).fuse, 2) for g in GADGETS}), len(spots.places)
    jobs = [(arena, fuse, list(range(k, min(n, k + 4)))) for fuse in fuses for k in range(0, n, 4)]
    pages = {f: (np.full((n, n), 255, np.uint8), np.zeros((n, n), np.uint8)) for f in fuses}
    for (_, fuse, _), rows in zip(jobs, pool.map(_rows, jobs)):
        for i, pitch, power in rows:
            pages[fuse][0][i], pages[fuse][1][i] = pitch, power
    return Book(mark_of(Blocks(spots.nav.solid, spots.nav.cube), spots.places), {g: round(Arm(rules_for(gameplay, g)).fuse, 2) for g in GADGETS}, pages)


def check(arena: str, count: int, seed: int = 1) -> List[Tuple[float, float]]:
    """Throw some in the real game, from up to half a metre beside a spot. Return how far off each was, and how far it went; -1 if the robot found that it does not work from there."""
    from tools.throw_trial import throw_it

    match, dice = _match(arena), random.Random(seed)
    spots = _ground(match).spots
    book = book_for(arena, spots.nav.solid, spots.nav.cube, spots.places)
    out = []
    while len(out) < count:
        gadget = dice.choice(GADGETS)
        arm = Arm(rules_for(match.server.cfg["gameplay"], gadget))
        i, j = dice.randrange(len(spots.places)), dice.randrange(len(spots.places))
        guess = book.throw(gadget, arm, i, j)
        if guess is None:
            continue
        x, y, z = (float(v) for v in spots.places[i])
        x, y = x + dice.uniform(-0.35, 0.35), y + dice.uniform(-0.35, 0.35)
        target = tuple(float(v) for v in spots.places[j])
        far = math.dist((x, y, z), target)
        found = adjust(arm, spots.nav.solid, spots.nav.cube, (x, y, z + 0.9), target, guess)
        out.append((-1.0 if found is None else math.dist(throw_it(match, (x, y, z), found, gadget), (*target[:2], target[2] + RADIUS)), far))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arenas", nargs="*", default=list(KINDS["assault"].arenas))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", type=int, default=100, metavar="THROWS", help="how many to try out in each town")
    parser.add_argument("--only-check", action="store_true", help="use the files that are there")
    args = parser.parse_args()
    for arena in args.arenas or KINDS["assault"].arenas:
        if not args.only_check:
            with ProcessPoolExecutor(args.workers) as pool:
                book = make(arena, pool)
            book.write(FOLDER / f"{arena}.npz")
            print(f"{arena}: " + ", ".join(f"fuse {f:g} s: {100 * (p != 255).mean():.0f}% of all pairs" for f, (p, _) in book.pages.items()), flush=True)
        if args.check:
            tried = check(arena, args.check)
            off = np.array([o for o, _ in tried if o >= 0.0])
            print(f"{arena}: of {len(tried)} throws, {100 * len(off) / len(tried):.0f}% worked from beside the spot; in the real game they ended {np.median(off):.2f} m off in the middle, "
                  f"{100 * (off <= NEAR_ENOUGH).mean():.0f}% within {NEAR_ENOUGH:g} m and {100 * (off <= 2 * NEAR_ENOUGH).mean():.0f}% within {2 * NEAR_ENOUGH:g} m", flush=True)


if __name__ == "__main__":
    main()
