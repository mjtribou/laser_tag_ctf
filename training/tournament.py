"""Everyone plays everyone, on any arenas. Nobody learns anything.

    python -m training.tournament Hammer Spider configs/commanders/Viper.npz --arenas frontier canyon
    python -m training.tournament scripted learned --arenas held-back --each 4
    python -m training.tournament scripted training/runs/first --name check

Every pairing plays each match twice, with sides and skills swapped, so that
neither the arena nor the better bots decide it. A run stands for its latest commanders.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import List

from game.commander.policy import learned
from game.commander.scripted import PERSONALITIES

from . import journal
from .plan import ARENAS, HELD_BACK, setup
from .ratings import print_ratings, rate, table
from .rollout import Crew, Game, Player


def players(names: List[str], warmth: float = 1.0) -> List[Player]:
    out: List[Player] = []
    for name in names:
        path = Path(name)
        if name == "scripted":
            out += [Player(n) for n in PERSONALITIES]
        elif name == "learned":
            out += [Player(n, str(p), warmth=warmth) for n, p in learned().items()]
        elif name.endswith(".npz"):
            out.append(Player(path.stem, str(path.resolve()), warmth=warmth))
        elif (path / "league.json").exists():
            out += [Player(x["name"], x["file"], warmth=warmth) for x in json.loads((path / "league.json").read_text())["learners"]]
        else:
            out.append(Player(next((n for n in PERSONALITIES if n.lower() == name.lower()), name)))
    return list({p.name: p for p in out}.values())


def schedule(who: List[Player], arenas: List[str], each: int, seconds: float, seed: int, only_mixed: bool = False) -> List[Game]:
    """Return the matches. ``only_mixed`` leaves out those between two scripted commanders."""
    dice, games = random.Random(seed), []
    for a, b in itertools.combinations(who, 2):
        if only_mixed and not (a.file or b.file):
            continue
        for arena in arenas:
            for _ in range(each):
                s = replace(setup(dice, seconds), arena=arena, per_team=5)
                games.append(Game(s, a, b))
                games.append(Game(replace(s, skill={"red": s.skill["blue"], "blue": s.skill["red"]}), b, a))
    return games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", help="names, networks, runs, 'scripted' or 'learned'")
    parser.add_argument("--arenas", nargs="+", default=["trained"], help="names, 'trained', 'held-back' or 'all'")
    parser.add_argument("--each", type=int, default=1, help="pairs of matches for every pairing on every arena")
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--warmth", type=float, default=1.0, help="of learned commanders: lower is less varied")
    parser.add_argument("--mixed", action="store_true", help="skip matches between two scripted commanders")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--name", default="tournament", help="where to write it down: training/runs/NAME")
    args = parser.parse_args()
    groups = {"trained": list(ARENAS), "held-back": list(HELD_BACK), "all": [*ARENAS, *HELD_BACK]}
    arenas = [x for a in args.arenas for x in groups.get(a, [a])]
    who = players(args.players, args.warmth)
    games = schedule(who, arenas, args.each, args.seconds, args.seed, args.mixed)
    print(f"{len(games)} matches between {len(who)} commanders", flush=True)
    entries, file = [], journal.RUNS / args.name / "matches.jsonl"
    with Crew(args.workers) as crew:
        for played in crew.play(games):
            entries.append(journal.match_entry(played, stage="tournament"))
            journal.add(file, entries[-1])
    results = journal.results(entries)
    print(print_ratings(rate(results, PERSONALITIES)))
    scores = table(results)
    ranked = sorted(scores, key=lambda n: -sum(s for s, _ in scores[n].values()) / len(scores[n]))
    print("\nScore of each row against each column, in %")
    print(" " * 14 + "".join(f"{n[:8]:>9}" for n in ranked))
    for a in ranked:
        print(f"{a:<14}" + "".join(f"{100 * scores[a][b][0]:>9.0f}" if b in scores[a] else f"{'':>9}" for b in ranked))


if __name__ == "__main__":
    main()
