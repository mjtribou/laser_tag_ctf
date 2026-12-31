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
from game.constants import TEAM_BLUE, TEAM_RED

from . import journal
from .plan import KINDS, setup
from .ratings import print_ratings, rate, table
from .crew import Crew
from .rewards import ASSAULT_STYLES
from .rollout import Game, Player


def players(names: List[str], warmth: float = 1.0, kind: str = "classic") -> List[Player]:
    scripted = KINDS[kind].scripted
    out: List[Player] = []
    for name in names:
        path = Path(name)
        if name == "scripted":
            out += [Player(n) for n in scripted]
        elif name == "learned":
            files = {**learned(side="attack"), **learned(side="defend")} if KINDS[kind].sides else learned(kind != "classic")
            out += [Player(n, str(p), warmth=warmth) for n, p in files.items()]
        elif name.endswith(".npz"):
            out.append(Player(path.stem, str(path.resolve()), warmth=warmth))
        elif (path / "league.json").exists():
            out += [Player(x["name"], x["file"], warmth=warmth) for x in json.loads((path / "league.json").read_text())["learners"]]
        else:
            out.append(Player(next((n for n in scripted if n.lower() == name.lower()), name)))
    return list({p.name: p for p in out}.values())


def can(player: Player, team: int) -> bool:
    """Return whether a player can be on a team, where one attacks and the other defends."""
    style = ASSAULT_STYLES.get(player.name.partition("-")[0])
    return not player.file or style is None or style.side == team


def schedule(who: List[Player], arenas: List[str], each: int, seconds: float, seed: int, only_mixed: bool = False, kind: str = "classic") -> List[Game]:
    """Return the matches. ``only_mixed`` leaves out those between two scripted commanders."""
    dice, games = random.Random(seed), []
    if KINDS[kind].sides:
        for a, b in itertools.product(who, who):
            if can(a, TEAM_RED) and can(b, TEAM_BLUE) and (a.file or b.file or not only_mixed):
                games += [Game(replace(setup(dice, seconds, kind), arena=arena, per_team=5), a, b) for arena in arenas for _ in range(2 * each)]
        return games
    for a, b in itertools.combinations(who, 2):
        if only_mixed and not (a.file or b.file):
            continue
        for arena in arenas:
            for _ in range(each):
                s = replace(setup(dice, seconds, kind), arena=arena, per_team=5)
                games.append(Game(s, a, b))
                games.append(Game(replace(s, skill={"red": s.skill["blue"], "blue": s.skill["red"]}), b, a))
    return games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", help="names, networks, runs, 'scripted' or 'learned'")
    parser.add_argument("--arenas", nargs="+", default=["trained"], help="names, 'trained', 'held-back' or 'all'")
    parser.add_argument("--each", type=int, default=1, help="pairs of matches for every pairing on every arena")
    parser.add_argument("--seconds", type=float, default=0.0, help="length of a match, if not the usual")
    parser.add_argument("--warmth", type=float, default=1.0, help="of learned commanders: lower is less varied")
    parser.add_argument("--mixed", action="store_true", help="skip matches between two scripted commanders")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--name", default="tournament", help="where to write it down: training/runs/NAME")
    parser.add_argument("--kind", choices=KINDS, default="classic", help="of game")
    args = parser.parse_args()
    kind = KINDS[args.kind]
    groups = {"trained": list(kind.arenas), "held-back": list(kind.held_back), "all": [*kind.arenas, *kind.held_back]}
    arenas = [x for a in args.arenas for x in groups.get(a, [a])]
    who = players(args.players, args.warmth, args.kind)
    games = schedule(who, arenas, args.each, args.seconds, args.seed, args.mixed, args.kind)
    print(f"{len(games)} matches between {len(who)} commanders", flush=True)
    entries, file = [], journal.RUNS / args.name / "matches.jsonl"
    with Crew(args.workers, kind=args.kind) as crew:
        for played in crew.play(games):
            entries.append(journal.match_entry(played, stage="tournament"))
            journal.add(file, entries[-1])
    results = journal.results(journal.sided(entries) if kind.sides else entries)
    print(print_ratings(rate(results, [f"{n} {does}" for n in kind.scripted for does in journal.DOES.values()] if kind.sides else kind.scripted)))
    scores = table(results)
    ranked = sorted(scores, key=lambda n: -sum(s for s, _ in scores[n].values()) / len(scores[n]))
    print("\nScore of each row against each column, in %")
    print(" " * 14 + "".join(f"{n[:8]:>9}" for n in ranked))
    for a in ranked:
        print(f"{a:<14}" + "".join(f"{100 * scores[a][b][0]:>9.0f}" if b in scores[a] else f"{'':>9}" for b in ranked))


if __name__ == "__main__":
    main()
