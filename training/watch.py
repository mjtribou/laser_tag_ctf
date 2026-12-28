"""Turn matches from a run into replays, for the replay page.

    python -m training.watch first                       # the latest matches of the league
    python -m training.watch first --who Viper --won --count 3

The matches are played again, exactly as they went.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from tools import bot_replay

from . import journal
from .rollout import as_setup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--who", help="only matches with this commander")
    parser.add_argument("--versus", help="and this one")
    parser.add_argument("--arena")
    parser.add_argument("--won", action="store_true", help="only matches that --who won")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--last", type=int, default=200, help="choose from this many of the latest that fit")
    parser.add_argument("--folder", type=Path, default=bot_replay.ROOT / "replays")
    args = parser.parse_args()

    def fits(e) -> bool:
        names = [e["red"]["name"], e["blue"]["name"]]
        if any(n and n not in names for n in (args.who, args.versus)) or (args.arena and e["arena"] != args.arena):
            return False
        return not args.won or journal.score_of(e) == (1.0 if names[0] == args.who else 0.0)

    entries = [e for e in journal.read(journal.RUNS / args.run / "matches.jsonl") if fits(e)][-args.last:]
    for e in random.sample(entries, min(args.count, len(entries))):
        names = f"{e['red']['name']}_v_{e['blue']['name']}"
        title = f"{e['arena']}: {e['red']['name']} v {e['blue']['name']}"
        replay = {**bot_replay.record(setup=as_setup(journal.game_of(e)), title=title), "kind": "league"}
        bot_replay.save(replay, args.folder, f"{args.run}_{e.get('round', 0)}_{names}_{e['arena']}", code=bot_replay._code_version())
        print(f"{title}, {e['captures'][0]} to {e['captures'][1]}")
    bot_replay.refresh(args.folder)


if __name__ == "__main__":
    main()
