"""Make a page about a run: ratings, progress, who beats whom, and how everyone plays.

    python -m training.report first --out replays/training.html

It is one file, and can be made while the run is going on.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.scripted import PERSONALITIES

from . import journal
from .ratings import rate, table
from .rewards import HABITS, ROUND_STYLES, STYLES

RECENT = 3000  # matches that count for ratings and for who beats whom


def collect(folder: Path, recent: int = RECENT) -> Dict[str, Any]:
    matches = list(journal.read(folder / "matches.jsonl"))
    updates = list(journal.read(folder / "updates.jsonl"))
    late = matches[-recent:]
    names = {e[side]["name"] for e in late for side in ("red", "blue")}
    rounds = len(names & set(POINT_PERSONALITIES)) > len(names & set(PERSONALITIES))
    scripted, likes = (POINT_PERSONALITIES, ROUND_STYLES) if rounds else (PERSONALITIES, STYLES)
    ratings = rate(journal.results(late), scripted)
    scores = table(journal.results(late))
    habits: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for e in late:
        for i, side in enumerate(("red", "blue")):
            habits[e[side]["name"]].append(e["habits"][i])
    arenas: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for e in late:
        score = journal.score_of(e)
        for side, other, mine in (("red", "blue", score), ("blue", "red", 1 - score)):
            if e[side].get("file") and not e[other].get("file"):
                arenas[e[side]["name"]][e["arena"]].append(mine)
    kinds = {n: "scripted" if n in scripted else "learner" if n in likes else "past" for n in ratings}
    ranked = sorted(ratings, key=lambda n: -ratings[n].rating)
    lines: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for u in updates:
        lines[u["learner"]].append({k: u.get(k) for k in ("hours", "update", "scripted", "last_copy", "reward", "style", "openness", "change", "explained")})
    return {
        "name": folder.name, "made": time.strftime("%d %B %Y, %H:%M"), "matches": len(matches), "recent": len(late),
        "rounds": max((u["round"] for u in updates), default=0), "hours": max((u["hours"] for u in updates), default=0.0),
        "decisions": sum(sum(e["decisions"]) for e in matches),
        "ratings": [{"name": n, "kind": kinds[n], "rating": ratings[n].rating, "unsure": ratings[n].unsure, "matches": ratings[n].matches} for n in ranked],
        "scores": {a: {b: [round(s, 3), n] for b, (s, n) in row.items()} for a, row in scores.items()},
        "habits": {n: {h: round(float(np.mean([x.get(h, 0.0) for x in rows])), 3) for h in HABITS} for n, rows in habits.items()},
        "arenas": {n: {a: [round(float(np.mean(v)), 3), len(v)] for a, v in row.items()} for n, row in arenas.items()},
        "lines": lines, "styles": {s.name: s.about for s in likes.values()},
        "captures": round(float(np.mean([sum(e["captures"]) for e in late])), 2) if late else 0,
    }


def write(folder: Path, out: Path, recent: int = RECENT) -> Path:
    page = (Path(__file__).with_name("report.html")).read_text(encoding="utf-8")
    data = json.dumps(collect(folder, recent), separators=(",", ":")).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("/*DATA*/null", data), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recent", type=int, default=RECENT, help="matches that count for ratings")
    args = parser.parse_args()
    folder = journal.RUNS / args.run
    print(write(folder, args.out or folder / "report.html", args.recent))


if __name__ == "__main__":
    main()
