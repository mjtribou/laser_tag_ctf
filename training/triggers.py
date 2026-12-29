"""Measures what commanders react to, over many matches, for the replay page.

    python -m training.triggers training/runs/NAME --matches 240 --out replays/triggers_NAME.js

For everything that can happen, it asks the commander what it would have ordered
if that had not happened (see training/insight.py), and compares.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from game.commander.policy import load
from game.constants import TEAM_BLUE, TEAM_RED

from .crew import Crew
from .insight import AIMS, GROUPS, Insight
from .match import Match
from .plan import KINDS, setup
from .rollout import Player

ENOUGH = 25  # matches in which something has to have happened


def watch(job: Tuple[int, str, Player, Player]) -> List[Dict[str, Any]]:
    """Play a match, and return everything that was decided by learned commanders."""
    seed, kind, red, blue = job
    dice = random.Random(seed)
    made = setup(dice, kind=kind)
    sides = {TEAM_RED: red, TEAM_BLUE: blue}
    match = Match(type(made)(**{**vars(made), "red": red.commander(seed, True), "blue": blue.commander(seed + 1, True)}))
    minds, rows = {t: Insight() for t, p in sides.items() if p.file}, []

    def decided(s, commander, orders) -> None:
        if s.team not in minds:
            return
        d = minds[s.team].follow(s, commander, orders, {})
        if d.fresh or d.aims is None:
            return
        rows.append({
            "who": sides[s.team].name, "match": seed, "bots": len(d.situation.bots) and sum(m.alive for m in d.situation.bots), "changed": len(d.changed), "weights": d.weights,
            "facts": [(f.kind, f.weight, *(a.round(4).tolist() for a in (d.otherwise.get(f.group, d.aims), d.aims))) for f in d.facts],
        })

    match.server.commander_desk.watchers.append(decided)
    match.run()
    return rows


def _over_matches(values: List[Tuple[int, float]]) -> Tuple[float, float]:
    """Return the average and how unsure it is, taking each match as one thing: what happens within one goes together."""
    by = defaultdict(list)
    for match, v in values:
        by[match].append(v)
    sums, counts = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    mean = sums.sum() / counts.sum()
    n = len(by)
    return float(mean), float(np.sqrt(((sums - mean * counts) ** 2).sum() * n / max(1, n - 1)) / counts.sum())


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for who in sorted({r["who"] for r in rows}):
        mine = [r for r in rows if r["who"] == who]
        by = defaultdict(list)
        for r in mine:
            for kind, weight, without, with_ in r["facts"]:
                by[kind].append((r["match"], weight, np.array(without), np.array(with_)))
        events = []
        for kind, seen in by.items():
            if len({m for m, *_ in seen}) < ENOUGH:
                continue
            mean, unsure = _over_matches([(m, w) for m, w, *_ in seen])
            shift = []
            for i, aim in enumerate(AIMS):
                more, give = _over_matches([(m, b[i] - a[i]) for m, _, a, b in seen])
                if abs(more) > max(0.03, 2 * give):
                    shift.append([aim, round(float(np.mean([a[i] for _, _, a, _ in seen])), 3), round(float(np.mean([b[i] for *_, b in seen])), 3)])
            shift.sort(key=lambda x: -abs(x[2] - x[1]))
            events.append({"kind": kind, "times": len(seen), "weight": round(mean, 3), "unsure": round(unsure, 3), "shift": shift[:3]})
        out[who] = {
            "decisions": len(mine), "matches": len({r["match"] for r in mine}),
            "changed": round(sum(r["changed"] for r in mine) / max(1, sum(r["bots"] for r in mine)), 3),
            "calm": round(sum(r["changed"] for r in mine if not r["facts"]) / max(1, sum(r["bots"] for r in mine if not r["facts"])), 3),
            "weights": {g: round(float(np.mean([r["weights"][g] for r in mine])), 3) for g in GROUPS},
            "events": sorted(events, key=lambda e: -e["weight"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="folder of a league")
    parser.add_argument("--matches", type=int, default=240)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = json.loads((args.run / "league.json").read_text())
    kind, version = KINDS[state["kind"]], 0
    players = []
    for x in state["learners"]:
        file = args.run / "weights" / Path(x["file"]).name
        version = load(file)[1]["version"]
        players.append(Player(x["name"], str(file)))
    dice, jobs = random.Random(1), []
    for i in range(args.matches):
        me = players[i % len(players)]
        you = dice.choice([p for p in players if p is not me]) if dice.random() < 0.6 else Player(dice.choice(list(kind.scripted)))
        jobs.append((1000 + 2 * i, state["kind"], *((me, you) if dice.random() < 0.5 else (you, me))))
    rows: List[Dict[str, Any]] = []
    with Crew(args.workers, kind=state["kind"]) as crew:
        for i, part in enumerate(crew.play(jobs, watch), 1):
            rows += part
            if i % 40 == 0:
                print(f"{i} matches, {len(rows)} decisions", flush=True)
    data = {"version": version, "round": state["round"], "matches": args.matches, "commanders": summary(rows)}
    args.out.write_text(f"commanderHabits({json.dumps(data, separators=(',', ':'))});\n", encoding="utf-8")
    print(json.dumps(data["commanders"], indent=1))


if __name__ == "__main__":
    from training.triggers import main as run  # under its own name, for the workers

    run()
