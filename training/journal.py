"""What is written down about a run, one line of JSON for each match and each update.

matches.jsonl has all it takes to play a match again: python -m training.watch
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

from game.constants import TEAM_BLUE, TEAM_RED

from .match import Setup
from .rollout import Game, Played, Player

ROOT = Path(__file__).resolve().parents[1]
DOES = {"red": "attacks", "blue": "defends"}
RUNS = Path(__file__).resolve().parent / "runs"


def add(file: Path, entry: Dict[str, Any]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")


def whole(entries: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Leave out drills, which say little about who is the better commander."""
    return [e for e in entries if not e.get("drill")]


def read(file: Path) -> Iterator[Dict[str, Any]]:
    """Yield the entries. The last line may be half written, if the run is going on."""
    if not Path(file).exists():
        return
    with open(file, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _player(player: Player) -> Dict[str, Any]:
    """Return what sets a player apart from the usual."""
    usual = asdict(Player(""))
    return {k: v for k, v in asdict(player).items() if v != usual[k]}


def match_entry(played: Played, **more: Any) -> Dict[str, Any]:
    s, r = played.game.setup, played.result
    return {
        **more, "arena": s.arena, "seed": s.seed, "seconds": s.seconds, "per_team": s.per_team, "to_win": s.to_win, "skill": s.skill, **({} if s.pauses else {"pauses": False}), **({} if s.hz == 60 else {"hz": s.hz}), **({"drill": s.drill} if s.drill else {}), **({"moments": s.moments} if s.moments else {}),
        **({"reflexes": list(played.game.reflexes)} if any(played.game.reflexes) else {}), **({"sure": True} if played.game.sure else {}),
        "red": _player(played.game.red), "blue": _player(played.game.blue), "lasted": r.seconds, "captures": r.captures,
        "tags": r.tags, "pickups": r.pickups, "falls": r.falls,
        **({"arms": [dict(a) for a in r.arms], "gadgets": [dict(g) for g in r.gadgets], "duels": dict(r.duels), "ranges": r.ranges} if any(r.arms) else {}),
        "habits": [played.habits[TEAM_RED], played.habits[TEAM_BLUE]], "decisions": [played.decisions[TEAM_RED], played.decisions[TEAM_BLUE]],
    }


def game_of(entry: Dict[str, Any]) -> Game:
    """Return the game that a line of matches.jsonl is about, to play it again."""
    setup = Setup(entry["arena"], seed=entry["seed"], seconds=entry["seconds"], per_team=entry["per_team"], to_win=entry["to_win"], skill=entry["skill"],
                  pauses=entry.get("pauses", True), hz=entry.get("hz", 60), drill=entry.get("drill", ""), moments=tuple(entry.get("moments", ())))
    return Game(setup, Player(**entry["red"]), Player(**entry["blue"]), reflexes=tuple(entry.get("reflexes", ("", ""))), sure=entry.get("sure", False))


def score_of(entry: Dict[str, Any]) -> float:
    """Return red's score: 1 for a win, a half for a draw."""
    red, blue = entry["captures"]
    return 0.5 if red == blue else float(red > blue)


def sided(entries: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Call scripted commanders by what they do where one team attacks and the other defends: that is as good as two different ones."""
    return [{**e, **{side: {**e[side], "name": f"{e[side]['name']} {does}"} for side, does in DOES.items() if not e[side].get("file")}} for e in entries]


def results(entries: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    return [(e["red"]["name"], e["blue"]["name"], score_of(e)) for e in entries]
