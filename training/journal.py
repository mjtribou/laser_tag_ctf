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
        **more, "arena": s.arena, "seed": s.seed, "seconds": s.seconds, "per_team": s.per_team, "to_win": s.to_win, "skill": s.skill, **({} if s.pauses else {"pauses": False}), **({"drill": s.drill} if s.drill else {}), **({"moments": s.moments} if s.moments else {}),
        **({"fighters": list(played.game.fighters)} if any(played.game.fighters) else {}), **({"duels": list(played.game.duels)} if any(played.game.duels) else {}), **({"sure": True} if played.game.sure else {}),
        "red": _player(played.game.red), "blue": _player(played.game.blue), "lasted": r.seconds, "captures": r.captures,
        "tags": r.tags, "pickups": r.pickups, "falls": r.falls,
        "habits": [played.habits[TEAM_RED], played.habits[TEAM_BLUE]], "decisions": [played.decisions[TEAM_RED], played.decisions[TEAM_BLUE]],
    }


def game_of(entry: Dict[str, Any]) -> Game:
    """Return the game that a line of matches.jsonl is about, to play it again."""
    setup = Setup(entry["arena"], seed=entry["seed"], seconds=entry["seconds"], per_team=entry["per_team"], to_win=entry["to_win"], skill=entry["skill"],
                  pauses=entry.get("pauses", True), drill=entry.get("drill", ""), moments=tuple(entry.get("moments", ())))
    return Game(setup, Player(**entry["red"]), Player(**entry["blue"]), fighters=tuple(entry.get("fighters", ("", ""))), duels=tuple(entry.get("duels", ("", ""))), sure=entry.get("sure", False))


def score_of(entry: Dict[str, Any]) -> float:
    """Return red's score: 1 for a win, a half for a draw."""
    red, blue = entry["captures"]
    return 0.5 if red == blue else float(red > blue)


def results(entries: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    return [(e["red"]["name"], e["blue"]["name"], score_of(e)) for e in entries]
