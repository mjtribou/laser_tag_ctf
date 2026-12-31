"""What bots are called: a name from the catalogue in configs/bot_names.json."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Collection, List

from common.door import clean_name
from game.constants import TEAM_RED


def read_names(path: Any) -> List[str]:
    """Return the names in a catalogue, each once. Without one, bots only have numbers."""
    if not path:
        return []
    try:
        names = json.loads(Path(str(path)).read_text(encoding="utf-8"))
        return list(dict.fromkeys(clean_name(n) for n in names if isinstance(n, str) and n.strip()))
    except (OSError, ValueError, TypeError) as exc:
        print(f"[bots] no names from {path}: {exc}")
        return []


class BotNames:
    def __init__(self, path: Any) -> None:
        self._names = read_names(path)
        self._dice = random.Random()  # its own, so that the same seed still gives the same match

    def pick(self, team: int, taken: Collection[str]) -> str:
        """Return a name that nobody has, or a number once all are taken."""
        used = {name.casefold() for name in taken}
        free = [name for name in self._names if name.casefold() not in used]
        if free:
            return self._dice.choice(free)
        prefix, number = "BotR" if team == TEAM_RED else "BotB", 1
        while f"{prefix}{number}".casefold() in used:
            number += 1
        return f"{prefix}{number}"
