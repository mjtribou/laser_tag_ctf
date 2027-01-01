"""What the desktop client remembers for the next time, in a file that is not part of the game."""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional

STATE_FILE = os.path.join("configs", "client_state.json")


def load_state(path: str = STATE_FILE) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_state(path: str, state: Mapping[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(f"{path}.new", "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(f"{path}.new", path)  # all of it or nothing: the code of an account is in there
    except OSError as e:
        print(f"[settings] failed to save client state: {e}")


def recall(name: str, default: Any = None) -> Any:
    return load_state(STATE_FILE).get(name, default)


def remember(name: str, value: Any) -> None:
    """Remember something for the next time, or forget it if it is None."""
    state = load_state(STATE_FILE)
    state.pop(name, None)
    save_state(STATE_FILE, state if value is None else {**state, name: value})


class Choices:
    """What a player has set, on top of the settings that come with the game.

    Names are as in configs/client_settings.json, such as "controls.fov".
    """

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self._usual = settings
        self.made: Dict[str, Any] = {k: v for k, v in (recall("settings") or {}).items() if isinstance(k, str)}
        self.watchers: List[Callable[[str, Any], None]] = []  # told of every change

    def get(self, name: str, default: Any = None) -> Any:
        if name in self.made:
            return self.made[name]
        at: Any = self._usual
        for part in name.split("."):
            at = at.get(part) if isinstance(at, Mapping) else None
        return default if at is None else at

    def set(self, name: str, value: Any, keep: bool = True) -> None:
        """Change something. Without ``keep`` it is not written down yet, as while a slider moves."""
        self.made[name] = value
        if keep:
            remember("settings", self.made)
        for tell in self.watchers:
            tell(name, value)

    def settings(self) -> Dict[str, Any]:
        """Return the settings with everything that the player has set."""
        out = copy.deepcopy(dict(self._usual))
        for name, value in self.made.items():
            *path, last = name.split(".")
            at = out
            for part in path:
                if not isinstance(at.get(part), dict):
                    at[part] = {}
                at = at[part]
            at[last] = value
        return out
