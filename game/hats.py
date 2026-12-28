"""Which hat a player wears. The server only passes choices on; render/hats.py draws them."""
from __future__ import annotations

import zlib
from typing import Any, Dict, Optional, Tuple

HATS = ("ballcap", "top_hat", "headband", "helmet", "crown")
SKINS = ("classic", "stripes", "camo", "circuit")


def clean_choice(choice: Any) -> Optional[Dict[str, str]]:
    """Return the known parts of a hat choice from an untrusted client, or None."""
    if not isinstance(choice, dict):
        return None
    known = {key: choice.get(key) for key, names in (("type", HATS), ("skin", SKINS)) if choice.get(key) in names}
    return known or None


def choose_hat(name: str, cfg: Dict[str, Any], choice: Any = None) -> Tuple[str, str]:
    """Return the (hat, skin) a player wears.

    ``choice`` is what the player asked for. ``cfg["assignments"]`` can override
    it by player name on this computer. Anything unset, unknown or "any" is
    picked from the name, so everyone sees the same hat on a player.
    """
    spec = {**cfg.get("default", {}), **(clean_choice(choice) or {}), **cfg.get("assignments", {}).get(name, {})}
    pick = zlib.crc32(name.encode("utf-8"))
    hat, skin = spec.get("type"), spec.get("skin")
    return (
        hat if hat in HATS else HATS[pick % len(HATS)],
        skin if skin in SKINS else SKINS[(pick // len(HATS)) % len(SKINS)],
    )
