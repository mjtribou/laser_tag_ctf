"""How a player's robot looks: the hat, and colours for the blaster and a few small areas. The rest has the team's colour.

The server only passes choices on; render/hats.py and render/robot_skin.py draw them. The Android app has the same in Hats.kt.
"""
from __future__ import annotations

import zlib
from typing import Any, Dict, Optional, Tuple

HATS = ("ballcap", "top_hat", "headband", "helmet", "crown")
SKINS = ("classic", "stripes", "camo", "circuit")


# For small areas of the robot, and for its blaster. No plain one is like a team's colour, or people would shoot at friends.
COLOURS: Dict[str, Tuple[float, float, float]] = {
    "white": (0.90, 0.90, 0.95), "black": (0.02, 0.02, 0.03), "gold": (1.0, 0.55, 0.04), "lime": (0.45, 1.0, 0.05), "green": (0.02, 0.45, 0.10),
    "mint": (0.20, 0.95, 0.60), "pink": (1.0, 0.16, 0.55), "purple": (0.30, 0.05, 0.75),
}
# Several colours, one after another, as many times as fit into six. They flow into each other, or are bands.
FLOWING = {
    "sunset": ("gold", "gold", "pink", "purple", "purple", "pink"), "aurora": ("green", "mint", "mint", "purple", "purple", "mint"),
    "galaxy": ("black", "purple", "pink", "purple", "black", "purple"), "frost": ("white", "mint"),
}
BANDS = {"candy": ("pink", "white"), "bee": ("gold", "black"), "zebra": ("white", "black"), "melon": ("green", "lime", "pink"), "confetti": ("pink", "gold", "mint", "purple", "lime", "white")}
LOW, FULL = 0.02, 1.0
Colour = Tuple[float, float, float]
# For each choice: whether the colours are bands, and six of them, which go all the way round.
PALETTES: Dict[str, Tuple[bool, Tuple[Colour, ...]]] = {
    **{name: (False, (colour,) * 6) for name, colour in COLOURS.items()},
    "rainbow": (False, ((FULL, LOW, LOW), (FULL, FULL, LOW), (LOW, FULL, LOW), (LOW, FULL, FULL), (LOW, LOW, FULL), (FULL, LOW, FULL))),
    **{name: (bands, tuple(COLOURS[c] for c in names * (6 // len(names)))) for bands, group in ((False, FLOWING), (True, BANDS)) for name, names in group.items()},
}
OWN = ("stripes", "wheels", "blaster")  # what can have colours of its own
BLASTER_SKINS = ("solid", "stripes", "camo", "lightning")  # where a blaster has them
CHOICES: Dict[str, Tuple[str, ...]] = {"type": HATS, "skin": SKINS, "stripes": tuple(PALETTES), "wheels": tuple(PALETTES), "blaster": tuple(PALETTES), "blaster_skin": BLASTER_SKINS}
Areas = Tuple[Tuple[int, str], ...]  # which channel of the "own" image, or SOLID, and which colours go there
SOLID = 3  # everything that has the team's colour, except lights


def clean_choice(choice: Any) -> Optional[Dict[str, str]]:
    """Return the known parts of how an untrusted client wants its robot to look, or None."""
    if not isinstance(choice, dict):
        return None
    return {key: choice[key] for key, names in CHOICES.items() if choice.get(key) in names} or None


def robot_areas(look: Any) -> Areas:
    """Return what a player has chosen colours for on the robot."""
    look = clean_choice(look) or {}
    return tuple((i, look[part]) for i, part in enumerate(("stripes", "wheels")) if part in look)


def blaster_areas(look: Any) -> Areas:
    """Return the same for the blaster. Colours without a pattern cover it, and a pattern without colours is white."""
    look = clean_choice(look) or {}
    if "blaster" not in look and "blaster_skin" not in look:
        return ()
    skin = look.get("blaster_skin", "solid")
    return ((SOLID if skin == "solid" else BLASTER_SKINS.index(skin) - 1, look.get("blaster", "white")),)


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
