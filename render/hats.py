"""Hats: which one a player wears, and the painted models."""
from __future__ import annotations

import zlib
from typing import Any, Dict, Sequence, Tuple

from panda3d.core import NodePath

from render.robot_skin import RobotSkin

HATS = ("ballcap", "top_hat", "headband", "helmet", "crown")
SKINS = ("classic", "stripes", "camo", "circuit")


def choose_hat(name: str, cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Return the (hat, skin) a player wears.

    ``cfg["assignments"]`` can fix it by player name. Anything unset, unknown or
    "any" is picked from the name, so everyone sees the same hat on a player.
    """
    spec = {**cfg.get("default", {}), **cfg.get("assignments", {}).get(name, {})}
    pick = zlib.crc32(name.encode("utf-8"))
    hat, skin = spec.get("type"), spec.get("skin")
    return (
        hat if hat in HATS else HATS[pick % len(HATS)],
        skin if skin in SKINS else SKINS[(pick // len(HATS)) % len(SKINS)],
    )


class HatRack:
    """Holds every hat model and paints copies in team colours."""

    def __init__(self, loader: Any, colors: Sequence[Sequence[float]] = ()) -> None:
        self._models = loader.loadModel("models/hats.glb")
        self._paint = RobotSkin("models/textures/hats")
        for color in colors:  # build now, not when a player first appears
            self._paint.state_for(color)

    def attach(self, parent: NodePath, hat: str, skin: str, color: Sequence[float]) -> NodePath:
        model = self._models.find(f"**/{hat}-{skin}").copyTo(parent)
        self._paint.apply(model, color)
        return model
