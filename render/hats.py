"""The painted hat models. game/hats.py decides who wears which."""
from __future__ import annotations

from typing import Any, Sequence

from panda3d.core import NodePath

from render.robot_skin import RobotSkin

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
