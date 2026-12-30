"""What a robot's arm looks like with each blaster. The usual one is part of the robot itself."""
from __future__ import annotations

from typing import Any, Sequence

from panda3d.core import NodePath

from game.blasters import USUAL
from render.robot_skin import RobotSkin


class BlasterModels:
    def __init__(self, loader: Any) -> None:
        self._models = loader.loadModel("models/blasters.glb")
        self.skin = RobotSkin("models/textures/blasters")

    def fit(self, tip: NodePath, blaster: str, color: Sequence[float]) -> NodePath:
        """Put a blaster on an arm in place of the one that it has. ``tip`` is the robot's Blaster node. Returns where shots come out."""
        for old in tip.findAllMatches("fitted"):
            old.removeNode()
        shape = self._models.find(f"**/{blaster}")
        if blaster == USUAL or shape.isEmpty():
            return tip
        fitted = tip.attachNewNode("fitted")
        shape.copyTo(fitted)
        self.skin.apply(fitted, color)
        muzzle = fitted.attachNewNode("muzzle")
        muzzle.setPos(self._models.find(f"**/{blaster}-muzzle").getPos(self._models))
        return muzzle
