"""What a robot's arm looks like with each blaster."""
from __future__ import annotations

from typing import Any, Sequence

from panda3d.core import NodePath

from game.hats import blaster_areas
from render.robot_skin import RobotSkin


class BlasterModels:
    def __init__(self, loader: Any) -> None:
        self._models = loader.loadModel("models/blasters.glb")
        self.skin = RobotSkin("models/textures/blasters", areas=blaster_areas)

    def fit(self, tip: NodePath, blaster: str, color: Sequence[float], look: Any = None) -> NodePath:
        """Put a blaster on an arm in place of the last one, painted as the player likes. ``tip`` is the robot's Blaster node. Returns where shots come out."""
        for old in tip.findAllMatches("fitted"):
            old.removeNode()
        shape = self._models.find(f"**/{blaster}")
        if shape.isEmpty():
            return tip
        fitted = tip.attachNewNode("fitted")
        shape.copyTo(fitted)
        self.skin.apply(fitted, color, look)
        muzzle = fitted.attachNewNode("muzzle")
        muzzle.setPos(self._models.find(f"**/{blaster}-muzzle").getPos(self._models))
        return muzzle
