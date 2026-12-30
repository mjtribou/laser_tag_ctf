"""The crosshair: a dot, and four marks around it that show how far a shot may stray."""
from __future__ import annotations

import math

from panda3d.core import CardMaker, NodePath

NEAREST = 0.016  # of half the screen's height, so that the marks never cover the dot
LENGTH, WIDTH = 0.028, 0.005
SETTLE = 18.0  # how fast the marks follow, per second


class Crosshair:
    def __init__(self, parent: NodePath) -> None:
        self.root = parent.attachNewNode("crosshair")
        self._gap = NEAREST
        self._marks = []
        for turn in range(4):
            arm = self.root.attachNewNode("arm")
            arm.setR(90.0 * turn)
            self._marks.append(self._card(arm, WIDTH, LENGTH))
        self._card(self.root, WIDTH, WIDTH).setZ(-0.5 * WIDTH)
        self._place()

    @staticmethod
    def _card(parent: NodePath, width: float, height: float) -> NodePath:
        maker = CardMaker("mark")
        maker.setFrame(-0.5 * width, 0.5 * width, 0.0, height)
        return parent.attachNewNode(maker.generate())

    def _place(self) -> None:
        for mark in self._marks:
            mark.setZ(self._gap)

    def spread(self, degrees: float, height_of_view: float, dt: float) -> None:
        """Show how far a shot fired now may stray. ``height_of_view`` is what the camera sees from top to bottom, in degrees."""
        gap = max(NEAREST, math.tan(math.radians(degrees)) / math.tan(math.radians(0.5 * height_of_view)))
        self._gap += (gap - self._gap) * (1.0 - math.exp(-SETTLE * dt))
        self._place()

    def setPos(self, x: float, y: float) -> None:
        self.root.setPos(x, 0.0, y)

    def show(self) -> None:
        self.root.show()

    def hide(self) -> None:
        self.root.hide()
