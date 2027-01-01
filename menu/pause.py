"""The menu during a match, which goes on behind it."""
from __future__ import annotations

from typing import Any, Callable

from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectFrame

from .look import BLUE, DARK, GRAY, RED, WHITE, Sheet
from .memory import Choices
from .settings_page import draw_settings


class PauseMenu:
    def __init__(self, app: Any, choices: Choices, go_on: Callable[[], Any], leave: Callable[[], Any], leaving: str) -> None:
        self._choices, self._go_on, self._leave, self._leaving = choices, go_on, leave, leaving
        self._shade = DirectFrame(parent=app.aspect2d, frameSize=(-4, 4, -2, 2), frameColor=(0.02, 0.02, 0.06, 0.72), relief=DGG.FLAT, state=DGG.NORMAL)
        self._shade.setBin("gui-popup", 50)
        self.sheet = Sheet(app, self._shade)
        self._drawn = False

    def update(self) -> None:
        """Call it every frame."""
        if self._drawn:
            return
        self._drawn = True
        s = self.sheet
        s.clear()
        s.plate(-1.56, 0.86, 3.12, 1.42, DARK)
        s.button("Back to the match", -1.5, 0.8, 1.1, 0.15, BLUE, self._go_on)
        s.button(self._leaving, 0.72, 0.8, 0.78, 0.15, RED, self._leave)
        s.text("The match goes on meanwhile", -0.33, 0.725, 0.042, WHITE)
        draw_settings(s, self._choices, -1.5, 0.52, 3.0, self._again)

    def _again(self) -> None:
        self._drawn = False

    def remove(self) -> None:
        self.sheet.remove()
        self._shade.destroy()
