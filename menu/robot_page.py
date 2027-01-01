"""Where you choose how your robot looks. The Android app has the same in RobotActivity.kt."""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from game.hats import BLASTER_SKINS, CHOICES, HATS, OWN, PALETTES, SKINS, choose_hat, clean_choice
from render.icons import swatch
from render.robot_view import RobotView

from .look import BLUE, DIM, GRAY, PALE, WHITE, Sheet
from .memory import recall, remember

NAMES = {"ballcap": "Cap", "top_hat": "Top hat", "headband": "Headband", "helmet": "Helmet", "crown": "Crown", "classic": "Plain", "stripes": "Stripes", "camo": "Camouflage", "circuit": "Circuit", "solid": "Whole", "lightning": "Lightning"}
PARTS = {"stripes": "Stripes", "wheels": "Wheels", "blaster": "Blaster"}
IN_A_ROW = 10


def any_look() -> Dict[str, str]:
    """Return a look that leaves nothing to the usual."""
    return {key: random.choice(names) for key, names in CHOICES.items()}


class RobotPage:
    """Draws on a sheet. What is chosen is kept at once, and everyone sees it from the next match on."""

    def __init__(self, app: Any, sheet: Sheet, name: str, colors: Mapping[str, Any], again: Callable[[], Any], back: Callable[[], Any], usual: Any = None) -> None:
        """``usual`` is how the robot looks while nothing was chosen here."""
        self._sheet, self._name, self._again, self._back = sheet, name, again, back
        self._teams = (colors.get("team_red", (1, 0.25, 0.25, 1)), colors.get("team_blue", (0.25, 0.5, 1, 1)))
        self._team = 0
        self._part = OWN[0]  # whose colours are shown
        self.look: Dict[str, str] = clean_choice(recall("look")) or clean_choice(usual) or {}
        self.view: Optional[RobotView] = None
        try:
            self.view = RobotView(app)
        except Exception as e:  # choosing works without the picture, too
            print(f"[menu] could not show the robot: {e!r}")
        self._dress()

    def _dress(self) -> None:
        if self.view is not None:
            self.view.show(self._name, self.look, self._teams[self._team])

    def _choose(self, **what: Optional[str]) -> None:
        self.look = {k: v for k, v in {**self.look, **what}.items() if v}
        remember("look", self.look)
        self._dress()
        self._again()

    def _colour(self, part: str, name: Optional[str]) -> None:
        if part == "blaster":  # goes with a pattern
            self._choose(blaster=name, blaster_skin=(self.look.get("blaster_skin") or BLASTER_SKINS[0]) if name else None)
        else:
            self._choose(**{part: name})

    def _blaster(self, skin: Optional[str]) -> None:
        self._part = "blaster"
        self._choose(blaster_skin=skin, blaster=(self.look.get("blaster") or "white") if skin else None)

    def _show(self, part: str) -> None:
        self._part = part
        self._again()

    def _turn_coat(self) -> None:
        self._team = 1 - self._team
        self._dress()
        self._again()

    def update(self, dt: float) -> None:
        if self.view is not None:
            self.view.near = self._part == "blaster"
            self.view.update(dt)

    def close(self) -> None:
        if self.view is not None:
            self.view.remove()
            self.view = None

    def draw(self) -> None:
        s = self._sheet
        if self.view is not None:
            s.picture(self.view.picture, -0.92, 0.06, 1.16, 1.5)
        s.button("In blue" if self._team == 0 else "In red", -1.16, -0.72, 0.48, 0.1, GRAY, self._turn_coat, 0.042)
        x, w = -0.2, 1.7
        s.text("Your robot", x, 0.78, 0.09, WHITE)
        hat, skin = choose_hat(self._name, {}, self.look)

        def row(what: str, y: float, names: Sequence[Optional[str]], now: Optional[str], then: Callable[[Any], Any], words: Mapping[str, str] = NAMES) -> None:
            s.text(what, x, y + 0.02, 0.05, PALE)
            each = w / len(names)
            for i, name in enumerate(names):
                s.button(words[name] if name else "Usual", x + i * each, y - 0.035, each - 0.02, 0.11, BLUE if name == now else GRAY, lambda name=name: then(name), 0.042)

        row("Hat", 0.57, HATS, hat, lambda name: self._choose(type=name))
        row("Pattern of the hat", 0.33, SKINS, skin, lambda name: self._choose(skin=name))
        row("Pattern of the blaster", 0.09, (None, *BLASTER_SKINS), self.look.get("blaster_skin") or ("solid" if "blaster" in self.look else None), self._blaster)
        row("Colours", -0.15, tuple(PARTS), self._part, self._show, PARTS)
        for i, name in enumerate((None, *PALETTES)):
            at = (x + 0.07 + 0.172 * (i % IN_A_ROW), -0.385 - 0.15 * (i // IN_A_ROW))
            s.spot(swatch(name, self.look.get(self._part) == name), *at, 0.135, lambda name=name: self._colour(self._part, name))
        s.text("The armour always has your team's colour.", x, -0.67, 0.042, DIM)
        s.button("Surprise me", x, -0.71, 0.84, 0.14, BLUE, lambda: self._choose(**any_look()))
        s.button("Back", x + 0.86, -0.71, 0.84, 0.14, GRAY, self._back)
