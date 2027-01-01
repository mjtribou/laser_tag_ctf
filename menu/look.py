"""The looks of the menu: buttons, switches and the rest, drawn on a sheet that can be cleared and drawn again.

A sheet is 2 high and 3.2 wide with (0, 0) in the middle, and gets smaller in windows that are narrower than that.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectButton, DirectEntry, DirectFrame, DirectSlider
from panda3d.core import NodePath, TextNode, Texture, TransparencyAttrib

from render.canvas import Canvas, letters, use_our_letters as sharp_letters, width_of
from render.icons import LONG, icon, key_cap, rounded, texture

Color = Tuple[float, float, float, float]


def rgb(r: int, g: int, b: int, a: float = 1.0) -> Color:
    return r / 255, g / 255, b / 255, a


BLUE, GREEN, ORANGE, RED = rgb(38, 100, 220), rgb(24, 128, 72), rgb(176, 104, 14), rgb(150, 46, 46)
GRAY, DARK, NIGHT = rgb(58, 56, 96), rgb(40, 39, 66), rgb(15, 16, 31)
WHITE, PALE, DIM, GOLD, PINK = rgb(255, 255, 255), rgb(206, 206, 222), rgb(150, 150, 176), rgb(255, 205, 80), rgb(255, 140, 130)
WIDE = 1.6  # from the middle to the side of a sheet
PICTURES = {  # that buttons get by themselves, for what they say
    "Your robot": "robot", "Surprise me": "star",
    "Play": "play", "Play here": "play", "Play together": "people", "Ladder": "trophy", "Watch": "eye", "Servers": "servers", "Settings": "gear", "Quit": "door", "Back": "back",
    "Add a server": "plus", "Add": "plus", "Remove it from the list": "cross", "Back to the match": "play", "Leave the match": "door", "Back to the menu": "back", "Try again": "again",
    "Play with friends": "people", "Join friends": "join", "Leave the group": "door", "Account": "person", "Another name": "pen", "Show the code of this account": "eye",
    "Use another account": "key", "Delete this account": "cross", "Delete": "cross", "Keep it": "back", "I have a code": "key", "Other names": "again", "Getting the robots ready…": "clock",
}
LINE = 1.15  # height of a line of text, in letters


def _mix(c: Color, to: float, share: float) -> Color:
    return tuple(a + (to - a) * share for a in c[:3]) + (c[3],)


class Sheet:
    def __init__(self, app: Any, parent: Optional[NodePath] = None) -> None:
        self.app = app
        self.root = (parent or app.aspect2d).attachNewNode("sheet")
        self._widgets: List[Any] = []
        self.fit()

    def fit(self) -> None:
        """Make it fit the window."""
        self.root.setScale(min(1.0, self.app.getAspectRatio() / (WIDE + 0.06)))

    def clear(self) -> None:
        for w in self._widgets:
            w.destroy() if hasattr(w, "destroy") else w.removeNode()
        self._widgets = []

    def remove(self) -> None:
        self.clear()
        self.root.removeNode()

    def typing(self) -> bool:
        return any(isinstance(w, DirectEntry) and w["focus"] for w in self._widgets)

    def _keep(self, widget: Any) -> Any:
        self._widgets.append(widget)
        return widget

    # ---------- To look at ----------
    def text(self, what: str, x: float, y: float, size: float = 0.05, color: Color = PALE, align: str = "left", wrap: float = 0.0) -> NodePath:
        """Write something with its first line at a height of ``y``. ``wrap`` is how wide it may get."""
        node = TextNode("text")
        if size >= 0.055:
            node.setFont(letters(heavy=True))
        node.setText(what)
        node.setTextColor(*color)
        node.setAlign({"left": TextNode.ALeft, "middle": TextNode.ACenter, "right": TextNode.ARight}[align])
        if wrap:
            node.setWordwrap(wrap / size)
        path = self.root.attachNewNode(node)
        path.setPos(x, 0, y - 0.3 * size)
        path.setScale(size)
        return self._keep(path)

    def plate(self, x: float, y: float, w: float, h: float, color: Color = DARK, corner: float = 0.03) -> DirectFrame:
        """Draw a plate with its upper left corner at (x, y)."""
        return self._keep(self._plate(x, y, w, h, color, corner))

    def _plate(self, x, y, w, h, color, corner, parent=None) -> DirectFrame:
        frame = DirectFrame(parent=parent or self.root, pos=(x + w / 2, 0, y - h / 2), frameSize=(-w / 2, w / 2, -h / 2, h / 2), frameColor=color,
                            frameTexture=rounded(round(w, 3), round(h, 3), corner), relief=DGG.FLAT)
        frame.setTransparency(TransparencyAttrib.MAlpha)
        return frame

    def picture(self, image: Texture, x: float, y: float, w: float, h: float) -> DirectFrame:
        """Show a picture with its middle at (x, y)."""
        frame = DirectFrame(parent=self.root, pos=(x, 0, y), frameSize=(-w / 2, w / 2, -h / 2, h / 2), frameColor=WHITE, frameTexture=image, relief=DGG.FLAT)
        frame.setTransparency(TransparencyAttrib.MAlpha)
        return self._keep(frame)

    def icon(self, name: str, x: float, y: float, size: float, color: Color = PALE) -> float:
        """Show one of the pictures that the game has for everything, from ``x`` on. Returns how wide it is."""
        wide = size * LONG.get(name, 1.0)
        self._keep(Canvas(self.root).icon(name, x + wide / 2, y, size, color))
        return wide

    def key(self, name: str, x: float, y: float, size: float) -> float:
        """Show a key of the keyboard, from ``x`` on. Returns how wide it is."""
        image, wide = key_cap(name)
        self._keep(Canvas(self.root).image(image, x + size * wide / 2, y, size * wide, size))
        return size * wide

    def _name(self, what: str, picture: str, x: float, y: float, size: float) -> None:
        if picture:
            self.icon(picture, x, y, 1.15 * size)
            x += 1.75 * size
        self.text(what, x, y, size)

    # ---------- To use ----------
    def button(self, what: str, x: float, y: float, w: float, h: float, color: Color, then: Callable[[], Any], size: float = 0.055, below: str = "", on: bool = True, align: str = "middle", picture: str = "") -> DirectButton:
        """Draw a button with its upper left corner at (x, y). ``below`` is a smaller line under what it says."""
        left, picture = align == "left", picture or PICTURES.get(what, "")
        inner = -w / 2 + (min(h, 0.16) + 0.02 if picture else 0.04)  # where words on the left start
        if picture and not left:  # long words make room for the picture, and get smaller if there is not enough
            size = min(size, (w / 2 - 0.02 - inner) / width_of(what, 1.0))
        middle = max(0.0, inner + width_of(what, size) / 2) if picture else 0.0
        half = (0.7 * size + 0.058) / 2  # of both lines together
        b = DirectButton(
            parent=self.root, pos=(x + w / 2, 0, y - h / 2), frameSize=(-w / 2, w / 2, -h / 2, h / 2), relief=DGG.FLAT, pressEffect=0,
            frameTexture=rounded(round(w, 3), round(h, 3), min(0.03, h / 3)), frameColor=(color, _mix(color, 0.0, 0.3), _mix(color, 1.0, 0.16), _mix(color, 0.12, 0.55)),
            text=what, text_scale=size, text_align=TextNode.ALeft if left else TextNode.ACenter,
            text_font=letters(heavy=True), text_pos=(inner if left else middle, half - 0.7 * size if below else -0.3 * size), text_fg=WHITE if on else DIM,
            command=then, state=DGG.NORMAL if on else DGG.DISABLED, rolloverSound=None, clickSound=None,
        )
        b.setTransparency(TransparencyAttrib.MAlpha)
        if below:
            small = TextNode("below")
            small.setText(below)
            small.setAlign(TextNode.ALeft if left else TextNode.ACenter)
            small.setTextColor(1, 1, 1, 0.75 if on else 0.4)
            path = b.attachNewNode(small)
            path.setScale(0.036)
            path.setPos(inner if left else middle, 0, -half)
        if picture:
            Canvas(b).icon(picture, -w / 2 + min(h, 0.2) * 0.55 + 0.01, 0, min(0.5 * h, 0.1), WHITE if on else DIM)
        return self._keep(b)

    def entry(self, x: float, y: float, w: float, value: str = "", size: float = 0.05, letters: int = 64, then: Optional[Callable[[str], Any]] = None, focus: bool = False) -> DirectEntry:
        """Draw a line to type in, with its upper left corner at (x, y). ``then`` is called on Enter."""
        h = 2.0 * size
        self.plate(x, y, w, h, rgb(6, 7, 16), 0.02)
        e = DirectEntry(parent=self.root, pos=(x + 0.03, 0, y - h / 2 - 0.3 * size), scale=size, width=(w - 0.06) / size, numLines=1, overflow=1, initialText=value,
                        relief=None, text_fg=WHITE, command=then, focus=int(focus), suppressKeys=1, rolloverSound=None, clickSound=None)
        e.guiItem.setMaxChars(letters)
        e.guiItem.getCursorDef().setColor(*WHITE)
        e.setCursorPosition(len(value))
        return self._keep(e)

    def spot(self, image: Texture, x: float, y: float, size: float, then: Callable[[], Any]) -> DirectButton:
        """Draw a round picture to press, with its middle at (x, y)."""
        b = DirectButton(parent=self.root, pos=(x, 0, y), frameSize=(-size / 2, size / 2, -size / 2, size / 2), relief=DGG.FLAT, pressEffect=0, frameTexture=image, frameColor=WHITE,
                         command=then, rolloverSound=None, clickSound=None)
        b.setTransparency(TransparencyAttrib.MAlpha)
        return self._keep(b)

    def switch(self, what: str, x: float, y: float, w: float, on: bool, then: Callable[[bool], Any], size: float = 0.045, picture: str = "") -> DirectButton:
        """Draw something that is on or off, on a line of its own from x to x + w."""
        self._name(what, picture, x, y, size)
        h, wide = 0.062, 0.12
        b = DirectButton(parent=self.root, pos=(x + w - wide / 2, 0, y), frameSize=(-wide / 2, wide / 2, -h / 2, h / 2), relief=DGG.FLAT, pressEffect=0,
                         frameTexture=rounded(wide, h, h / 2), frameColor=BLUE if on else GRAY, command=lambda: then(not on), rolloverSound=None, clickSound=None)
        b.setTransparency(TransparencyAttrib.MAlpha)
        knob = self._plate((0.005 if on else -wide / 2 + 0.007), 0.024, 0.048, 0.048, WHITE, 0.024, b)
        knob["state"] = DGG.DISABLED
        return self._keep(b)

    def slider(self, what: str, x: float, y: float, w: float, value: float, low: float, high: float, shown: Callable[[float], str], then: Callable[[float, bool], Any], size: float = 0.045, picture: str = "") -> DirectSlider:
        """Draw a slider on a line of its own. ``then`` gets the value, and whether the player has let go."""
        self._name(what, picture, x, y, size)
        told = self.text(shown(value), x + w, y, size, WHITE, "right")
        wide = 0.48 * w
        s = DirectSlider(parent=self.root, pos=(x + 0.6 * w, 0, y), range=(low, high), value=value, pageSize=(high - low) / 10, frameSize=(-wide / 2, wide / 2, -0.03, 0.03),
                         relief=DGG.FLAT, frameTexture=rounded(round(wide, 3), 0.06, 0.03), frameColor=rgb(6, 7, 16),
                         thumb_relief=DGG.FLAT, thumb_frameSize=(-0.03, 0.03, -0.03, 0.03), thumb_frameTexture=rounded(0.06, 0.06, 0.03), thumb_frameColor=rgb(120, 160, 255),
                         thumb_rolloverSound=None, thumb_clickSound=None)
        s.setTransparency(TransparencyAttrib.MAlpha)
        last = [float(value)]

        def moved() -> None:
            now = float(s["value"])
            if abs(now - last[0]) > 1e-5 * (high - low):  # it also calls when it is made
                last[0] = now
                told.node().setText(shown(now))
                then(now, False)

        s["command"] = moved
        for part in (s, s.thumb):
            part.bind(DGG.B1RELEASE, lambda _: then(last[0], True))
        return self._keep(s)

    def choice(self, what: str, x: float, y: float, w: float, names: Sequence[str], now: int, then: Callable[[int], Any], size: float = 0.045, picture: str = "") -> None:
        """Draw a few things to choose one of, on a line of its own."""
        self._name(what, picture, x, y, size)
        each = 0.66 * w / len(names)
        for i, name in enumerate(names):
            self.button(name, x + 0.34 * w + i * each, y + 0.034, each - 0.012, 0.068, BLUE if i == now else GRAY, lambda i=i: then(i), 0.036)

