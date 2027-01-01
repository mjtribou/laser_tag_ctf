"""Draws plates, pictures and words on the screen during a match, and only when they change."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from direct.gui import DirectGuiGlobals as DGG
from panda3d.core import (
    CardMaker, DynamicTextFont, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, NodePath, TextFont, TextNode, Texture, TransparencyAttrib,
)

from .icons import HEAVY, LONG, MEDIUM, icon, rounded

Color = Tuple[float, float, float, float]
WHITE, PALE, DIM = (1.0, 1.0, 1.0, 1.0), (0.80, 0.80, 0.87, 1.0), (0.60, 0.60, 0.70, 1.0)
EXPOSURE = 2 ** -0.5  # as the client sets it
PLATE = (0.025, 0.025, 0.08, 0.5)
RED, BLUE = (1.0, 0.37, 0.28, 1.0), (0.40, 0.62, 1.0, 1.0)
FRIEND = (1.0, 0.45, 0.92, 1.0)  # a person on your side, among all the robots. Nothing else has it
LIME, GOLD, GREEN, ORANGE = (0.84, 1.0, 0.28, 1.0), (1.0, 0.84, 0.25, 1.0), (0.43, 0.94, 0.55, 1.0), (1.0, 0.67, 0.16, 1.0)


def in_the_scene(color: Sequence[float]) -> Color:
    """Return what to draw among the arena's things to get this colour on the screen, as the light there is corrected. See simplepbr's tonemap.frag."""
    def undone(y: float) -> float:
        y = min(y, 0.93)
        a, b, c = 6.2 * (1 - y), 0.5 - 1.7 * y, -0.06 * y
        return ((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a) + 0.004) / EXPOSURE
    return (*map(undone, color[:3]), color[3])


@lru_cache(maxsize=None)
def letters(heavy: bool = False) -> TextFont:
    font = DynamicTextFont(str(Path(HEAVY if heavy else MEDIUM)))
    if not font.isValid():  # better plain than none
        return TextNode.getDefaultFont()
    font.setPageSize(512, 512)
    font.setPixelsPerUnit(60)
    font.setMinfilter(Texture.FT_linear_mipmap_linear)
    return font


def use_our_letters() -> None:
    """Write everything in the game's own letters. Call it once the window is there."""
    TextNode.setDefaultFont(letters())
    DGG.setDefaultFont(letters())


def width_of(what: str, size: float, heavy: bool = True) -> float:
    node = TextNode("width")
    node.setFont(letters(heavy))
    return node.calcWidth(what) * size


class Canvas:
    """Draws under a node. All sizes are in halves of the screen's height."""

    def __init__(self, root: NodePath) -> None:
        self.root = root
        self.words: List[str] = []  # everything written

    def text(self, what: str, x: float, y: float, size: float, color: Sequence[float] = WHITE, align: str = "middle", heavy: bool = True, wrap: float = 0.0, parent: Optional[NodePath] = None) -> float:
        """Write something, with the middle of its capitals at a height of ``y`` if it is one line. Returns how wide it is."""
        node = TextNode("text")
        node.setFont(letters(heavy))
        node.setText(what)
        node.setTextColor(*color)
        node.setShadow(0.035, 0.05)
        node.setShadowColor(0, 0, 0, 0.8 * color[3])
        node.setAlign({"left": TextNode.ALeft, "middle": TextNode.ACenter, "right": TextNode.ARight}[align])
        if wrap:
            node.setWordwrap(wrap / size)
        path = (parent or self.root).attachNewNode(node)
        path.setPos(x, 0, y - 0.35 * size)
        path.setScale(size)
        self.words.append(what)
        return node.getWidth() * size

    def image(self, picture: Texture, x: float, y: float, w: float, h: float, color: Sequence[float] = WHITE) -> NodePath:
        """Show a picture with its middle at (x, y)."""
        card = CardMaker("picture")
        card.setFrame(-w / 2, w / 2, -h / 2, h / 2)
        path = self.root.attachNewNode(card.generate())
        path.setPos(x, 0, y)
        path.setTexture(picture)
        path.setColor(*color)
        path.setTransparency(TransparencyAttrib.MAlpha)
        return path

    def icon(self, name: str, x: float, y: float, size: float, color: Sequence[float] = WHITE) -> NodePath:
        return self.image(icon(name), x, y, size * LONG.get(name, 1.0), size, color)

    def plate(self, x: float, y: float, w: float, h: float, color: Sequence[float] = PLATE, corner: float = 0.03) -> NodePath:
        """Draw a plate with its middle at (x, y)."""
        return self.image(rounded(math.ceil(w * 50) / 50, round(h, 3), min(corner, h / 2)), x, y, w, h, color)

    def pie(self, picture: Texture, x: float, y: float, r: float, share: float, color: Sequence[float] = WHITE) -> None:
        """Show as much of a round picture as ``share`` says, clockwise from the top."""
        if share <= 0.0:
            return
        data = GeomVertexData("pie", GeomVertexFormat.getV3t2(), Geom.UHStatic)
        spot, paint, triangles = GeomVertexWriter(data, "vertex"), GeomVertexWriter(data, "texcoord"), GeomTriangles(Geom.UHStatic)
        steps = max(1, math.ceil(60 * min(1.0, share)))
        for dx, dy in ((0.0, 0.0), *((math.sin(a), math.cos(a)) for a in (math.tau * min(1.0, share) * i / steps for i in range(steps + 1)))):
            spot.addData3(x + r * dx, 0, y + r * dy)
            paint.addData2(0.5 + 0.5 * dx, 0.5 + 0.5 * dy)
        for i in range(steps):
            triangles.addVertices(0, i + 2, i + 1)
        geom, node = Geom(data), GeomNode("pie")
        geom.addPrimitive(triangles)
        node.addGeom(geom)
        path = self.root.attachNewNode(node)
        path.setTwoSided(True)
        path.setTexture(picture)
        path.setColor(*color)
        path.setTransparency(TransparencyAttrib.MAlpha)

    def row(self, bits: Sequence[Any], x: float, y: float, size: float, align: str = "middle", gap: float = 0.3, plate: Sequence[float] = PLATE) -> float:
        """Draw words and pictures on one line, on a plate: (text, colour) and (":name of a picture", colour). Returns how wide it is."""
        def width(what: str) -> float:
            return 1.15 * size * LONG.get(what[1:], 1.0) if what[:1] == ":" else width_of(what, size)
        wide = sum(width(what) for what, _ in bits) + gap * size * (len(bits) - 1) + 1.0 * size
        left = {"left": x, "middle": x - wide / 2, "right": x - wide}[align]
        if plate[3] > 0.0:
            self.plate(left + wide / 2, y, wide, 1.6 * size, plate, 0.4 * size)
        at = left + 0.5 * size
        for what, color in bits:
            w = width(what)
            if what[:1] == ":":
                self.icon(what[1:], at + w / 2, y, 1.15 * size, color)
            else:
                self.text(what, at, y, size, color, "left")
            at += w + gap * size
        return wide


class Part:
    """A part of the screen that is drawn anew when what it shows has changed."""

    def __init__(self, parent: NodePath, x: float = 0.0, y: float = 0.0) -> None:
        self.at = parent.attachNewNode("part")
        self.at.setPos(x, 0, y)
        self.words: List[str] = []
        self._shown: Any = None
        self._drawn: Optional[NodePath] = None

    def show(self, what: Any, draw: Callable[[Canvas], Any]) -> bool:
        """Draw it if ``what`` is new. None clears it. Returns whether it was."""
        if what == self._shown:
            return False
        self._shown = what
        if self._drawn is not None:
            self._drawn.removeNode()
            self._drawn = None
        self.words = []
        if what is not None:
            self._drawn = self.at.attachNewNode("drawn")
            canvas = Canvas(self._drawn)
            draw(canvas)
            self.words = canvas.words
        return True

    def clear(self) -> None:
        self.show(None, lambda _: None)
