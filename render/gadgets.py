"""What gadgets leave in the arena: clouds that swallow all light, and sensors.

Robots do not see through more than a metre of a cloud, which is nearly all of
it. So nothing shows through the ball, and its white rim is where that ends.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

from panda3d.core import CardMaker, ColorBlendAttrib, CullFaceAttrib, NodePath, PNMImage, Texture, TransparencyAttrib

from game.gadgets import FADES, GROWS
from render.arena_theme import SHADOW_CAMERAS, make_glow
from render.blast import ball

BLACK = (0.0, 0.0, 0.0)
LIGHT = (0.92, 0.96, 1.0)  # of the rim
OUTER = 1.4  # how far the light around it goes, in radii
SPIN = (14.0, -23.0)  # degrees a second that the wisps turn
FLOOR = 1.35  # metres that the middle is above the floor; as in server.py


def rim(out: float) -> float:
    """Return how bright it is ``out`` radii from the middle: a sharp line around the ball, and a glow that fades."""
    past = out - 1.0
    if past < -0.03 or out >= OUTER:
        return 0.0
    line = math.exp(-((past / 0.014) ** 2)) if past < 0.0 else math.exp(-past / 0.022)
    return min(1.0, line + 0.42 * math.exp(-max(0.0, past) / 0.11) * (1.0 - max(0.0, past) / (OUTER - 1.0)))


def spill(out: float) -> float:
    """Return the same for the light on the floor, which one sees at a flat angle, so it is wider."""
    past = out - 1.0
    return 0.0 if past < -0.05 or out >= OUTER else (0.9 * math.exp(-max(0.0, past) / 0.07) + 0.25 * math.exp(-max(0.0, past) / 0.2)) * (1.0 - max(0.0, past) / (OUTER - 1.0))


def wisp(out: float, turn: float) -> float:
    """Return how bright the light is that is being drawn in: streaks that wind towards the ball."""
    past = (out - 1.0) / (OUTER - 1.0)
    if not 0.0 <= past < 1.0:
        return 0.0
    streak = max(0.0, math.sin(5.0 * turn + 7.0 * past)) ** 4 + 0.6 * max(0.0, math.sin(3.0 * turn + 5.0 * past + 1.0)) ** 6
    return min(1.0, 0.55 * streak * (1.0 - past) ** 2)


def _picture(bright, size: int = 256) -> Texture:
    image = PNMImage(size, size, 1)
    for y in range(size):
        for x in range(size):
            u, v = OUTER * (2.0 * (x + 0.5) / size - 1.0), OUTER * (2.0 * (y + 0.5) / size - 1.0)
            image.setGray(x, y, bright(math.hypot(u, v), math.atan2(v, u)))
    texture = Texture("rim")
    texture.load(image)
    texture.setWrapU(Texture.WM_clamp)
    texture.setWrapV(Texture.WM_clamp)
    texture.setMinfilter(Texture.FT_linear_mipmap_linear)
    return texture


def cloud_size(age: float, seconds: float) -> float:
    """Return how big a cloud is, as a share of its full size. It opens fast, and falls into itself at the end."""
    grown = max(0.0, min(1.0, age / GROWS))
    ending = max(0.0, min(1.0, (age - (seconds - 0.5 * FADES)) / (0.5 * FADES)))
    return (1.0 - (1.0 - grown) ** 2) * (1.0 - ending * ending)


class _Cloud:
    def __init__(self, parent: NodePath, about: Mapping[str, Any], light: Sequence[NodePath]) -> None:
        self.node = parent.attachNewNode("smoke")
        self.node.setPos(about["x"], about["y"], about["z"])
        make_glow(self.node)
        self.node.hide(SHADOW_CAMERAS)
        self.ball = ball()
        self.ball.reparentTo(self.node)
        self.ball.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullNone))
        self.ball.setColor(*BLACK, 1.0)
        self.halo = self.node.attachNewNode("halo")
        self.floor = light[2].copyTo(self.node)  # where it meets the floor
        self.floor.setP(-90)
        self.wisps = [light[1].copyTo(self.halo) for _ in SPIN]
        light[0].copyTo(self.halo)

    def show(self, age: float, about: Mapping[str, Any], eye: Any) -> float:
        """Show it as it is now. Returns how far inside of it the eye is, in metres."""
        radius = max(0.01, float(about["r"]) * cloud_size(age, float(about["of"])))
        away = (eye - self.node.getPos()).length()
        self.ball.setScale(radius)
        breath = 0.85 + 0.15 * math.sin(3.1 * age)
        if away > 1.02 * radius:
            # From nearby one sees less than half of a ball, and its edge is wider than it is.
            self.halo.show()
            self.halo.lookAt(self.node.getParent(), eye)
            self.halo.setScale(radius * away / math.sqrt(away * away - radius * radius))
            self.halo.setColorScale(*(breath * c for c in LIGHT), 1.0)
        else:
            self.halo.hide()
        for node, spin in zip(self.wisps, SPIN):
            node.setR(spin * age)
        if radius > 1.1 * FLOOR:
            self.floor.show()
            self.floor.setZ(0.04 - FLOOR)
            self.floor.setScale(math.sqrt(radius * radius - FLOOR * FLOOR))
            self.floor.setColorScale(*(0.8 * breath * c for c in LIGHT), 1.0)
        else:
            self.floor.hide()
        return radius - away


class Smokes:
    def __init__(self, parent: NodePath, camera: NodePath, screen: NodePath) -> None:
        self._parent, self._camera = parent, camera
        self._light = (self._card(_picture(lambda out, turn: rim(out))), self._card(_picture(wisp)), self._card(_picture(lambda out, turn: spill(out))))
        veil = CardMaker("veil")  # for whoever is in the middle of it
        veil.setFrame(-1, 1, -1, 1)
        self.veil = screen.attachNewNode(veil.generate())
        self.veil.setTransparency(TransparencyAttrib.MAlpha)
        self.veil.setBin("background", 0)
        self.veil.setDepthTest(False)
        self.veil.setDepthWrite(False)
        self.veil.hide()
        self.clouds: Dict[int, _Cloud] = {}
        self._ages: Dict[int, float] = {}

    @staticmethod
    def _card(picture: Texture) -> NodePath:
        card = CardMaker("rim")
        card.setFrame(-OUTER, OUTER, -OUTER, OUTER)
        node = NodePath(card.generate())
        node.setTexture(picture)
        node.setTwoSided(True)
        node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd))  # it is light, so it adds to what is behind it
        node.setDepthWrite(False)
        node.setBin("fixed", 18)
        return node

    def update(self, snapshot: Mapping[str, Any], dt: float) -> None:
        there = {c["id"]: c for c in snapshot.get("smoke") or []}
        for cid in [cid for cid in self.clouds if cid not in there]:
            self.clouds.pop(cid).node.removeNode()
            del self._ages[cid]
        deepest, eye = 0.0, self._camera.getPos(self._parent)
        for cid, about in there.items():
            if cid not in self.clouds:
                self.clouds[cid] = _Cloud(self._parent, about, self._light)
            # Updates come less often than pictures.
            told, own = float(about["age"]), self._ages.get(cid, -9.0) + dt
            age = self._ages[cid] = max(told, own) if own - told < 0.3 else told
            deepest = max(deepest, min(1.0, self.clouds[cid].show(age, about, eye) / 0.5))
        self.veil.setColor(*BLACK, 0.97 * deepest)
        self.veil.show() if deepest > 0.0 else self.veil.hide()


class Sensors:
    def __init__(self, parent: NodePath, colours: Mapping[int, Sequence[float]]) -> None:
        self._parent, self._colours = parent, {team: tuple(c)[:3] for team, c in colours.items()}
        self.there: Dict[int, Tuple[NodePath, NodePath]] = {}

    def update(self, snapshot: Mapping[str, Any], now: float) -> None:
        there = {s["id"]: s for s in snapshot.get("sensors") or []}
        for sid in [sid for sid in self.there if sid not in there]:
            self.there.pop(sid)[0].removeNode()
        for sid, about in there.items():
            _, eye = self.there.get(sid) or self._make(sid, about)
            # It blinks slowly, and quickly while it has found someone.
            lit = (now * (6.0 if about.get("sees") else 0.8)) % 1.0 < (0.5 if about.get("sees") else 0.15)
            eye.setColor(*((1.0, 0.95, 0.6) if lit else (0.12, 0.12, 0.14)), 1.0)
            eye.setScale(0.09 if lit else 0.07)

    def _make(self, sid: int, about: Mapping[str, Any]) -> Tuple[NodePath, NodePath]:
        node = self._parent.attachNewNode("sensor")
        node.setPos(about["x"], about["y"], about["z"] - 0.3)
        for at, size, colour in (((0, 0, 0.05), (0.26, 0.26, 0.07), (0.36, 0.37, 0.42)), ((0, 0, 0.14), (0.17, 0.17, 0.12), self._colours.get(about.get("team"), (1, 1, 1)))):
            part = ball()
            part.reparentTo(node)
            part.setPos(*at)
            part.setScale(*size)
            part.setColor(*(c * c for c in colour), 1.0)  # it is not lit, so it would be too bright
        eye = ball()
        eye.reparentTo(node)
        eye.setPos(0, 0, 0.3)
        make_glow(node)
        self.there[sid] = node, eye
        return node, eye
