"""Grenades in flight: the model, and the light it gives off, which beats faster as the fuse runs out."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from panda3d.core import (
    CardMaker, ColorBlendAttrib, LQuaternionf, Material, NodePath, PNMImage, TransparencyAttrib, Texture, Vec3,
)

from game.gadgets import BLAST, SENSOR, SMOKE
from render.arena_theme import SHADOW_CAMERAS, Mesh, make_glow
from render.tracers import vivid

SLOW, FAST = 1.5, 9.0  # beats a second, when thrown and when it goes off
FAINT = 0.25  # the light between beats, as a share of the brightest
HALO, POOL = 0.62, 1.7  # metres from the middle to the edge
PULL = 0.3  # metres towards the eye that a halo is drawn when the grenade is on the floor, to stay clear of it
POOL_REACH = 4.0  # the light on the floor is gone from this high up
FULL_SIZE = 14.0  # metres; halos further off are drawn wider, so that a grenade far away is still seen
TRAIL_TIME, TRAIL_WIDTH = 0.4, 0.17
TRAIL_STEP = 1.0 / 25.0  # seconds between the points of a trail
MOST_SPIN = 14.0  # radians a second; any faster and it seems to stand still
JUMP = 4.0  # metres between two updates that only a teleporter explains
Point = Tuple[float, float, float]
PAINT = {SMOKE: (0.80, 0.82, 0.86), SENSOR: (0.35, 0.95, 0.60)}  # a blast has the colour of its team


def beat(age: float, fuse: float) -> float:
    """Return how bright a grenade is, from FAINT to 1, ``age`` seconds after it was thrown."""
    age = min(max(age, 0.0), fuse)
    beats = SLOW * age + (FAST - SLOW) * age * age / (2.0 * fuse)
    return FAINT + (1.0 - FAINT) * (0.5 + 0.5 * math.cos(2.0 * math.pi * beats)) ** 2


def _soft_dot(size: int = 64) -> Texture:
    """Return a round light that fades towards its edge."""
    image = PNMImage(size, size, 1)
    for y in range(size):
        for x in range(size):
            out = min(1.0, math.hypot(x + 0.5 - size / 2, y + 0.5 - size / 2) / (size / 2))
            image.setGray(x, y, (1.0 - out) ** 2 * (1.0 + 0.6 * out))
    texture = Texture("soft_dot")
    texture.load(image)
    texture.setWrapU(Texture.WM_clamp)
    texture.setWrapV(Texture.WM_clamp)
    return texture


def _as_light(node: NodePath, order: int = 30) -> NodePath:
    """Make ``node`` add light to what is behind it."""
    make_glow(node)
    node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd))
    node.setTransparency(TransparencyAttrib.M_none)
    node.setDepthWrite(False)
    node.setBin("fixed", order)
    node.hide(SHADOW_CAMERAS)
    return node


class _Flying:
    def __init__(self, began: float) -> None:
        self.began = began
        self.turn = LQuaternionf.identQuat()
        self.last: Optional[Vec3] = None
        self.trail: deque = deque()  # when, and where it was, newest first
        self.model: NodePath
        self.halo: NodePath
        self.core: NodePath
        self.pool: NodePath
        self.ribbon: Optional[NodePath] = None
        self.material: Optional[Material] = None
        self.color: Sequence[float] = (1.0, 1.0, 1.0)
        self.kind = BLAST


class Grenades:
    def __init__(self, parent: NodePath, camera: NodePath, template: Optional[NodePath], skin: Any, colors: Mapping[int, Sequence[float]]) -> None:
        self._parent, self._camera, self._template, self._skin = parent, camera, template, skin
        self._colors = {team: tuple(color)[:3] for team, color in colors.items()}
        if skin is not None:
            for color in (*self._colors.values(), *PAINT.values()):  # build now, not when the first one is thrown
                skin.state_for(color)
        card = CardMaker("light")
        card.setFrame(-1, 1, -1, 1)
        self._light = NodePath(card.generate())
        self._light.setTexture(_soft_dot())
        self.flying: Dict[int, _Flying] = {}

    def update(
        self, now: float, dt: float, before: Mapping[str, Any], after: Mapping[str, Any], share: float, fuse: Callable[[str], float],
        drop: Callable[[Point], Optional[float]] = lambda at: None,
    ) -> None:
        """Show the grenades ``share`` of the way from one update of the server to the next.

        ``drop`` returns how far below a place the floor is, or None if it is far.
        """
        earlier = {g["id"]: g for g in before.get("grenades", [])}
        there = {g["id"]: g for g in after.get("grenades", [])}
        for gid in [gid for gid in self.flying if gid not in there]:
            self._remove(self.flying.pop(gid))
        for gid, g in there.items():
            at = Vec3(g["x"], g["y"], g["z"])
            old = earlier.get(gid)
            if old is not None:
                was = Vec3(old["x"], old["y"], old["z"])
                if (at - was).length() < JUMP:
                    at = was + (at - was) * share
            one = self.flying.get(gid)
            if one is None:
                one = self.flying[gid] = self._make(g.get("team"), now, g.get("kind", BLAST))
            self._show(one, at, now, dt, fuse(one.kind), drop)

    def clear(self) -> None:
        for one in self.flying.values():
            self._remove(one)
        self.flying.clear()

    def _make(self, team: Any, now: float, kind: str = BLAST) -> _Flying:
        one = _Flying(now)
        one.kind = kind
        paint = PAINT.get(kind) or self._colors.get(team, (1.0, 0.9, 0.25))
        one.color = vivid(paint)
        one.model = self._parent.attachNewNode("grenade")
        if self._template is not None:
            shape = self._template.copyTo(one.model)
            self._skin.apply(shape, paint)
            # A material of its own, as each beats in its own time.
            one.material = Material("grenade")
            one.material.setBaseColor((1, 1, 1, 1))
            one.material.setMetallic(1.0)
            one.material.setRoughness(1.0)
            shape.setMaterial(one.material, 1)
        one.halo, one.core = (_as_light(self._light.copyTo(self._parent)) for _ in range(2))
        for part in (one.halo, one.core):
            part.setBillboardPointEye()
        one.pool = _as_light(self._light.copyTo(self._parent), 5)
        one.pool.setP(-90)
        one.pool.setTwoSided(True)
        return one

    @staticmethod
    def _remove(one: _Flying) -> None:
        for node in (one.model, one.halo, one.core, one.pool, one.ribbon):
            if node is not None:
                node.removeNode()

    def _show(self, one: _Flying, at: Vec3, now: float, dt: float, fuse: float, drop: Callable[[Point], Optional[float]]) -> None:
        age = now - one.began
        ending = max(0.0, 1.0 - (fuse - age) / 0.35) if age < fuse else 1.0  # it swells just before it goes off
        shine = max(beat(age, fuse), ending)
        color = one.color
        gone = Vec3(0) if one.last is None else at - one.last
        if gone.length() > JUMP:
            one.trail.clear()
            gone = Vec3(0)
        one.last = at
        # Roll the way it goes.
        axis = Vec3(-gone.y, gone.x, 0.0)
        if dt > 0.0 and axis.length() > 1e-4:
            angle = min(axis.length() / 0.2, MOST_SPIN * dt)
            axis.normalize()
            roll = LQuaternionf()
            roll.setFromAxisAngleRad(angle, axis)
            one.turn = one.turn * roll
            one.turn.normalize()
        one.model.setPos(at)
        one.model.setQuat(one.turn)
        if one.material is not None:
            lit = 0.35 + 2.2 * shine + 2.0 * ending
            one.material.setEmission((lit, lit, lit, 1.0))

        below = drop((at.x, at.y, at.z))
        near = 0.0 if below is None else max(0.0, 1.0 - max(0.0, below - 0.2) / POOL_REACH)
        # A halo would end in a hard line where it meets the floor, so there the pool of light takes over.
        clear = 1.0 if below is None else min(1.0, max(0.0, below - 0.2) / 0.5)

        toward = self._camera.getPos(self._parent) - at
        distance = toward.length()
        far = max(1.0, distance / FULL_SIZE)
        lit_from = at + toward * (min(PULL * (1.0 - clear), 0.5 * distance) / max(distance, 1e-6))
        one.halo.setPos(lit_from)
        one.halo.setScale(HALO * far * (0.6 + 0.4 * clear) * (0.75 + 0.35 * shine + 0.7 * ending))
        one.halo.setColorScale(*(0.75 * (0.35 + 0.65 * clear) * shine * c for c in color), 1.0)
        one.core.setPos(lit_from)
        one.core.setScale(0.27 * far * (0.8 + 0.3 * shine + (0.2 + 0.6 * clear) * ending))
        one.core.setColorScale(*((0.06 + 0.4 * ending + 0.2 * c) * shine for c in color), 1.0)

        if near > 0.0:
            one.pool.show()
            one.pool.setPos(at.x, at.y, at.z - below + 0.03)
            one.pool.setScale(POOL * (0.8 + 0.2 * shine + 0.6 * (1.0 - near)))
            one.pool.setColorScale(*(0.55 * shine * near * near * c for c in color), 1.0)
        else:
            one.pool.hide()
        self._draw_trail(one, at, now)

    def _draw_trail(self, one: _Flying, at: Vec3, now: float) -> None:
        if not one.trail or now - one.trail[0][0] >= TRAIL_STEP:
            one.trail.appendleft((now, Vec3(at)))
        while one.trail and now - one.trail[-1][0] > TRAIL_TIME:
            one.trail.pop()
        if one.ribbon is not None:
            one.ribbon.removeNode()
            one.ribbon = None
        points = [(now, at), *one.trail]
        if (points[-1][1] - at).length() < 0.15:
            return  # it lies still
        eye = self._camera.getPos(self._parent)
        mesh, none, edges = Mesh("grenade_trail"), (0.0, 0.0, 0.0), []
        for i, (when, spot) in enumerate(points):
            along = points[max(0, i - 1)][1] - points[min(len(points) - 1, i + 1)][1]
            side = along.cross(eye - spot)
            if side.lengthSquared() < 1e-9:
                side = Vec3(0, 0, 1)
            side.normalize()
            left = max(0.0, 1.0 - (now - when) / TRAIL_TIME)
            edges.append((spot, side * TRAIL_WIDTH * (0.3 + 0.7 * left), tuple(0.9 * left * left * c for c in one.color)))
        for (a, wide_a, color_a), (b, wide_b, color_b) in zip(edges, edges[1:]):
            for way in (-1, 1):
                mesh.quad([a, a + wide_a * way, b + wide_b * way, b], [color_a, none, none, color_b])
        one.ribbon = _as_light(mesh.attach_to(self._parent), 29)
