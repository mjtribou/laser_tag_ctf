"""Launch pads and portals: glowing, moving, and flashing when used."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from panda3d.core import ColorBlendAttrib, NodePath

from game.constants import PAD_RADIUS, PORTAL_RADIUS
from render.arena_theme import Mesh

PAD_COLOR = (0.45, 1.0, 0.08)
# One colour for each pair of portals. None of them could be mistaken for a team.
PORTAL_COLORS = ((0.6, 0.12, 1.0), (0.05, 1.0, 0.5), (1.0, 0.15, 0.65), (0.85, 0.85, 1.0))
SIDES = 24
RISING_RINGS = 3
RISE_SECONDS = 1.1
FLASH_SECONDS = 0.45


def _additive(np: NodePath) -> NodePath:
    np.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha, ColorBlendAttrib.O_one))
    np.setDepthWrite(False)
    np.setBin("fixed", 10)
    return np


def _ring(parent: NodePath, inner: float, outer: float, color: Sequence[float], alpha: float = 1.0) -> NodePath:
    mesh = Mesh("ring")
    for i in range(SIDES):
        a, b = 2 * math.pi * i / SIDES, 2 * math.pi * (i + 1) / SIDES
        corners = [(r * math.cos(t), r * math.sin(t), 0.0) for r, t in ((inner, a), (outer, a), (outer, b), (inner, b))]
        mesh.quad(corners, [(*color, alpha)] * 4)
    return _additive(mesh.attach_to(parent))


def _swirl(parent: NodePath, radius: float, height: float, color: Sequence[float]) -> NodePath:
    """A column of light with bands winding up it, fading out at the top."""
    mesh = Mesh("swirl")
    layers = 10
    for i in range(SIDES):
        for j in range(layers):
            points, colors = [], []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                angle, up = 2 * math.pi * (i + di) / SIDES, (j + dj) / layers
                band = max(0.0, math.sin(3 * angle - 5.0 * up)) ** 2
                points.append((radius * math.cos(angle), radius * math.sin(angle), height * up))
                colors.append((*color, (0.08 + 0.6 * band) * (1.0 - up)))
            mesh.quad(points, colors)
    return _additive(mesh.attach_to(parent))


class ArenaProps:
    def __init__(self, render: NodePath, mapdata: Any) -> None:
        self._root = render.attachNewNode("arena-props")
        self._rising: List[Tuple[NodePath, float, float]] = []  # ring, height reached, head start
        self._swirls: List[NodePath] = []
        self._flashes: List[Tuple[NodePath, float]] = []  # ring, time it began
        self._colors: Dict[Tuple[float, float, float], Sequence[float]] = {}
        self._last_snapshot: Optional[float] = None
        for pad in mapdata.pads:
            self._add_pad(pad)
        for i, portal in enumerate(mapdata.portals):
            for end in (portal.a, portal.b):
                self._add_portal(end, PORTAL_COLORS[i % len(PORTAL_COLORS)])

    def _at(self, pos: Sequence[float]) -> NodePath:
        np = self._root.attachNewNode("prop")
        np.setPos(pos[0], pos[1], pos[2] + 0.03)
        return np

    def _add_pad(self, pad: Any) -> None:
        base = self._at(pad.pos)
        _ring(base, 0.78 * PAD_RADIUS, PAD_RADIUS, PAD_COLOR)
        _ring(base, 0.0, 0.3 * PAD_RADIUS, PAD_COLOR, 0.8)
        for i in range(RISING_RINGS):
            ring = _ring(base, 0.6 * PAD_RADIUS, 0.72 * PAD_RADIUS, PAD_COLOR)
            self._rising.append((ring, 0.2 * pad.speed, i / RISING_RINGS))

    def _add_portal(self, pos: Sequence[float], color: Sequence[float]) -> None:
        base = self._at(pos)
        _ring(base, 0.82 * PORTAL_RADIUS, 1.1 * PORTAL_RADIUS, color)
        _ring(base, 0.0, 0.82 * PORTAL_RADIUS, color, 0.25)
        self._swirls.append(_swirl(base, PORTAL_RADIUS, 2.6, color))
        self._colors[tuple(round(v, 1) for v in pos)] = color

    def update(self, now: float, snapshot: Optional[Dict[str, Any]] = None) -> None:
        """Move everything on, and flash the pads and portals the snapshot says were used."""
        for ring, height, start in self._rising:
            phase = (now / RISE_SECONDS + start) % 1.0
            ring.setZ(height * phase)
            ring.setColorScale(1, 1, 1, 0.8 * (1.0 - phase))
        for swirl in self._swirls:
            swirl.setH(-140.0 * now % 360.0)

        if snapshot is not None and snapshot.get("time") != self._last_snapshot:
            self._last_snapshot = snapshot.get("time")
            for effect in snapshot.get("effects", ()):
                pos = (effect["x"], effect["y"], effect["z"])
                color = self._colors.get(tuple(round(v, 1) for v in pos), PAD_COLOR)
                self._flashes.append((_ring(self._at(pos), 0.7, 1.0, color), now))
        for flash in list(self._flashes):
            ring, began = flash
            age = (now - began) / FLASH_SECONDS
            if age >= 1.0:
                ring.getParent().removeNode()
                self._flashes.remove(flash)
            else:
                ring.setScale(1.0 + 2.0 * age)
                ring.setColorScale(1, 1, 1, 1.0 - age)
