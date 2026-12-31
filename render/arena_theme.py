"""Arena look: lights, fog, sky, and glowing trim generated from the map."""
from __future__ import annotations

import json
import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    BitMask32,
    CompassEffect,
    DirectionalLight,
    Fog,
    Geom,
    GeomNode,
    GeomPoints,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Vec3,
)

Cell = Tuple[int, int, int]
Point = Tuple[float, float, float]
Color = Sequence[float]
# Two ends of a run of block edges, the outward direction, and the trim colour name.
Edge = Tuple[Point, Point, Tuple[int, int], str]

NEUTRAL_HALF_WIDTH = 8.0  # metres either side of the centre line without a team


def load_theme(name: str, path: str = "configs/themes.json") -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        themes = json.load(handle)
    if name not in themes:
        print(f"[theme] unknown theme '{name}', using 'night' (available: {', '.join(themes)})")
        name = "night"
    return themes[name]


def make_glow(np: NodePath) -> NodePath:
    """Draw ``np`` at full brightness regardless of lights and fog."""
    np.setShaderOff(10)
    np.setLightOff(10)
    np.setFogOff(10)
    np.setMaterialOff(10)
    return np


def side_of(x: float) -> str:
    if abs(x) < NEUTRAL_HALF_WIDTH:
        return "neutral"
    return "red" if x < 0 else "blue"


# ---------- Lights ----------
SHADOW_CAMERAS = BitMask32.bit(5)  # hide things from these to stop them casting shadows


def apply_lighting(render: NodePath, theme: Dict[str, Any], bounds: Sequence[float], shadows: bool = True) -> None:
    """Add the theme's lights and fog. ``bounds`` is the map's x and y size."""
    radius = 0.5 * math.hypot(bounds[0], bounds[1]) + 5.0
    for index, spec in enumerate(theme["lights"]):
        light = DirectionalLight(f"theme_light_{index}")
        light.setColor((*spec["color"], 1))
        np = render.attachNewNode(light)
        np.setPos(Vec3(*spec["from"]).normalized() * radius * 1.5)
        np.lookAt(0, 0, 0)
        if spec.get("shadows") and shadows:
            light.setShadowCaster(True, 4096, 4096)
            light.setCameraMask(SHADOW_CAMERAS)
            light.getLens().setFilmSize(2 * radius, 2 * radius)
            light.getLens().setNearFar(1.0, 3.0 * radius)
        render.setLight(np)
    ambient = AmbientLight("theme_ambient")
    ambient.setColor((*theme["ambient"], 1))
    render.setLight(render.attachNewNode(ambient))
    fog = Fog("theme_fog")
    fog.setColor(*theme["fog"]["color"])
    fog.setExpDensity(float(theme["fog"]["density"]))
    render.setFog(fog)


# ---------- Geometry helpers ----------
class Mesh:
    def __init__(self, name: str) -> None:
        self._vdata = GeomVertexData(name, GeomVertexFormat.getV3c4(), Geom.UHStatic)
        self._vertex = GeomVertexWriter(self._vdata, "vertex")
        self._color = GeomVertexWriter(self._vdata, "color")
        self._tris = GeomTriangles(Geom.UHStatic)
        self._points = GeomPoints(Geom.UHStatic)
        self._name = name
        self._count = 0

    def _add(self, point: Point, color: Color) -> int:
        self._vertex.addData3(*point)
        self._color.addData4(color[0], color[1], color[2], color[3] if len(color) > 3 else 1.0)
        self._count += 1
        return self._count - 1

    def quad(self, points: Sequence[Point], colors: Sequence[Color]) -> None:
        a, b, c, d = (self._add(p, col) for p, col in zip(points, colors))
        self._tris.addVertices(a, b, c)
        self._tris.addVertices(a, c, d)

    def point(self, point: Point, color: Color) -> None:
        self._points.addVertex(self._add(point, color))

    def attach_to(self, parent: NodePath) -> NodePath:
        node = GeomNode(self._name)
        for prim in (self._tris, self._points):
            if prim.getNumVertices():
                geom = Geom(self._vdata)
                geom.addPrimitive(prim)
                node.addGeom(geom)
        np = parent.attachNewNode(node)
        np.setTwoSided(True)
        return make_glow(np)


# ---------- Sky ----------
def make_sky(camera: NodePath, render: NodePath, theme: Dict[str, Any], radius: float) -> NodePath:
    """Attach a gradient dome, with optional stars, that follows the camera."""
    spec = theme["sky"]
    mesh = Mesh("sky")

    def at(azimuth: float, elevation: float) -> Point:
        flat = radius * math.cos(elevation)
        return (flat * math.cos(azimuth), flat * math.sin(azimuth), radius * math.sin(elevation))

    bands = (
        (-1.5, 0.0, spec["below"], spec["horizon"]),
        (0.0, 0.3, spec["horizon"], spec["middle"]),
        (0.3, 1.57, spec["middle"], spec["top"]),
    )
    steps = 32
    for i in range(steps):
        a0, a1 = (2 * math.pi * k / steps for k in (i, i + 1))
        for e0, e1, c0, c1 in bands:
            mesh.quad((at(a0, e0), at(a1, e0), at(a1, e1), at(a0, e1)), (c0, c0, c1, c1))
    rng = random.Random(1)
    for _ in range(int(spec.get("stars", 0))):
        shine = rng.uniform(0.15, 1.0) ** 2
        mesh.point(at(rng.uniform(0, 2 * math.pi), math.asin(rng.uniform(0.12, 1.0))), (shine, shine, shine))
    sky = mesh.attach_to(camera)
    sky.setEffect(CompassEffect.make(render, CompassEffect.PRot))
    sky.setBin("background", 0)
    # Smoothing the stars turns on blending, which can stay on and fade whatever is drawn next.
    sky.setAntialias(AntialiasAttrib.M_none)
    sky.setDepthWrite(False)
    sky.setDepthTest(False)
    sky.setRenderModeThickness(2)
    return sky


# ---------- Trim ----------
def find_top_edges(solid: Set[Cell], cube: float) -> List[Edge]:
    """Find where the top of a block drops off, joined into the longest straight runs."""
    runs: Dict[Tuple[int, int, int, int, str], List[int]] = {}
    for x, y, z in solid:
        if (x, y, z + 1) in solid:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (x + dx, y + dy, z) in solid or (x + dx, y + dy, z + 1) in solid:
                continue
            along, across = (y, x) if dx else (x, y)
            runs.setdefault((dx, dy, across, z, side_of((x + 0.5) * cube)), []).append(along)

    edges: List[Edge] = []
    for (dx, dy, across, z, side), cells in sorted(runs.items()):
        cells.sort()
        face = (across + (1 if dx + dy > 0 else 0)) * cube
        top = (z + 1) * cube
        start = previous = cells[0]
        for cell in cells[1:] + [None]:
            if cell is not None and cell == previous + 1:
                previous = cell
                continue
            a, b = start * cube, (previous + 1) * cube
            ends = ((face, a, top), (face, b, top)) if dx else ((a, face, top), (b, face, top))
            edges.append((ends[0], ends[1], (dx, dy), side))
            start = previous = cell
    return edges


def ground_height(solid: Set[Cell], cube: float, x: float, y: float, z: float) -> float:
    """Return the first walkable surface at or above ``z``."""
    ix, iy = math.floor(x / cube), math.floor(y / cube)
    start = math.floor(z / cube) - 1
    for iz in range(start, start + 32):
        if (ix, iy, iz) in solid and (ix, iy, iz + 1) not in solid:
            return (iz + 1) * cube
    return z


def make_trim(
    parent: NodePath,
    solid: Set[Cell],
    cube: float,
    theme: Dict[str, Any],
    rings: Iterable[Tuple[Point, float, str]] = (),
    only: str = "",
) -> NodePath:
    """Attach glowing strips along block edges, and rings of (centre, radius, colour name).

    The strips show whose side it is, unless ``only`` names a colour. If the theme does not have that, there are none.
    """
    colors = theme["trim"]
    mesh = Mesh("trim")
    gap = 0.015  # keeps strips clear of the surface so they do not flicker
    for (ax, ay, top), (bx, by, _), (dx, dy), side in find_top_edges(solid, cube) if not only or only in colors else ():
        ox, oy = dx * gap, dy * gap
        low, high = top - 0.17, top - 0.08
        mesh.quad(
            ((ax + ox, ay + oy, low), (bx + ox, by + oy, low), (bx + ox, by + oy, high), (ax + ox, ay + oy, high)),
            [colors[only or side]] * 4,
        )
    steps = 48
    for (cx, cy, cz), radius, side in rings:
        # There may be a pillar in the middle, so look around it as well.
        around = [(0.0, 0.0), *((0.6 * radius * dx, 0.6 * radius * dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))]
        z = min(ground_height(solid, cube, cx + dx, cy + dy, cz) for dx, dy in around) + gap
        for inner, outer in ((radius - 0.12, radius), (radius + 0.18, radius + 0.23)):
            for i in range(steps):
                (c0, s0), (c1, s1) = (
                    (math.cos(2 * math.pi * k / steps), math.sin(2 * math.pi * k / steps)) for k in (i, i + 1)
                )
                mesh.quad(
                    (
                        (cx + inner * c0, cy + inner * s0, z),
                        (cx + outer * c0, cy + outer * s0, z),
                        (cx + outer * c1, cy + outer * s1, z),
                        (cx + inner * c1, cy + inner * s1, z),
                    ),
                    [colors[side]] * 4,
                )
    return mesh.attach_to(parent)
