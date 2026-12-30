"""Shots, drawn as pulses that arrive almost at once and leave a line of light, which fades."""
from __future__ import annotations

import math
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from panda3d.core import ColorBlendAttrib, GeomVertexRewriter, LMatrix4f, NodePath, TransparencyAttrib, Vec3

from game.blasters import LONGSHOT, SCATTER, USUAL
from render.arena_theme import Mesh, make_glow

BOLT_WIDTH, TRAIL_WIDTH = 0.24, 0.12  # metres either side
WIDE = {SCATTER: 0.55, LONGSHOT: 1.7}  # how much wider the pulses of other blasters are
SPARK_SIZE, SPARK_TIME = 0.8, 0.16
FLASH_SIZE, FLASH_TIME = 0.42, 0.08  # on other robots; your own is in view_model.py
FULL_SIZE = 6.0  # metres; pulses further off are drawn wider, so that they stay easy to see, and nearer ones narrower
LEAST_WIDTH = 0.2  # of the full width, right by the eye
FIRST_STEP = 1.0 / 60.0  # seconds of travel already shown when a pulse first appears


def vivid(color: Sequence[float]) -> Sequence[float]:
    """Return a stronger version of a team colour, for light rather than paint."""
    rgb = tuple(color)[:3]
    top = max(*rgb, 1e-3)
    return tuple((c / top) ** 1.6 for c in rgb)


def _light(mesh: Mesh, parent: NodePath) -> NodePath:
    """Attach a mesh so that it adds light to what is behind it."""
    node = mesh.attach_to(parent)
    node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd))
    node.setTransparency(TransparencyAttrib.M_none)
    node.setDepthWrite(False)
    node.setBin("fixed", 40)
    return node


def make_star(name: str, parent: NodePath, color: Sequence[float], points: int = 7) -> NodePath:
    """Return a burst of light of radius 1, white in the middle, facing along Y."""
    mesh = Mesh(name)
    white, none = (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
    bright = tuple(0.35 + 0.65 * c for c in color[:3])
    for i in range(points):
        reach = 1.0 if i % 2 else 0.62
        angle, half = 2.0 * math.pi * i / points, math.pi / points

        def at(a: float, r: float) -> Sequence[float]:
            return (r * math.cos(a), 0.0, r * math.sin(a))

        # A spike, then the glow around it.
        mesh.quad([(0, 0, 0), at(angle - half, 0.3), at(angle, reach), at(angle + half, 0.3)], [white, bright, none, bright])
        mesh.quad([(0, 0, 0), at(angle - half, 0.8), at(angle, 0.8), at(angle + half, 0.8)], [tuple(0.6 * c for c in color[:3]), none, none, none])
    return _light(mesh, parent)


def _ribbon(mesh: Mesh, half: float, tail: Sequence[float], head: Sequence[float], cap: float = 0.0) -> None:
    """Add a strip from y=0 to y=1, brightest along its middle, with a tapered end."""
    none = (0.0, 0.0, 0.0)
    for side in (-half, half):
        mesh.quad([(0, 0, 0), (side, 0, 0), (side, 1, 0), (0, 1, 0)], [tail, none, none, head])
        if cap:
            mesh.quad([(0, 1, 0), (side, 1, 0), (0.4 * side, 1 + cap, 0), (0, 1 + cap, 0)], [head, none, none, none])


class _Shot(NamedTuple):
    start: Vec3
    along: Vec3
    length: float
    hit: bool
    bolt: NodePath
    trail: NodePath
    spark: Optional[NodePath]
    clock: List[float]  # seconds since it was fired
    tapers: List[float]  # how many times wider the bolt and trail are at the front than at the back
    wide: float = 1.0  # than those of the usual blaster


class Tracers:
    def __init__(self, render: NodePath, camera: NodePath, colors: Mapping[int, Sequence[float]], look: Mapping[str, Any]) -> None:
        self._speed = float(look.get("projectile_speed_mps", 1200.0))
        self._bolt_length = float(look.get("streak_length_m", 3.5))
        self._trail_length = float(look.get("trail_length_m", 60.0))
        self._fade = max(1e-3, float(look.get("fadeout_s", 0.12)))
        self._camera = camera
        self.root = make_glow(render.attachNewNode("tracers"))
        self._models = {}
        store = NodePath("tracer_models")
        for team, color in colors.items():
            glow = vivid(color)
            dim = tuple(0.45 * c for c in glow)
            bolt, trail = Mesh("bolt"), Mesh("trail")
            _ribbon(bolt, 1.0, (0.0, 0.0, 0.0), glow, cap=0.06)
            _ribbon(bolt, 0.55, (0.0, 0.0, 0.0), glow, cap=0.04)
            _ribbon(bolt, 0.3, dim, (1.0, 1.0, 1.0), cap=0.03)  # white-hot core
            # Still bright at the near end, which is most of what the shooter sees.
            _ribbon(trail, 1.0, tuple(0.45 * c for c in glow), tuple(0.8 * c for c in glow))
            _ribbon(trail, 0.35, tuple(0.2 + 0.5 * c for c in glow), tuple(0.4 + 0.6 * c for c in glow))
            self._models[team] = (_light(bolt, store), _light(trail, store), make_star("spark", store, glow, points=9))
        self.shots: List[_Shot] = []
        self._flashes: List[Tuple[NodePath, List[float]]] = []  # each with the seconds it has left

    def fire(self, team: int, start: Sequence[float], end: Sequence[float], hit: bool, age: float = 0.0, blaster: str = USUAL) -> None:
        """Show a shot fired ``age`` seconds ago."""
        start, end = Vec3(*start), Vec3(*end)
        along = end - start
        length = along.length()
        if length < 1e-3 or team not in self._models:
            return
        along /= length
        bolt, trail, spark = self._models[team]
        shot = _Shot(
            start, along, length, hit, bolt.copyTo(self.root), trail.copyTo(self.root),
            spark.copyTo(self.root) if hit else None, [max(age, FIRST_STEP)], [1.0, 1.0], WIDE.get(blaster, 1.0),
        )
        if shot.spark is not None:
            shot.spark.setPos(end - along * 0.05)  # just clear of the wall
            shot.spark.setBillboardPointEye()
            shot.spark.hide()
        self.shots.append(shot)
        self._place(shot, FIRST_STEP)

    def flash(self, team: int, muzzle: NodePath) -> None:
        """Show a robot's muzzle flash, which moves with its arm."""
        if team not in self._models:
            return
        star = self._models[team][2].copyTo(muzzle)
        star.setName("robot_flash")
        star.setBillboardPointEye()
        star.setRenderModeFilled(1)  # robots that are out are drawn as wireframes
        self._flashes.append((star, [FLASH_TIME]))
        self._grow(star, 1.0)

    def _grow(self, star: NodePath, left: float) -> None:
        far = max(1.0, star.getDistance(self._camera) / (2.0 * FULL_SIZE))
        star.setScale(self.root, FLASH_SIZE * far * (0.6 + 0.4 * left))

    def _update_flashes(self, dt: float) -> None:
        keep = []
        for star, clock in self._flashes:
            clock[0] -= dt
            if clock[0] <= 0.0 or star.getTop() != self.root.getTop():  # the robot may have left
                star.removeNode()
            else:
                self._grow(star, clock[0] / FLASH_TIME)
                keep.append((star, clock))
        self._flashes = keep

    def update(self, dt: float) -> None:
        self._update_flashes(dt)
        keep = []
        for shot in self.shots:
            shot.clock[0] += dt
            if shot.clock[0] > shot.length / self._speed + max(self._bolt_length / self._speed, self._fade, SPARK_TIME):
                for node in (shot.bolt, shot.trail, shot.spark):
                    if node is not None:
                        node.removeNode()
            else:
                keep.append(shot)
                self._place(shot, dt)
        self.shots = keep

    def _place(self, shot: _Shot, dt: float) -> None:
        travelled = shot.clock[0] * self._speed
        since_hit = shot.clock[0] - shot.length / self._speed
        # Cover at least the ground crossed since the last frame, so that no pulse skips past unseen.
        head = min(shot.length, travelled)
        bolt = max(self._bolt_length, self._speed * dt)
        eye = self._camera.getPos(self.root)
        bolt_tail = max(0.0, travelled - bolt)
        if head - bolt_tail > 0.01:
            self._stretch(shot, 0, bolt_tail, head, BOLT_WIDTH * shot.wide, eye)
            shot.bolt.show()
        else:
            shot.bolt.hide()  # all of it has arrived
        # The line stays where it is once the pulse has landed, and fades.
        left = 1.0 - max(0.0, since_hit) / self._fade
        if left > 0.0:
            self._stretch(shot, 1, max(0.0, head - self._trail_length), head, TRAIL_WIDTH * shot.wide, eye)
            shot.trail.setColorScale(left, left, left, 1.0)
            shot.trail.show()
        else:
            shot.trail.hide()
        if shot.spark is not None and since_hit >= 0.0:
            left = 1.0 - since_hit / SPARK_TIME
            if left > 0.0:
                shot.spark.show()
                far = max(1.0, (eye - shot.spark.getPos()).length() / (2.0 * FULL_SIZE))
                shot.spark.setScale(SPARK_SIZE * shot.wide * far * (0.5 + 0.5 * left))
                shot.spark.setColorScale(left, left, left, 1.0)
            else:
                shot.spark.hide()

    @staticmethod
    def _stretch(shot: _Shot, which: int, tail: float, head: float, width: float, eye: Vec3) -> None:
        """Lay the bolt (0) or trail (1) along part of a shot's path, facing the eye.

        Each end is as wide as its own distance calls for. Your own shots start
        right by the eye, and would fill the screen if they were wide all along.
        """
        node = (shot.bolt, shot.trail)[which]
        at, along = shot.start + shot.along * tail, shot.along * (head - tail)
        near, far = (max(LEAST_WIDTH, (eye - p).length() / FULL_SIZE) for p in (at, at + along))
        width *= near
        taper = far / near
        if abs(taper / shot.tapers[which] - 1.0) > 0.03:
            for geom in node.node().modifyGeoms():
                across = GeomVertexRewriter(geom.modifyVertexData(), "vertex")
                while not across.isAtEnd():
                    x, y, z = across.getData3()
                    across.setData3(x * taper / shot.tapers[which] if y > 0.5 else x, y, z)
            shot.tapers[which] = taper
        side = shot.along.cross(eye - at)
        if side.lengthSquared() < 1e-9:
            side = shot.along.cross(Vec3(0, 0, 1)) or Vec3(1, 0, 0)
        side.normalize()
        up = side.cross(shot.along)
        side *= width
        node.setMat(LMatrix4f(
            side.x, side.y, side.z, 0, along.x, along.y, along.z, 0, up.x, up.y, up.z, 0, at.x, at.y, at.z, 1
        ))
