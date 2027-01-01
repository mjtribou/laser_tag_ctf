"""The mini map in the corner: the arena from above, the two points, the flag, your team, and enemies while someone on it sees them.

It has two ways to show that. The whole arena always lies the same way round, with A at the top in the towns, so
that places keep their place. The round one has you in the middle and turns with you, so that ahead is up.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from panda3d.core import (
    CardMaker, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
    LineSegs, LMatrix3f, NodePath, PNMImage, SamplerState, TextNode, Texture, TextureStage, TransformState, TransparencyAttrib,
)

from game.constants import POINT_NAMES
from game.floor_plan import WALL, FloorPlan

from .canvas import FRIEND

WIDTH, TALLEST = 0.62, 0.52  # of half the screen's height
RADIUS = 0.25  # of the round one
NEAREST, FARTHEST, STEP = 10.0, 60.0, 5.0  # metres from the middle to the edge of the round one
MARGIN, EDGE = 0.03, 0.012
WALLS = (0.04, 0.05, 0.10, 0.55)
LOW, HIGH = (0.36, 0.41, 0.51), (0.80, 0.84, 0.90)  # the colours of the lowest and the highest ground
FADES = 3.0  # seconds after which an enemy nobody sees any more is gone. The server sends no older ones
FLAG_COLOUR = (1.0, 0.84, 0.25, 1.0)
ROBOT, PERSON, YOU = 0.017, 0.023, 0.026
ON_TOP = "gui-popup"  # drawn after everything else on the screen


def ground_colour(floor: int, low: int, high: int) -> Tuple[float, float, float]:
    share = (floor - low) / max(4, high - low)
    return tuple(a + (b - a) * share for a, b in zip(LOW, HIGH))


def enemies_known(snapshot: Mapping[str, Any], team: Optional[int]) -> Dict[int, Tuple[float, float, float]]:
    """Return where to show enemies: number -> x, y and for how long nobody has seen them. Those who only watch the match see everyone."""
    if team is None:
        return {p["pid"]: (p["x"], p["y"], 0.0) for p in snapshot.get("players", []) if p.get("alive")}
    alive = {p["pid"] for p in snapshot.get("players", []) if p.get("alive") and p.get("team") != team}
    return {int(pid): (x, y, age) for pid, x, y, age in snapshot.get("seen") or [] if pid in alive and age < FADES}


def flag_shown(flag: Mapping[str, Any], snapshot: Mapping[str, Any], team: Optional[int], enemies: Mapping[int, Any]) -> bool:
    """Return whether to show a flag. One that an enemy carries is where they are, which you may not know."""
    carrier = next((p for p in snapshot.get("players", []) if p["pid"] == flag.get("carried_by")), None)
    if float(flag.get("back_in", 0.0)) > 0.0:
        return False
    return carrier is None or team is None or carrier.get("team") == team or enemies.get(carrier["pid"], (0, 0, FADES))[2] < 0.5


def _fan(points: Sequence[Tuple[float, float]], textured: bool = False) -> NodePath:
    """Return a flat shape around the origin. On a texture, its places go from -1 to 1."""
    data = GeomVertexData("shape", GeomVertexFormat.getV3t2() if textured else GeomVertexFormat.getV3(), Geom.UHStatic)
    write, triangles = GeomVertexWriter(data, "vertex"), GeomTriangles(Geom.UHStatic)
    paint = GeomVertexWriter(data, "texcoord") if textured else None
    size = max(max(abs(x), abs(y)) for x, y in points)
    for x, y in ((0.0, 0.0), *points):
        write.addData3(x, 0, y)
        if paint is not None:
            paint.addData2(x / size, y / size)
    for i in range(len(points)):
        triangles.addVertices(0, i + 1, (i + 1) % len(points) + 1)
    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode("shape")
    node.addGeom(geom)
    path = NodePath(node)
    path.setTwoSided(True)
    return path


def _circle(radius: float, corners: int = 16) -> List[Tuple[float, float]]:
    return [(radius * math.cos(math.tau * i / corners), radius * math.sin(math.tau * i / corners)) for i in range(corners)]


def turned(dx: float, dy: float, yaw: float) -> Tuple[float, float]:
    """Return how far to the right and ahead something is of someone who looks along ``yaw``, in degrees."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return dx * c + dy * s, dy * c - dx * s


def _pointer(size: float) -> List[Tuple[float, float]]:
    """A dot with a nose, that points up."""
    r = 0.62 * size
    return [(0.0, 1.25 * size), *((-r * math.sin(a), r * math.cos(a)) for a in (math.radians(45 + 15 * i) for i in range(19)))]


class MiniMap:
    def __init__(self, parent: NodePath, plan: FloorPlan, points: Sequence[Sequence[float]], colours: Mapping[int, Sequence[float]], around: bool = False, reach: float = 25.0) -> None:
        self._plan, self._colours, self._points = plan, colours, points
        self._scale = min(WIDTH / plan.width, TALLEST / plan.height)  # of the screen, for a cell
        self._view = (0.0, 0.0, 0.0)  # what the round one is around: x, y and yaw
        self.around, self.reach = around, min(FARTHEST, max(NEAREST, float(reach)))
        self.root = parent.attachNewNode("mini-map")
        self.root.setPos(MARGIN + EDGE, 0, -MARGIN - EDGE)
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self._whole, self._round = self.root.attachNewNode("whole"), self.root.attachNewNode("round")
        self._draw_ground()
        self._letters = []
        for i in range(min(len(points), len(POINT_NAMES))):
            spot = self.root.attachNewNode("point")
            self._letters.append(spot)
            _fan(_circle(0.034)).reparentTo(spot)
            spot.setColor(0.05, 0.06, 0.12, 0.85)
            text = TextNode("name")
            text.setText(POINT_NAMES[i])
            text.setAlign(TextNode.ACenter)
            letter = spot.attachNewNode(text)
            letter.setScale(0.055)
            letter.setZ(-0.018)
            letter.setColor(1, 1, 1, 1, 1)
        self._robots: Dict[int, Tuple[NodePath, Any]] = {}
        self._flags: Dict[Any, NodePath] = {}
        self._gadgets: List[NodePath] = []
        self._choose()

    @property
    def width(self) -> float:
        return 2.0 * RADIUS if self.around else self._plan.width * self._scale

    @property
    def height(self) -> float:
        return 2.0 * RADIUS if self.around else self._plan.height * self._scale

    def switch(self) -> None:
        """Go from the whole arena to the round one, or back."""
        self.around = not self.around
        self._choose()

    def zoom(self, steps: int) -> None:
        """Show more of the surroundings, or less if ``steps`` is negative."""
        self.reach = min(FARTHEST, max(NEAREST, self.reach + steps * STEP))
        self._choose()

    def _choose(self) -> None:
        self._whole.hide() if self.around else self._whole.show()
        self._round.show() if self.around else self._round.hide()
        self._put_points()

    def _put_points(self) -> None:
        for letter, point in zip(self._letters, self._points):
            x, y, _ = self._place(point[0], point[1])
            letter.setPos(x, 0, y)

    def _draw_ground(self) -> None:
        plan, (low, high) = self._plan, self._plan.heights()
        image = PNMImage(plan.width, plan.height, 4)
        image.fill(*WALLS[:3])
        image.alphaFill(WALLS[3])
        for y, row in enumerate(plan.floors):
            for x, floor in enumerate(row):
                if floor != WALL:
                    image.setXel(x, plan.height - 1 - y, *ground_colour(floor, low, high))
                    image.setAlpha(x, plan.height - 1 - y, 0.8)
        texture = Texture("mini-map")
        texture.load(image)
        texture.setMagfilter(SamplerState.FT_nearest)
        texture.setMinfilter(SamplerState.FT_linear)
        texture.setWrapU(SamplerState.WM_border_color)
        texture.setWrapV(SamplerState.WM_border_color)
        texture.setBorderColor(WALLS)
        width, height = plan.width * self._scale, plan.height * self._scale
        edge = CardMaker("edge")
        edge.setFrame(-EDGE, width + EDGE, -height - EDGE, EDGE)
        self._whole.attachNewNode(edge.generate()).setColor(0.04, 0.05, 0.10, 0.45)
        ground = CardMaker("ground")
        ground.setFrame(0, width, -height, 0)
        self._whole.attachNewNode(ground.generate()).setTexture(texture)
        rim = _fan(_circle(RADIUS + EDGE, 48))
        rim.setColor(0.04, 0.05, 0.10, 0.45)
        line = LineSegs("line")
        line.setThickness(2.0)
        line.setColor(0.85, 0.88, 0.95, 0.7)
        for x, y in (*_circle(RADIUS, 48), (RADIUS, 0.0)):
            line.drawTo(x, 0, y)
        self._disc = _fan(_circle(RADIUS, 48), textured=True)
        self._disc.setTexture(texture)
        for part in (rim, self._disc, NodePath(line.create())):
            part.reparentTo(self._round)
            part.setPos(RADIUS, 0, -RADIUS)

    def _turn_ground(self) -> None:
        """Move the picture under the round one, so that the right part of it shows."""
        plan, (x, y, yaw) = self._plan, self._view
        c, s, reach = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), self.reach / plan.cube
        self._disc.setTexTransform(TextureStage.getDefault(), TransformState.makeMat3(LMatrix3f(
            c * reach / plan.width, s * reach / plan.height, 0,
            -s * reach / plan.width, c * reach / plan.height, 0,
            (x / plan.cube - plan.low_x) / plan.width, (y / plan.cube - plan.low_y) / plan.height, 1,
        )))

    def _place(self, x: float, y: float) -> Tuple[float, float, bool]:
        """Return where to draw what is at a place, and whether that is on the map. What is not, goes to its edge."""
        plan = self._plan
        if self.around:
            right, ahead = turned(x - self._view[0], y - self._view[1], self._view[2])
            far = math.hypot(right, ahead) / self.reach
            size = RADIUS / self.reach / max(1.0, far)
            return RADIUS + right * size, ahead * size - RADIUS, far <= 1.0
        across, up = (x / plan.cube - plan.low_x) * self._scale, (y / plan.cube - plan.low_y) * self._scale
        return min(max(across, 0.0), self.width), min(max(up, 0.0), self.height) - self.height, True

    def _robot(self, pid: int, team: int, you: bool, facing: bool, friend: bool = False) -> NodePath:
        """Return the mark for a robot. It is made again when what it should look like changes."""
        look = (team, you, facing, friend)
        node, was = self._robots.get(pid, (None, None))
        if was != look:
            if node is not None:
                node.removeNode()
            node = self.root.attachNewNode("robot")
            size = YOU if you else PERSON if friend else ROBOT
            shape = _pointer if facing else lambda s: _circle(0.8 * s)
            edge = _fan(shape(1.4 * size))
            edge.setColor(1, 1, 1, 1) if you or friend else edge.setColor(0.03, 0.03, 0.08, 1)
            edge.reparentTo(node)
            inner = _fan(shape(size))
            inner.setColor(*(FRIEND if friend else self._colours[team]))
            inner.reparentTo(node)
            node.setBin(ON_TOP, 20 if you else 15 if friend else 10)
            self._robots[pid] = node, look
        return node

    def update(self, snapshot: Mapping[str, Any], team: Optional[int], you: Optional[int], view: Tuple[float, float, float], playing: bool = False) -> None:
        """Show who is where.

        ``you`` is yourself, or whom you watch. ``view`` is the middle of the round map, and which way is up
        there. If you are ``playing`` that is where you are, which the server hears of later.
        """
        shown = set()
        self._view = view
        if self.around:
            self._turn_ground()
            self._put_points()
        enemies = enemies_known(snapshot, team)
        for p in snapshot.get("players", []):
            pid = p["pid"]
            ours = team is None or p["team"] == team
            if not p.get("alive") or not (ours or pid in enemies):
                continue
            x, y, age = (p["x"], p["y"], 0.0) if ours or enemies[pid][2] < 0.25 else enemies[pid]
            yaw = p["yaw"]
            if playing and pid == you:
                x, y, yaw = view
            across, up, on_map = self._place(x, y)
            if not on_map:
                continue
            node = self._robot(pid, p["team"], pid == you, ours, ours and team is not None and bool(p.get("human")) and not (playing and pid == you))
            node.setPos(across, 0, up)
            if ours:
                node.setR((view[2] if self.around else 0.0) - yaw)
            node.setAlphaScale(max(0.15, 1.0 - age / FADES))
            shown.add(pid)
        for pid in set(self._robots) - shown:
            self._robots.pop(pid)[0].removeNode()
        self._show_gadgets(snapshot, team)
        for flag in snapshot.get("flags", []):
            node = self._flags.get(flag.get("team"))
            if node is None:
                node = self._flags[flag.get("team")] = self.root.attachNewNode("flag")
                for size, colour in ((1.35, (0.03, 0.03, 0.08, 1)), (1.0, FLAG_COLOUR)):
                    part = _fan([(size * x, size * z) for x, z in ((0, 0.022), (0.022, 0), (0, -0.022), (-0.022, 0))])
                    part.setColor(*colour)
                    part.reparentTo(node)
                node.setBin(ON_TOP, 30)
            if flag_shown(flag, snapshot, team, enemies):
                node.show()
                # Beside whoever has it, so that both can be seen.
                x, z, on_map = self._place(flag["x"], flag["y"])
                node.setPos(x, 0, z + (0.03 if on_map and flag.get("carried_by") is not None else 0.0))
            else:
                node.hide()

    def _show_gadgets(self, snapshot: Mapping[str, Any], team: Optional[int]) -> None:
        """Show smoke, and your own team's sensors with how far they reach."""
        for node in self._gadgets:
            node.removeNode()
        self._gadgets.clear()
        metre = RADIUS / self.reach if self.around else self._scale / self._plan.cube
        sensors = [s for s in snapshot.get("sensors") or [] if team is None or s["team"] == team]
        smoke = [c for c in snapshot.get("smoke") or [] if c["of"] - c["age"] > 0.5]
        discs = [(c, c["r"] + grow / metre, colour) for grow, colour in ((0.006, (0.95, 0.97, 1.0, 1.0)), (0.0, (0.0, 0.0, 0.0, 1.0))) for c in smoke]
        discs += [(s, s["reach"], (*tuple(self._colours[s["team"]])[:3], 0.45 if s["sees"] else 0.2)) for s in sensors] + [(s, 0.012 / metre, (0.35, 0.95, 0.60, 1.0)) for s in sensors]
        for at, size, colour in discs:
            x, y, on_map = self._place(at["x"], at["y"])
            across, up = at["x"] / self._plan.cube - self._plan.low_x, at["y"] / self._plan.cube - self._plan.low_y
            if on_map and 0 <= across <= self._plan.width and 0 <= up <= self._plan.height:  # some are thrown out of the arena
                node = _fan(_circle(size * metre, 20))
                node.reparentTo(self.root, -1)  # before the marks, as this bin goes by the order in the scene
                node.setPos(x, 0, y)
                node.setColor(*colour)
                node.setBin(ON_TOP, 0)
                self._gadgets.append(node)

    def remove(self) -> None:
        self.root.removeNode()
