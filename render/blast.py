"""The look of a grenade going off: a flash in the middle, and a shell that grows as far as it tags."""
from __future__ import annotations

import math

from panda3d.core import (
    CullFaceAttrib, ColorBlendAttrib, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, NodePath,
)

SECONDS = 0.45
ROUND, UP = 40, 20  # pieces of the ball
SHELL, FLASH = (1.0, 0.5, 0.12), (1.0, 0.85, 0.55)


def ball() -> NodePath:
    """Return a ball with a radius of 1, brighter towards its rim as seen from the side."""
    data = GeomVertexData("ball", GeomVertexFormat.getV3(), Geom.UHStatic)
    data.setNumRows((ROUND + 1) * (UP + 1))
    vertex, faces = GeomVertexWriter(data, "vertex"), GeomTriangles(Geom.UHStatic)
    for j in range(UP + 1):
        tilt = math.pi * j / UP
        for i in range(ROUND + 1):
            turn = 2.0 * math.pi * i / ROUND
            vertex.addData3(math.sin(tilt) * math.cos(turn), math.sin(tilt) * math.sin(turn), math.cos(tilt))
    for j in range(UP):
        for i in range(ROUND):
            a, b = j * (ROUND + 1) + i, (j + 1) * (ROUND + 1) + i
            faces.addVertices(a, b, a + 1)
            faces.addVertices(a + 1, b, b + 1)
    geom = Geom(data)
    geom.addPrimitive(faces)
    node = GeomNode("ball")
    node.addGeom(geom)
    return NodePath(node)


class Blast:
    def __init__(self, parent: NodePath, pos, reach: float, now: float, glow) -> None:
        self.began, self.reach = now, reach
        self.node = parent.attachNewNode("blast")
        self.node.setPos(*pos)
        self.shell, self.flash = ball(), ball()
        for part in (self.shell, self.flash):
            part.reparentTo(self.node)
            glow(part)
            part.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd))  # it is light, so it adds to what is behind it
            part.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullNone))  # for whoever is inside
            part.setDepthWrite(False)
            part.setBin("fixed", 20)
        self.update(now)

    def update(self, now: float) -> bool:
        """Show it as it is now. Returns False once it is over."""
        age = (now - self.began) / SECONDS
        if age >= 1.0:
            self.node.removeNode()
            return False
        left = (1.0 - max(0.0, age)) ** 2
        self.shell.setScale(max(0.1, self.reach * (1.0 - (1.0 - age) ** 4)))
        self.shell.setColor(*(0.3 * left * c for c in SHELL), 1.0)
        self.flash.setScale(max(0.1, 0.22 * self.reach * (0.4 + 0.6 * left)))
        self.flash.setColor(*(0.9 * left * c for c in FLASH), 1.0)
        return True
