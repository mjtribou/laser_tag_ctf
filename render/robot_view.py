"""A robot that turns slowly in a picture, to show in the menu how yours looks."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from panda3d.core import AmbientLight, Camera, DirectionalLight, NodePath, PerspectiveLens, Texture

from game.blasters import USUAL
from game.hats import choose_hat

from .blaster_model import BlasterModels
from .hats import HatRack
from .robot_skin import RobotSkin

SECONDS = 9.0  # for a whole turn


class RobotView:
    def __init__(self, app: Any, wide: int = 760, high: int = 980) -> None:
        import simplepbr
        self._app = app
        self._models, self._skin, self._hats, self._blasters = app.loader.loadModel("models/robot_textured.glb"), RobotSkin(), HatRack(app.loader), BlasterModels(app.loader)
        self._buffer = app.win.makeTextureBuffer("robot", wide, high, to_ram=False)
        self._buffer.setClearColor((0.055, 0.055, 0.105, 1))
        self._buffer.setSort(-20)
        self._scene = NodePath("robot-scene")
        lens = PerspectiveLens()
        lens.setAspectRatio(wide / high)
        lens.setMinFov(21.0)
        self._camera = self._scene.attachNewNode(Camera("robot-camera", lens))
        self._buffer.makeDisplayRegion().setCamera(self._camera)
        sky = AmbientLight("sky")
        sky.setColor((0.55, 0.55, 0.75, 1))
        self._scene.setLight(self._scene.attachNewNode(sky))
        for color, way in (((3.4, 3.2, 3.0, 1), (-35, -35, 0)), ((1.2, 1.3, 2.2, 1), (130, -10, 0))):
            lamp = DirectionalLight("lamp")
            lamp.setColor(color)
            path = self._scene.attachNewNode(lamp)
            path.setHpr(*way)
            self._scene.setLight(path)
        self._pipeline = simplepbr.init(render_node=self._scene, window=self._buffer, camera_node=self._camera, use_normal_maps=True, msaa_samples=4, exposure=-0.5)
        self._pivot = self._scene.attachNewNode("pivot")
        self._robot: Any = None
        self._heading, self._time = 25.0, 0.0
        self.near = False  # show the blaster from close by
        self._nearness = 0.0

    @property
    def picture(self) -> Texture:
        return self._buffer.getTexture()

    def show(self, name: str, look: Mapping[str, str], color: Sequence[float]) -> None:
        """Dress the robot like this."""
        if self._robot is not None:
            self._robot.removeNode()
        self._robot = self._models.copyTo(self._pivot)
        low, high = self._robot.getTightBounds(self._pivot)
        self._robot.setZ(-0.5 * (low.z + high.z))
        self._skin.apply(self._robot, color, look)
        self._blasters.fit(self._robot.find("**/Blaster"), USUAL, color, look)
        self._hats.attach(self._robot.find("**/Hat"), *choose_hat(name, {}, look), color)

    def update(self, dt: float) -> None:
        self._time += dt
        if self.near:  # swing to and fro with the blaster in view
            want = 272.0 + 28.0 * math.sin(self._time)
            self._heading += ((want - self._heading + 180.0) % 360.0 - 180.0) * min(1.0, 5.0 * dt)
        else:
            self._heading += 360.0 * dt / SECONDS
        self._nearness += ((1.0 if self.near else 0.0) - self._nearness) * min(1.0, 5.0 * dt)
        self._pivot.setH(self._heading)
        near = self._nearness
        self._camera.setPos(0.42 * near, -5.6 + 2.4 * near, 0.45)
        self._camera.lookAt(0.42 * near, 0, 0.05 + 0.1 * near)

    def remove(self) -> None:
        self._app.taskMgr.remove("simplepbr update")
        self._pipeline._filtermgr.cleanup()
        self._app.graphicsEngine.removeWindow(self._buffer)
        self._scene.removeNode()
