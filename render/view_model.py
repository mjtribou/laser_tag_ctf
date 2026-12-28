"""The arm blaster you see in first person: the robot's own right arm, hung from the camera."""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple

from panda3d.core import DepthOffsetAttrib, NodePath, Point3, PointLight, Vec3

from render.arena_theme import SHADOW_CAMERAS
from render.robot_skin import RobotSkin
from render.tracers import make_star, vivid

# Where the shoulder sits, from the eye: right, forward, up, in metres.
SHOULDER = Vec3(0.27, 0.12, -0.25)
AIM = (4.0, 3.0)  # degrees in and up, so that the barrel points at the crosshair
NEAREST = 0.05  # share of the depth range kept for the arm, so that walls never cut into it

KICK_BACK, KICK_UP = 0.12, 1.2  # metres and degrees for one shot: mostly straight back
KICK_FADE = 14.0  # per second
KICK_MOST = 1.4  # shots' worth, when firing without a break
FLASH_TIME = 0.05
FLASH_SIZE = 0.13
# The light the flash casts on the arm. From the muzzle it sits up and towards the
# crosshair, so that it catches the sides of the barrel you can see.
LIGHT_AT = Vec3(-0.07, 0.0, 0.07)
LIGHT_TIME = 0.1  # a little longer than the flash, as if the metal glowed on
LIGHT_POWER = 9.0
LIGHT_FALLOFF = (1.0, 0.0, 30.0)  # so that it is strongest at the tip
TURN_LAG, TURN_MOST = 0.012, 3.5  # degrees behind for each degree a second, and at most


class BlasterView:
    def __init__(self, camera: NodePath, robot: NodePath, skin: RobotSkin) -> None:
        self._skin = skin
        self.root = camera.attachNewNode("view_model")
        self.root.setAttrib(DepthOffsetAttrib.make(0, 0.0, NEAREST))
        self.root.hide(SHADOW_CAMERAS)
        shoulder = robot.find("**/Shoulder.R")
        if shoulder.isEmpty():
            raise ValueError("the robot model has no right arm")
        self._arm = shoulder.copyTo(self.root)
        self._arm.setMat(shoulder.getMat(robot))
        self._arm.setPos(0, 0, 0)
        self._muzzle = self._arm.find("**/Blaster")
        self._flash: Optional[NodePath] = None
        self._light = self.root.attachNewNode(PointLight("muzzle_light"))
        self._light.node().setAttenuation(LIGHT_FALLOFF)
        self._light.node().setColor((0, 0, 0, 1))
        self._arm.setLight(self._light)  # always on, but dark until a shot, and only for the arm
        self._light_left = 0.0
        self._color: Optional[Tuple[float, ...]] = None
        self._kick = self._flash_left = self._stride = self._speed = 0.0
        self._lag = [0.0, 0.0]
        self._last: Optional[Tuple[float, float, Tuple[float, ...]]] = None
        self.hide()

    # ---------- What happens to it ----------
    def paint(self, color: Sequence[float]) -> None:
        """Take a team's colours."""
        color = tuple(color)[:3]
        if color == self._color:
            return
        self._color = color
        self._skin.apply(self._arm, color)
        if self._flash is not None:
            self._flash.removeNode()
        self._flash = make_star("muzzle_flash", self.root, vivid(color))
        self._flash.hide()

    def fire(self) -> None:
        self._kick = min(KICK_MOST, self._kick + 1.0)
        self._flash_left, self._light_left = FLASH_TIME, LIGHT_TIME
        if self._flash is not None:
            self._flash.setR(random.uniform(0.0, 360.0))

    def hide(self) -> None:
        self.root.hide()
        self._kick = self._flash_left = self._light_left = 0.0
        self._last = None

    @property
    def visible(self) -> bool:
        return not self.root.isHidden()

    def muzzle(self, render: NodePath) -> Point3:
        """Return where shots appear to come from."""
        return self._muzzle.getPos(render)

    # ---------- Every frame ----------
    def update(self, dt: float, yaw: float, pitch: float, position: Sequence[float]) -> None:
        self.root.show()
        dt = max(1e-4, min(dt, 0.1))
        yaw_before, pitch_before, before = self._last or (yaw, pitch, position)
        self._last = (yaw, pitch, tuple(position))

        # Trail a little behind quick turns.
        ease = 1.0 - math.exp(-12.0 * dt)
        for i, turn in enumerate(((yaw - yaw_before + 180.0) % 360.0 - 180.0, pitch - pitch_before)):
            want = max(-TURN_MOST, min(TURN_MOST, -TURN_LAG * turn / dt))
            self._lag[i] += (want - self._lag[i]) * ease
        # Rock gently with the wheels.
        speed = min(8.0, math.hypot(position[0] - before[0], position[1] - before[1]) / dt)
        self._speed += (speed - self._speed) * ease
        self._stride += self._speed * dt * 1.6
        rock = self._speed / 8.0

        self._kick *= math.exp(-KICK_FADE * dt)
        self.root.setPos(
            SHOULDER
            + Vec3(0.007 * rock * math.sin(self._stride), -KICK_BACK * self._kick, 0.005 * rock * math.sin(2.0 * self._stride))
        )
        self.root.setHpr(AIM[0] + self._lag[0], AIM[1] + self._lag[1] + KICK_UP * self._kick, 0.0)

        if self._flash is not None:
            if self._flash_left > 0.0:
                self._flash.show()
                self._flash.setPos(self._muzzle.getPos(self.root))
                self._flash.setScale(FLASH_SIZE * (0.6 + 0.4 * self._flash_left / FLASH_TIME))
            else:
                self._flash.hide()
            self._flash_left -= dt
        self._shine(dt)

    def _shine(self, dt: float) -> None:
        """Light the arm from the muzzle for a moment after each shot."""
        power = LIGHT_POWER * (max(0.0, self._light_left) / LIGHT_TIME) ** 2
        # Half white, like the middle of the flash, so that metal shows a hot highlight.
        color = [power * (0.5 + 0.5 * c) for c in vivid(self._color or (1.0, 1.0, 1.0))]
        self._light.node().setColor((*color, 1))
        self._light.setPos(self._muzzle.getPos(self.root) + LIGHT_AT)
        self._light_left -= dt
