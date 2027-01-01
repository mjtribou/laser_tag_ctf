"""The arm blaster you see in first person: the robot's own right arm, hung from the camera."""
from __future__ import annotations

import math
import random
from typing import Any, Optional, Sequence, Tuple

from panda3d.core import DepthOffsetAttrib, NodePath, Point3, PointLight, Vec3

from game.blasters import USUAL
from render.arena_theme import SHADOW_CAMERAS
from render.blaster_model import BlasterModels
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
# The robot rolls on wheels, so the arm shifts only while its velocity changes.
CATCH_UP = 8.0  # how fast the arm takes on the robot's velocity, per second
SHIFT, SHIFT_MOST = 0.014, 0.045  # metres for each metre a second it is behind, and at most
TILT = 40.0  # degrees of pitch and roll for each metre of shift
TURN_LAG, TURN_MOST = 0.012, 3.5  # degrees behind for each degree a second, and at most


class BlasterView:
    def __init__(self, camera: NodePath, robot: NodePath, skin: RobotSkin, models: Optional[BlasterModels] = None) -> None:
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
        self._tip = self._muzzle = self._arm.find("**/Blaster")
        self._models, self._blaster = models, USUAL
        self._flash: Optional[NodePath] = None
        self._light = self.root.attachNewNode(PointLight("muzzle_light"))
        self._light.node().setAttenuation(LIGHT_FALLOFF)
        self._light.node().setColor((0, 0, 0, 1))
        self._arm.setLight(self._light)  # always on, but dark until a shot, and only for the arm
        self._light_left = 0.0
        self._color: Optional[Tuple[float, ...]] = None
        self._look: Any = None
        self._kick = self._flash_left = 0.0
        self._carried = Vec3(0)  # the velocity the arm has caught up with
        self._shift = Vec3(0)  # right, forward, up
        self._lag = [0.0, 0.0]
        self._last: Optional[Tuple[float, float]] = None
        self.hide()

    # ---------- What happens to it ----------
    def paint(self, color: Sequence[float], blaster: str = USUAL, look: Any = None) -> None:
        """Take a team's colours, and the player's own for small areas, and show a blaster."""
        color = tuple(color)[:3]
        if (color, blaster, look) == (self._color, self._blaster, self._look):
            return
        self._color, self._blaster, self._look = color, blaster, look
        self._skin.apply(self._arm, color, look)  # before the blaster, which has paint of its own
        if self._models is not None:
            self._muzzle = self._models.fit(self._tip, blaster, color, look)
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
    def update(self, dt: float, yaw: float, pitch: float, velocity: Sequence[float]) -> None:
        """Move the arm on. ``velocity`` is the robot's own, in the world."""
        self.root.show()
        dt = max(1e-4, min(dt, 0.1))
        velocity = Vec3(*velocity)
        if self._last is None:  # just appeared
            self._last, self._carried, self._shift = (yaw, pitch), velocity, Vec3(0)
        yaw_before, pitch_before = self._last
        self._last = (yaw, pitch)

        # Trail a little behind quick turns.
        ease = 1.0 - math.exp(-12.0 * dt)
        for i, turn in enumerate(((yaw - yaw_before + 180.0) % 360.0 - 180.0, pitch - pitch_before)):
            want = max(-TURN_MOST, min(TURN_MOST, -TURN_LAG * turn / dt))
            self._lag[i] += (want - self._lag[i]) * ease
        # Lag behind changes of velocity. At a constant one the arm catches up and is still.
        behind = self._carried - velocity
        self._carried = velocity + behind * math.exp(-CATCH_UP * dt)
        turn = math.radians(yaw)
        right, ahead = Vec3(math.cos(turn), math.sin(turn), 0), Vec3(-math.sin(turn), math.cos(turn), 0)
        want = Vec3(behind.dot(right), behind.dot(ahead), behind.z) * SHIFT
        if want.length() > SHIFT_MOST:
            want *= SHIFT_MOST / want.length()
        self._shift += (want - self._shift) * (1.0 - math.exp(-20.0 * dt))

        self._kick *= math.exp(-KICK_FADE * dt)
        self.root.setPos(SHOULDER + self._shift - Vec3(0, KICK_BACK * self._kick, 0))
        self.root.setHpr(
            AIM[0] + self._lag[0],
            AIM[1] + self._lag[1] + KICK_UP * self._kick + TILT * (self._shift.z - self._shift.y),  # the nose lifts under power
            TILT * self._shift.x,
        )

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
