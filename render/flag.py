"""The flags: a banner that waves, and trails behind whoever carries it."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

STRIPS = 14  # of cloth, see tools/make_flag.py
TRAIL = 1.5  # metres a second from which the cloth streams behind


class Wave:
    """How the cloth hangs at a moment. The Android app does the same, see Banner.kt."""

    def __init__(self, turned: float = 0.0) -> None:
        self.heading = self._rest = turned  # degrees; which way the cloth goes from the pole
        self._phase = turned / 40.0  # so that two flags do not wave alike
        self._speed = 0.0

    def update(self, dt: float, vx: float, vy: float) -> None:
        speed = min(9.0, math.hypot(vx, vy))
        self._speed += (speed - self._speed) * (1.0 - math.exp(-4.0 * dt))
        want = math.degrees(math.atan2(-vy, -vx)) if speed > TRAIL else self.heading
        self.heading += ((want - self.heading + 180.0) % 360.0 - 180.0) * (1.0 - math.exp(-5.0 * dt))
        self._phase += dt * (3.0 + 1.1 * self._speed)

    def bends(self) -> List[float]:
        """Return how much each strip turns against the one before it, in degrees."""
        swing = 5.0 + 0.35 * self._speed
        return [swing * (0.6 + 0.8 * i / STRIPS) * math.sin(self._phase - 0.62 * i) for i in range(STRIPS)]


class Flags:
    def __init__(self, loader: Any, scale: float) -> None:
        from render.robot_skin import RobotSkin

        self._model, self._scale = loader.loadModel("models/flag.glb"), scale
        self._skin = RobotSkin("models/textures/flag")
        self._waves: Dict[Any, Wave] = {}
        self._cloth: Dict[Any, List[Any]] = {}
        self._were: Dict[Any, Sequence[float]] = {}

    def put_up(self, parent: Any, key: Any, color: Sequence[float]) -> Any:
        """Make a flag under a node, and return it."""
        model = self._model.copyTo(parent)
        model.setScale(self._scale)
        self._skin.apply(model, color)
        self._waves[key] = Wave(25.0 + 130.0 * len(self._waves))
        self._cloth[key] = [model.find(f"**/Cloth{i}") for i in range(STRIPS)]
        return model

    def wave(self, key: Any, at: Sequence[float], dt: float) -> None:
        """Move the cloth of a flag that is at a place by now."""
        was, self._were[key] = self._were.get(key, at), at
        vx, vy = ((at[i] - was[i]) / max(dt, 1e-3) for i in (0, 1))
        if math.hypot(vx, vy) > 40.0:  # it was put back
            vx = vy = 0.0
        wave = self._waves[key]
        wave.update(dt, vx, vy)
        for i, (strip, bend) in enumerate(zip(self._cloth[key], wave.bends())):
            strip.setH(bend + (wave.heading if i == 0 else 0.0))
