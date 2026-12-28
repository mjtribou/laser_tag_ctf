"""How players move: running, jumping, falling, and colliding with the blocks.

Works directly on the block grid and needs neither Panda3D nor Bullet, so a
client can run exactly the same code as the server. A player is an upright
cylinder. Positions are its centre, in metres.
"""
from __future__ import annotations

import math
from typing import Any, List, Mapping, Optional, Protocol, Set, Tuple

Cell = Tuple[int, int, int]

MAX_FALL_SPEED = 55.0
TINY = 1e-6


class Place(Protocol):
    x: float
    y: float
    z: float


class Motion(Protocol):
    vx: float
    vy: float
    vz: float
    on_ground: bool


class PlayerMover:
    def __init__(self, solid: Set[Cell], cube: float, gameplay: Mapping[str, Any]) -> None:
        def setting(name: str, default: float) -> float:
            return float(gameplay.get(name, default))

        self._solid, self._cube = solid, cube
        self._last_spot: Optional[Tuple[float, float]] = None
        self._last_columns: List[Tuple[int, int]] = []
        self.radius = setting("player_radius", 0.5)
        self.height = setting("player_height", 2.0)
        self._gravity = setting("gravity", 9.81)
        self._jump_speed = setting("jump_speed", 3.0)
        self._step_height = setting("step_height", 0.4)
        self._run = setting("run_speed", 7.0)
        self._walk = setting("walk_speed", 4.5)
        self._crouch = setting("crouch_speed", 2.5)
        ground = setting("acceleration_mps2", 20.0)
        air = setting("air_acceleration_mps2", max(5.0, 0.5 * ground))
        # Metres per second gained each second: speeding up, letting go, turning back.
        self._on_floor = (ground, setting("decel_release_mps2", 0.5 * ground), setting("decel_counter_mps2", 1.6 * ground))
        self._in_air = (air, setting("air_decel_release_mps2", 0.5 * air), setting("air_decel_counter_mps2", 1.2 * air))

    # ---------- One tick ----------
    def step(
        self,
        at: Place,
        motion: Motion,
        strafe: float,
        forward: float,
        yaw: float,
        dt: float,
        *,
        jump: bool = False,
        walk: bool = False,
        crouch: bool = False,
    ) -> None:
        """Move a player on by one tick, updating ``at`` and ``motion``."""
        self._accelerate(motion, strafe, forward, yaw, dt, walk, crouch)
        grounded = motion.on_ground
        if jump and grounded:
            motion.vz, grounded = self._jump_speed, False

        # Short steps, so nobody passes through a corner however fast they go.
        distance = math.hypot(motion.vx, motion.vy) * dt
        pieces = max(1, math.ceil(distance / (0.5 * self.radius)))
        for _ in range(pieces):
            self._go_across(at, motion, motion.vx * dt / pieces, motion.vy * dt / pieces, grounded)
        self._go_up_or_down(at, motion, dt, grounded)

    def push(self, at: Place, dx: float, dy: float) -> None:
        """Shove a player sideways without putting them into a wall."""
        feet = at.z - 0.5 * self.height
        spot = self._clear_of_walls(at.x + dx, at.y + dy, feet, None)
        if spot is not None:
            at.x, at.y = spot

    def _accelerate(
        self, motion: Motion, strafe: float, forward: float, yaw: float, dt: float, walk: bool, crouch: bool
    ) -> None:
        speed = self._crouch if crouch else self._walk if walk else self._run
        effort = math.hypot(strafe, forward)
        if effort > 1.0:
            strafe, forward = strafe / effort, forward / effort
        sin, cos = math.sin(yaw), math.cos(yaw)
        want_x = (cos * strafe - sin * forward) * speed
        want_y = (sin * strafe + cos * forward) * speed

        gain, release, turn = self._on_floor if motion.on_ground else self._in_air
        if effort <= TINY:
            gain = release
        elif motion.vx * want_x + motion.vy * want_y < 0.0:
            gain = turn
        dx, dy = want_x - motion.vx, want_y - motion.vy
        change = math.hypot(dx, dy)
        share = min(1.0, gain * dt / change) if change > TINY else 1.0
        motion.vx += dx * share
        motion.vy += dy * share
        now = math.hypot(motion.vx, motion.vy)
        if now > speed:
            motion.vx *= speed / now
            motion.vy *= speed / now

    # ---------- Sideways ----------
    def _go_across(self, at: Place, motion: Motion, dx: float, dy: float, grounded: bool) -> None:
        feet = at.z - 0.5 * self.height
        if grounded and self._step_height >= self._cube:
            # Blocks low enough to step onto do not get in the way.
            spot = self._clear_of_walls(at.x + dx, at.y + dy, feet + self._step_height, None)
            if spot is not None:
                floor = self._floor_between(spot[0], spot[1], feet + self._step_height, feet + TINY)
                if floor is not None and not self._blocked(spot[0], spot[1], floor):
                    at.x, at.y = spot
                    at.z = floor + 0.5 * self.height
                    return
        spot = self._clear_of_walls(at.x + dx, at.y + dy, feet, motion)
        if spot is not None:
            at.x, at.y = spot
        elif self._blocked(at.x, at.y, feet):
            at.z = self._way_out(at.x, at.y, feet) + 0.5 * self.height
        else:
            motion.vx = motion.vy = 0.0

    def _columns(self, x: float, y: float) -> List[Tuple[int, int]]:
        """Return the grid columns the player stands in, wholly or partly."""
        if (x, y) == self._last_spot:  # looking for walls and for the floor in the same place
            return self._last_columns
        c, r = self._cube, self.radius - TINY
        out = []
        for i in range(math.floor((x - r) / c), math.floor((x + r) / c) + 1):
            dx = max(i * c - x, 0.0, x - (i + 1) * c)
            for j in range(math.floor((y - r) / c), math.floor((y + r) / c) + 1):
                dy = max(j * c - y, 0.0, y - (j + 1) * c)
                if dx * dx + dy * dy < r * r:
                    out.append((i, j))
        self._last_spot, self._last_columns = (x, y), out
        return out

    def _layers(self, feet: float) -> range:
        """Return the grid layers a player with their feet at this height is in."""
        c = self._cube
        return range(math.floor(feet / c + TINY), math.ceil((feet + self.height) / c - TINY))

    def _walls(self, x: float, y: float, feet: float) -> List[Tuple[int, int]]:
        solid, layers, out = self._solid, self._layers(feet), []
        for i, j in self._columns(x, y):  # the same as with any(), but quicker, and this runs all the time
            for k in layers:
                if (i, j, k) in solid:
                    out.append((i, j))
                    break
        return out

    def _blocked(self, x: float, y: float, feet: float) -> bool:
        return bool(self._walls(x, y, feet))

    def _clear_of_walls(self, x: float, y: float, feet: float, motion: Optional[Motion]) -> Optional[Tuple[float, float]]:
        """Return the nearest spot touching no walls, or None. Takes away speed into them."""
        c, r = self._cube, self.radius
        for _ in range(4):
            walls = self._walls(x, y, feet)
            if not walls:
                return (x, y)
            # Flat faces first. A row of blocks then acts as one wall, with no edges to catch on.
            corners = []
            for i, j in walls:
                left, near = i * c, j * c
                in_x, in_y = left < x < left + c, near < y < near + c
                if in_x and in_y:
                    return None
                if in_x:
                    side = -1.0 if y <= near else 1.0
                    y = near - r if side < 0 else near + c + r
                    self._stop_into(motion, 0.0, side)
                elif in_y:
                    side = -1.0 if x <= left else 1.0
                    x = left - r if side < 0 else left + c + r
                    self._stop_into(motion, side, 0.0)
                else:
                    corners.append((left if x <= left else left + c, near if y <= near else near + c))
            for corner_x, corner_y in corners:
                dx, dy = x - corner_x, y - corner_y
                away = math.hypot(dx, dy)
                if TINY < away < r - TINY:
                    x, y = corner_x + dx / away * r, corner_y + dy / away * r
                    self._stop_into(motion, dx / away, dy / away)
        return None if self._blocked(x, y, feet) else (x, y)

    @staticmethod
    def _stop_into(motion: Optional[Motion], nx: float, ny: float) -> None:
        if motion is not None:
            into = motion.vx * nx + motion.vy * ny
            if into < 0.0:
                motion.vx -= into * nx
                motion.vy -= into * ny

    def _way_out(self, x: float, y: float, feet: float) -> float:
        """Return the first height with room, for a player who ended up inside a block."""
        layer = math.floor(feet / self._cube + TINY) + 1
        while self._blocked(x, y, layer * self._cube):
            layer += 1
        return layer * self._cube

    # ---------- Up and down ----------
    def _go_up_or_down(self, at: Place, motion: Motion, dt: float, grounded: bool) -> None:
        rise = motion.vz * dt - 0.5 * self._gravity * dt * dt
        motion.vz = max(-MAX_FALL_SPEED, motion.vz - self._gravity * dt)
        motion.on_ground = False
        feet = at.z - 0.5 * self.height
        if rise > 0.0:
            ceiling = self._ceiling_between(at.x, at.y, feet + self.height, feet + self.height + rise)
            if ceiling is not None:
                at.z, motion.vz = ceiling - 0.5 * self.height, 0.0
            else:
                at.z += rise
            return
        # Follow the floor down small steps rather than falling off them.
        reach = max(-rise, self._step_height) if grounded and self._step_height >= self._cube else -rise
        floor = self._floor_between(at.x, at.y, feet, feet - reach)
        if floor is not None:
            at.z, motion.vz, motion.on_ground = floor + 0.5 * self.height, 0.0, True
        else:
            at.z += rise

    def _floor_between(self, x: float, y: float, high: float, low: float) -> Optional[float]:
        """Return the highest floor from ``high`` down to ``low``."""
        c, solid, columns = self._cube, self._solid, self._columns(x, y)
        layer = math.floor(high / c + TINY)
        while layer * c >= low - TINY:
            if any((i, j, layer - 1) in solid for i, j in columns):
                return layer * c
            layer -= 1
        return None

    def _ceiling_between(self, x: float, y: float, low: float, high: float) -> Optional[float]:
        c, solid, columns = self._cube, self._solid, self._columns(x, y)
        layer = math.ceil(low / c - TINY)
        while layer * c < high:
            if any((i, j, layer) in solid for i, j in columns):
                return layer * c
            layer += 1
        return None
