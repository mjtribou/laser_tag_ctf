"""Moving a bot along a route: walking, hopping, jumping gaps, launching and portals."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Any, Generator, List, Optional, Sequence, Tuple

from game.constants import PLAYER_HEIGHT
from game.surface_nav import ANY, RUN_SPEED, Point, Step, SurfaceNav

GRAVITY = 9.81
LAUNCHED = 6.0  # rising faster than any jump, in metres a second
COMMITTED = {"gap", "pad"}  # moves that must be finished before thinking again


class RouteFollower:
    """Keeps a route to a goal and turns it into movement, tick by tick."""

    def __init__(self) -> None:
        self.nav: Optional[SurfaceNav] = None
        self.goal: Optional[Point] = None
        self.steps: List[Step] = []
        self.index = 0
        self._start: Point = (0.0, 0.0, 0.0)
        self._search: Optional[Generator[None, None, List[Step]]] = None  # for the next route
        self._found: Optional[List[Step]] = None
        self._search_goal: Point = (0.0, 0.0, 0.0)
        self._search_start: Point = (0.0, 0.0, 0.0)
        self._replan_at = 0.0
        self._best = math.inf
        self._best_at = 0.0
        self._jump_until = 0.0
        self._dodge = 0.0
        self._dodge_until = 0.0
        self.likes = ANY
        self.new_life()

    def new_life(self) -> None:
        """Forget the old route and pick a side of the arena to favour."""
        self.goal, self.steps, self.index = None, [], 0
        self._search = self._found = None
        self.lane = random.choice((-1, 0, 1))

    def prefer(self, lane: Optional[int] = None, likes: Optional[int] = None) -> None:
        """Favour a side of the arena, or a kind of way, and think again about the route if that is new."""
        wishes = self.lane if lane is None else lane, self.likes if likes is None else likes
        if wishes != (self.lane, self.likes):
            (self.lane, self.likes), self._replan_at = wishes, 0.0

    @property
    def path(self) -> List[Tuple[float, float]]:
        return [step.pos[:2] for step in self.steps[self.index:]]

    def left(self, me: Any) -> float:
        """Return how far it is to the end of the route."""
        at, total = (me.x, me.y), 0.0
        for spot in self.path:
            total += math.dist(at, spot)
            at = spot
        return total

    # ---------- Planning ----------
    def set_goal(self, me: Any, goal: Sequence[float], now: float) -> None:
        """Head for ``goal``, planning again only when it is needed and safe to."""
        goal = (float(goal[0]), float(goal[1]), float(goal[2]))
        feet = self._feet(me)
        if self.nav is None:
            self.goal, self.steps, self.index = goal, [Step(goal, "walk")], 0
            return
        if self._search is not None:
            return  # let it finish; the old route will do until then
        if self.goal is not None:
            # A far goal that moves, such as a flag carrier, does not need a new route every metre.
            slack = max(1.0, 0.15 * math.dist(goal[:2], (me.x, me.y)))
            moved = math.dist(goal, self.goal) > slack
            if not moved and now < self._replan_at and not self._lost(me, feet) and not self._stalled(me, now):
                return
        if not getattr(me, "on_ground", True) or self._committed(me) or not self.nav.take_turn(now):
            return
        self._search_goal, self._search_start = goal, (me.x, me.y, feet)
        self._search = self.nav.search(self._search_start, self._near_side(goal, me), self.lane, self.likes)
        self._carry_on(me, now)

    def _carry_on(self, me: Any, now: float) -> None:
        """Take one turn at the search, and set off once it is done and it is safe to turn."""
        if self._found is None:
            try:
                next(self._search)
                return
            except StopIteration as done:
                self._found = done.value
        if not getattr(me, "on_ground", True) or self._committed(me):
            return
        goal, start = self._search_goal, self._search_start
        self.goal, self._start = goal, start
        self.steps, self.index = self._found, 0
        self._search = self._found = None
        # Finish at the goal itself rather than the middle of its cell, but never over an edge.
        end = self.nav.nearest(self._near_side(goal, SimpleNamespace(x=start[0], y=start[1])))
        if end is not None and (self.steps or self.nav.nearest(start) == end):
            x, y, z = self.nav.point(end)
            reach = 0.3 * self.nav.cube
            x += max(-reach, min(reach, goal[0] - x))
            y += max(-reach, min(reach, goal[1] - y))
            self.steps = [*self.steps, Step((x, y, z), "walk")]
        self._replan_at = now + 2.5
        self._reset_progress(now)

    @staticmethod
    def _near_side(goal: Point, start: Any) -> Point:
        """Return a goal such that one on the line between two cells is in the nearer, whichever side a bot comes from."""
        x, y, z = goal
        return x + math.copysign(0.01, start.x - x), y + math.copysign(0.01, start.y - y), z

    @staticmethod
    def _feet(me: Any) -> float:
        return me.z - 0.5 * PLAYER_HEIGHT

    def floor_ahead(self, me: Any, dx: float, dy: float) -> bool:
        """Return True if there is floor close below a step in this direction."""
        if self.nav is None:
            return True
        feet = self._feet(me)
        floor = self.nav.floor_below(me.x + dx, me.y + dy, feet)
        return floor is not None and feet - floor < 1.5

    def _step(self) -> Optional[Step]:
        return self.steps[self.index] if self.index < len(self.steps) else None

    def _before(self) -> Point:
        return self.steps[self.index - 1].pos if self.index > 0 else self._start

    def _committed(self, me: Any) -> bool:
        step = self._step()
        return step is not None and step.move in COMMITTED and math.dist((me.x, me.y), self._before()[:2]) < 1.0

    def rest(self, now: float) -> None:
        """Stand still on purpose, which is not the same as being stuck."""
        self._best_at = now

    def busy(self, me: Any) -> bool:
        """Return True in the middle of something that cannot be stopped, such as a jump."""
        return self._committed(me)

    def _lost(self, me: Any, feet: float) -> bool:
        """Return True if the bot is no longer on its route."""
        step = self._step()
        if step is None or not getattr(me, "on_ground", True):
            return False
        a, b = self._before(), step.pos
        if feet < min(a[2], b[2]) - 0.7 or feet > max(a[2], b[2]) + 0.7:
            return True
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        t = 0.0 if length2 < 1e-6 else max(0.0, min(1.0, ((me.x - a[0]) * dx + (me.y - a[1]) * dy) / length2))
        return math.hypot(me.x - a[0] - dx * t, me.y - a[1] - dy * t) > 2.0

    def _reset_progress(self, now: float) -> None:
        self._best, self._best_at = math.inf, now

    def _stalled(self, me: Any, now: float) -> bool:
        step = self._step()
        if step is None:
            return False
        left = math.dist((me.x, me.y, self._feet(me)), step.pos)
        if left < self._best - 0.15:
            self._best, self._best_at = left, now
            return False
        if now - self._best_at < 1.2:
            return False
        self._jump_until = now + 0.3  # a hop frees a bot caught on an edge
        self._dodge, self._dodge_until = random.choice((-1.0, 1.0)), now + 0.5  # and a side step, one in someone's way
        return True

    # ---------- Steering ----------
    def steer(self, me: Any, now: float) -> Tuple[float, float, bool]:
        """Return the world direction to move in (length 0 to 1) and whether to jump."""
        feet, grounded = self._feet(me), getattr(me, "on_ground", True)
        if self._search is not None and (self._found is not None or self.nav.take_turn(now)):
            self._carry_on(me, now)
        while (step := self._step()) is not None and self._arrived(me, feet, grounded, step):
            self.index += 1
            self._reset_progress(now)
        if step is None:
            return 0.0, 0.0, False

        x, y, z = step.pos
        jump = now < self._jump_until
        if step.move == "hop":
            jump = jump or (feet < z - 0.3 and math.hypot(x - me.x, y - me.y) < 1.5)
        elif step.move == "gap":
            jump = math.dist((me.x, me.y), self._before()[:2]) < 1.0
        elif step.move == "pad" and feet < z + 0.25:
            x, y, _ = self._before()  # wait over the pad until high enough
        dx, dy = x - me.x, y - me.y
        distance = math.hypot(dx, dy)
        if distance < 0.05:
            return 0.0, 0.0, jump
        effort = 1.0
        if not grounded:
            # Arrive over the landing spot just as the fall ends.
            rise = getattr(me, "vz", 0.0)
            airtime = (rise + math.sqrt(max(0.0, rise * rise + 2.0 * GRAVITY * (feet - z)))) / GRAVITY
            effort = min(1.0, distance / (RUN_SPEED * max(airtime, 0.1)))
        if step.move == "pad" and grounded:
            effort = min(1.0, distance / 0.5)
        elif step.move == "drop" and grounded and (self._before()[2] - z > 2.0 or self.nav.is_narrow(step.pos)):
            effort = 0.4  # step off a high ledge rather than leaping
        dx, dy = dx / distance * effort, dy / distance * effort
        if now < self._dodge_until and step.move == "walk":
            aside = (-dy * self._dodge, dx * self._dodge)
            if self.floor_ahead(me, *aside):
                dx, dy = aside
        return dx, dy, jump and grounded

    def _arrived(self, me: Any, feet: float, grounded: bool, step: Step) -> bool:
        x, y, z = step.pos
        away = math.hypot(x - me.x, y - me.y)
        after = self.steps[self.index + 1].move if self.index + 1 < len(self.steps) else "walk"
        if after == "pad":  # reached once it throws the bot up, which happens at its rim
            return not grounded and away < 1.0 and getattr(me, "vz", 0.0) > LAUNCHED
        if after in ("gap", "hop") and not grounded:
            return False  # cannot jump again until properly landed
        if step.move == "portal":
            out = self.nav.portal_exit(step.pos)
            return math.dist((me.x, me.y, feet), out) < 1.5
        if step.move in ("gap", "pad", "drop"):
            return grounded and away < 1.0 and abs(feet - z) < 0.4
        if step.move == "hop":
            return away < 0.6 and feet > z - 0.2
        if abs(feet - z) > 0.7:
            return False
        last = self.index == len(self.steps) - 1
        if away < (0.3 if last else 0.4):
            return True
        # Count a point as reached once it is level with or behind the bot.
        a = self._before()
        dx, dy = x - a[0], y - a[1]
        return not last and away < 0.9 and (me.x - x) * dx + (me.y - y) * dy > 0.0
