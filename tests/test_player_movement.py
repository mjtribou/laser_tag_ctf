"""The movement code on its own: no server, no Bullet, just a player and blocks."""
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from game.map_gen import load_from_file
from game.player_movement import PlayerMover

ROOT = Path(__file__).resolve().parents[1]
GAMEPLAY = json.loads((ROOT / "configs" / "defaults.json").read_text())["gameplay"]
MAPS = sorted((ROOT / "configs" / "maps").glob("*.json")) + sorted((ROOT / "tests" / "maps").glob("*.json"))
DT = 1 / 60
HALF = 0.5 * GAMEPLAY["player_height"]
RADIUS = GAMEPLAY["player_radius"]


def _box(x0, x1, y0, y1, z0, z1):
    return {(x, y, z) for x in range(x0, x1) for y in range(y0, y1) for z in range(z0, z1)}


FLOOR = _box(-20, 20, -20, 20, -1, 0)


class Player:
    def __init__(self, solid, x=0.5, y=0.5, feet=0.0, cube=1.0, **gameplay):
        self.mover = PlayerMover(solid, cube, {**GAMEPLAY, **gameplay})
        self.at = SimpleNamespace(x=x, y=y, z=feet + HALF)
        self.motion = SimpleNamespace(vx=0.0, vy=0.0, vz=0.0, on_ground=False)
        self.top = feet
        self.run(2)

    @property
    def feet(self):
        return self.at.z - HALF

    def run(self, ticks, towards=None, **keys):
        """Run for some ticks, heading ``towards`` a compass angle: 0 is +x, 90 is +y."""
        for _ in range(ticks):
            yaw = math.radians((towards or 0.0) - 90.0)
            self.mover.step(self.at, self.motion, 0.0, 0.0 if towards is None else 1.0, yaw, DT, **keys)
            self.top = max(self.top, self.feet)
        return self


def _overlap(solid, at, slack=1e-4):
    """Return True if the player is inside a block."""
    for i in range(math.floor(at.x) - 1, math.floor(at.x) + 2):
        for j in range(math.floor(at.y) - 1, math.floor(at.y) + 2):
            dx, dy = max(i - at.x, 0.0, at.x - i - 1), max(j - at.y, 0.0, at.y - j - 1)
            if math.hypot(dx, dy) < RADIUS - slack:
                for k in range(math.floor(at.z - HALF + slack), math.ceil(at.z + HALF - slack)):
                    if (i, j, k) in solid:
                        return True
    return False


def test_needs_no_game_engine():
    code = "import sys, game.player_movement; print([m for m in sys.modules if 'panda' in m or 'direct' == m])"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True).strip() == "[]"


def test_stands_exactly_on_the_floor():
    player = Player(FLOOR, feet=0.5).run(60)
    assert player.feet == pytest.approx(0.0, abs=1e-9) and player.motion.on_ground


@pytest.mark.parametrize("angle", range(0, 90, 7))
def test_slides_along_a_wall_at_full_speed_for_the_angle(angle):
    """The wall is a row of separate blocks, with nothing to catch on between them (#31)."""
    player = Player(FLOOR | _box(-20, 20, 2, 4, 0, 3), x=-15.0, y=1.6)
    player.run(20, towards=angle)
    start = player.at.x
    player.run(60, towards=angle)
    assert player.at.x - start == pytest.approx(7.0 * math.cos(math.radians(angle)), rel=0.01)
    assert player.at.y == pytest.approx(1.6, abs=1e-6)


def test_goes_round_an_outside_corner_smoothly():
    player = Player(FLOOR | _box(2, 4, 0, 4, 0, 3), x=0.0, y=-0.2)  # clips the corner of a block at y = 0
    player.run(60, towards=0)
    assert player.at.x > 4.0


def test_stops_in_an_inside_corner():
    player = Player(FLOOR | _box(3, 5, -20, 20, 0, 3) | _box(-20, 20, 3, 5, 0, 3)).run(90, towards=40)
    assert (player.at.x, player.at.y) == pytest.approx((3 - RADIUS, 3 - RADIUS), abs=1e-6)
    assert math.hypot(player.motion.vx, player.motion.vy) < 0.01


def test_cannot_squeeze_between_blocks_that_touch_at_a_corner():
    solid = FLOOR | _box(2, 12, -10, 1, 0, 3) | _box(-10, 2, 1, 12, 0, 3)
    player = Player(solid, x=0.5, y=-0.5).run(120, towards=45)
    assert player.at.x < 2.0 and player.at.y < 1.0


def test_jumps_onto_one_block_but_not_two():
    for height, reached in ((1, 1.0), (2, 0.0)):
        player = Player(FLOOR | _box(2, 6, -5, 5, 0, height)).run(8, towards=0).run(1, towards=0, jump=True)
        player.run(70, towards=0)
        assert player.feet == pytest.approx(reached, abs=1e-6)


def test_holding_jump_bounces_without_delay():
    player = Player(FLOOR)
    grounded = [player.run(1, jump=True).motion.on_ground for _ in range(200)]
    assert sum(grounded) == 3  # lands three times, and leaves again the very next tick


def test_bumping_the_ceiling_ends_the_rise():
    player = Player(FLOOR | _box(-5, 5, -5, 5, 2, 3)).run(1, jump=True).run(60)
    assert player.top == pytest.approx(0.2, abs=1e-6)
    assert player.feet == pytest.approx(0.0, abs=1e-6)


def test_steering_in_the_air_is_weaker_than_on_the_ground():
    ground, air = Player(FLOOR), Player(FLOOR).run(1, jump=True)
    ground.run(6, towards=0), air.run(6, towards=0)
    assert ground.motion.vx > 4 * air.motion.vx > 0


def test_very_fast_players_do_not_pass_through_walls_or_floors():
    player = Player(FLOOR | _box(5, 6, -20, 20, 0, 3), run_speed=200.0, acceleration_mps2=1e6).run(30, towards=0)
    assert player.at.x == pytest.approx(5 - RADIUS, abs=1e-6)
    faller = Player(FLOOR, feet=300.0).run(60 * 12)
    assert faller.feet == pytest.approx(0.0, abs=1e-6)


def test_small_steps_are_walked_up_and_down():
    cube = 0.25
    solid = _box(-20, 60, -10, 10, -1, 0) | {(8 + s + i, y, s) for s in range(4) for i in range(40 - 2 * s) for y in range(-10, 10)}
    player = Player(solid, x=0.0, cube=cube)
    heights, airborne = [], 0
    for _ in range(80):
        player.run(1, towards=0)
        heights.append(player.feet)
        airborne += not player.motion.on_ground
    assert max(heights) == pytest.approx(1.0) and airborne == 0


def test_someone_inside_a_block_is_put_on_top():
    player = Player(FLOOR | _box(-2, 3, -2, 3, 0, 3)).run(30)
    assert player.feet == pytest.approx(3.0, abs=1e-6) and player.motion.on_ground


def test_pushes_stop_at_walls():
    player = Player(FLOOR | _box(2, 4, -5, 5, 0, 3), x=1.5)
    player.mover.push(player.at, 0.3, 0.1)
    assert (player.at.x, player.at.y) == pytest.approx((2 - RADIUS, 0.6), abs=1e-6)


@pytest.mark.parametrize("path", MAPS, ids=lambda p: p.stem)
def test_random_play_never_enters_a_block(path):
    mapdata = load_from_file(str(path))
    cube = mapdata.cube_size
    solid = {tuple(round(p / cube - 0.5) for p in b.pos) for b in mapdata.blocks}
    floors = sorted((x, y, z + 1) for x, y, z in solid if not {(x, y, z + 1), (x, y, z + 2)} & solid)
    rng = random.Random(5)
    for _ in range(40):
        x, y, z = rng.choice(floors)
        player = Player(solid, x + 0.5, y + 0.5, z)
        for _ in range(12):
            before = (player.at.x, player.at.y)
            player.run(15, towards=rng.uniform(0, 360), jump=rng.random() < 0.4)
            assert not _overlap(solid, player.at), f"inside a block at {player.at}"
            assert math.dist(before, (player.at.x, player.at.y)) < 7.0 * 15 * DT + 0.05
