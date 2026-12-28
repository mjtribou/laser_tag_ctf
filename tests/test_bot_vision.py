"""Bots see what is in front of them and in the open, and know nothing else."""
import math
from types import SimpleNamespace

import pytest

from game.bot_ai import AStarBotBrain, BotContext
from game.bot_vision import best_outlook, body_points, eye_of, in_view, open_between, visible_part
from game.constants import PLAYER_HEIGHT, TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED
from game.surface_nav import SurfaceNav
from world.voxel_query import VoxelQuery

FOV = (math.radians(90), math.radians(60))
STAND = 0.5 * PLAYER_HEIGHT


def _robot(pid, x, y, z=STAND, team=TEAM_BLUE, facing=0.0, **extra):
    """``facing`` is in degrees, 0 along x and 90 along y."""
    return SimpleNamespace(pid=pid, team=team, x=x, y=y, z=z, yaw_rad=math.radians(facing - 90), pitch_rad=0.0,
                           alive=True, is_bot=True, carrying_flag=None, on_ground=True, vz=0.0, **extra)


def _sees(me, target, solid=(), fov=FOV):
    return visible_part(me, target, lambda a, b: open_between(set(solid), 1.0, a, b), fov)


def _wall(x, height, y0=-10, y1=10):
    return {(x, y, z) for y in range(y0, y1) for z in range(height)}


@pytest.mark.parametrize("angle, seen", [(0, True), (40, True), (-40, True), (55, False), (-90, False), (180, False)])
def test_only_what_is_in_front_is_seen(angle, seen):
    me = _robot(1, 0.5, 0.5)
    target = _robot(2, 0.5 + 10 * math.cos(math.radians(angle)), 0.5 + 10 * math.sin(math.radians(angle)))
    assert (_sees(me, target) is not None) == seen
    assert _sees(me, target, fov=None) is not None  # by turning round


def test_nobody_is_overlooked_at_the_edge_of_the_view():
    """Robots far to the side are skipped early, which must never hide one that shows."""
    me = _robot(1, 0.0, 0.0)
    for away in (0.1, 0.4, 1.0, 3.0, 20.0):
        for angle in range(-1800, 1800, 7):
            target = _robot(2, away * math.cos(math.radians(angle / 10)), away * math.sin(math.radians(angle / 10)))
            shows = any(in_view(eye_of(me), me.yaw_rad, 0.0, p, FOV) for p in body_points(eye_of(me), target))
            assert (_sees(me, target) is not None) == shows


def test_someone_high_above_is_out_of_view_until_looked_at():
    me, target = _robot(1, 0.5, 0.5), _robot(2, 5.5, 0.5, z=6.0)
    assert _sees(me, target) is None
    me.pitch_rad = math.radians(40)
    assert _sees(me, target) is not None


def test_walls_hide_robots_and_low_ones_leave_the_head_showing():
    me, target = _robot(1, 0.5, 0.5), _robot(2, 10.5, 0.5)
    assert _sees(me, target)[2] == pytest.approx(target.z)  # the middle, when nothing is in the way
    assert _sees(me, target, _wall(8, 3)) is None
    assert _sees(me, target, _wall(8, 1)) is not None
    target.x = 9.4  # right behind a wall of its own height, less the head
    solid = {(8, y, z) for y in range(-10, 10) for z in range(1)}
    assert _sees(me, target, solid)[2] > target.z


def test_a_shoulder_past_a_corner_is_enough_and_is_what_gets_aimed_at():
    me, target = _robot(1, 0.5, 0.5), _robot(2, 10.5, 1.1)
    corner = _wall(9, 3, y0=1, y1=10)
    # Its middle is behind the corner, one side is not.
    part = _sees(me, target, corner)
    assert part is not None and part[1] < 1.0


def _team(solid, enemy, **changes):
    nav = SurfaceNav({(x, y, -1) for x in range(-40, 41) for y in range(-10, 11)} | set(solid))
    mapdata = SimpleNamespace(voxel_lookup=VoxelQuery(set(solid), 1.0), surface_nav=nav, blocks=[], cube_size=1.0,
                              nav_nodes=[], nav_links=[])
    flag = SimpleNamespace(team=TEAM_NEUTRAL, x=enemy.x, y=enemy.y, z=0.0, carried_by=enemy.pid, at_base=False)
    brain = AStarBotBrain(TEAM_RED, (-38.5, 0.5, 0.0), (38.5, 0.5, 0.0), **changes)
    brain.mover.nav = nav
    return brain, mapdata, flag


def test_chasers_guess_where_an_unseen_carrier_has_got_to():
    enemy = _robot(2, 0.5, 0.5)
    me = _robot(1, -20.5, 0.5, team=TEAM_RED)
    brain, mapdata, flag = _team(_wall(-10, 3), enemy)
    gs = SimpleNamespace(players={1: me, 2: enemy}, flags={TEAM_NEUTRAL: flag})
    enemy.carrying_flag = TEAM_NEUTRAL

    def spot(now):
        assert brain._update_visible_enemies(me, gs, mapdata, now) == ()
        return brain._carrier_spot(BotContext(brain, me, gs, mapdata, None, now), enemy)

    assert spot(100.0)[0] == pytest.approx(0.5)  # everyone knows where it was taken
    enemy.x, enemy.y = 3.5, -9.5  # not the way home
    x, y, _ = spot(102.0)
    assert x == pytest.approx(14.5, abs=0.6) and y == pytest.approx(0.5, abs=0.6)
    assert spot(130.0)[0] == pytest.approx(38.5, abs=0.6)  # and no further than home
    # Then a teammate sees them.
    mate = _robot(3, -5.5, -9.5, team=TEAM_RED)
    other = _team((), enemy)[0]
    assert other._update_visible_enemies(mate, gs, mapdata, 131.0) == (enemy,)
    assert spot(131.0)[:2] == (3.5, -9.5)


def test_defenders_do_not_sense_enemies_through_walls():
    me, enemy = _robot(1, -38.5, 0.5, team=TEAM_RED), _robot(2, -28.5, 0.5)
    brain, mapdata, _ = _team(_wall(-33, 3), enemy)
    gs = SimpleNamespace(players={1: me, 2: enemy}, flags={})

    def alarmed(now, where):
        brain._update_visible_enemies(me, gs, where, now)
        return brain._beh_defend_base(BotContext(brain, me, gs, where, None, now)) is not None

    assert not alarmed(100.0, mapdata)
    in_the_open = _team((), enemy)[1]
    assert alarmed(101.0, in_the_open)
    assert alarmed(103.0, mapdata) and not alarmed(105.0, mapdata)  # out of sight, then out of mind


def test_guards_watch_the_open_side_and_look_about(monkeypatch):
    eye = (0.5, 0.5, 1.4)
    clear = lambda a, b: open_between(_wall(3, 3) | {(x, 4, z) for x in range(-20, 4) for z in range(3)}, 1.0, a, b)
    outlook = best_outlook(eye, (30.0, 0.5, 0.0), clear)
    assert clear(eye, tuple(e + (o - e) * 0.2 for e, o in zip(eye, outlook)))

    clock = [1000.0]
    monkeypatch.setattr("game.bot_ai.time.time", lambda: clock[0])
    me = _robot(1, 0.5, 0.5, team=TEAM_RED)
    brain = _team((), _robot(2, 30.5, 0.5))[0]
    seen = []
    for _ in range(600):
        clock[0] += 1 / 60
        brain._turn(me, (0.0, 0.0), clock[0])
        seen.append(math.degrees(me.yaw_rad) + 90)
    assert max(seen) == pytest.approx(40, abs=2) and min(seen) == pytest.approx(-40, abs=2)
    assert eye_of(me)[2] > me.z
