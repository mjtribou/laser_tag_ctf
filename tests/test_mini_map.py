"""The mini map: the ground from above, and that it shows no more than you may know."""
import json
import math
from pathlib import Path

import pytest

import server as SV
from game.bot_ai import forget_all_enemies, report_enemy
from game.constants import TEAM_BLUE, TEAM_RED
from game.floor_plan import WALL, floor_plan, starts_of
from game.map_gen import load_from_file
from render.mini_map import FARTHEST, NEAREST, RADIUS, MiniMap, enemies_known, flag_shown, turned

TOWNS = ("saltmarket", "terraces", "quayside")


def cells_of(arena):
    cube = arena.cube_size
    return {tuple(math.floor((p - 0.5 * cube) / cube + 1e-6) for p in b.pos) for b in arena.blocks}


def test_plan_of_a_small_place():
    """A floor with a step, a wall that is too high, and a room behind it that nobody gets into."""
    solid = {(x, 0, -1) for x in range(8)} | {(2, 0, 0)} | {(5, 0, z) for z in range(4)}
    plan = floor_plan(solid, 1.0, [(0.5, 0.5, 0.0)])
    assert (plan.low_x, plan.low_y, plan.floors) == (0, 0, [[0, 0, 1, 0, 0]])
    # Below a bridge you see the bridge.
    solid = {(x, y, -1) for x in range(3) for y in range(3)} | {(x, 1, 3) for x in range(3)}
    assert floor_plan(solid, 1.0, [(0.5, 0.5, 0.0), (0.5, 1.5, 4.0)]).floors == [[0] * 3, [4] * 3, [0] * 3]


def test_plan_has_the_place_of_a_single_flag():
    """Skyline's middle roof is only reached by a leap, but the flag is on it."""
    arena = load_from_file("configs/maps/skyline.json")
    plan = floor_plan(cells_of(arena), arena.cube_size, starts_of(arena))
    assert plan.floors[-plan.low_y][-plan.low_x] == 4


@pytest.mark.parametrize("town", TOWNS)
def test_plan_covers_where_robots_go(town):
    arena = load_from_file(f"configs/maps/{town}.json")
    plan = floor_plan(cells_of(arena), arena.cube_size, starts_of(arena))
    for x, y, _ in starts_of(arena):
        assert plan.floors[math.floor(y) - plan.low_y][math.floor(x) - plan.low_x] != WALL
    # The rest is houses: about half of a town, and never next to nothing.
    share = sum(f != WALL for row in plan.floors for f in row) / (plan.width * plan.height)
    assert 0.3 < share < 0.8


def match(town="saltmarket"):
    forget_all_enemies()
    cfg = json.loads(Path("configs/defaults.json").read_text())
    cfg["map"]["file"] = f"configs/maps/{town}.json"
    cfg["server"]["bot"]["fill"] = False
    return SV.LaserTagServer(cfg)


def test_server_tells_a_team_only_what_it_saw():
    server = match()
    red, blue, far = (server.add_player(n, team=t) for n, t in (("Red", TEAM_RED), ("Blue", TEAM_BLUE), ("Far", TEAM_BLUE)))
    now = 1000.0
    report_enemy(TEAM_RED, server.gs.players[blue], now - 1.0)
    report_enemy(TEAM_RED, server.gs.players[far], now - SV.SEEN_SECONDS - 0.1)
    p = server.gs.players[blue]
    assert server._seen_by(TEAM_RED, now) == [[blue, round(p.x, 1), round(p.y, 1), 1.0]]
    assert server._seen_by(TEAM_BLUE, now) == []
    forget_all_enemies()


PLAYERS = [
    {"pid": 1, "team": 0, "alive": True, "x": 0.0, "y": 0.0, "yaw": 0.0}, {"pid": 2, "team": 0, "alive": True, "x": 5.0, "y": 0.0, "yaw": 90.0},
    {"pid": 3, "team": 1, "alive": True, "x": 9.0, "y": 0.0, "yaw": 0.0}, {"pid": 4, "team": 1, "alive": True, "x": 9.0, "y": 5.0, "yaw": 0.0},
    {"pid": 5, "team": 1, "alive": False, "x": 9.0, "y": 9.0, "yaw": 0.0},
]


def test_only_enemies_in_sight_are_known():
    snapshot = {"players": PLAYERS, "seen": [[3, 8.0, 0.0, 1.2], [5, 9.0, 9.0, 0.1]]}
    assert enemies_known(snapshot, TEAM_RED) == {3: (8.0, 0.0, 1.2)}
    assert enemies_known({"players": PLAYERS}, TEAM_RED) == {}  # an older server does not say
    assert set(enemies_known(snapshot, None)) == {1, 2, 3, 4}  # from the stands you see everyone


def test_a_flag_does_not_give_its_carrier_away():
    snapshot = {"players": PLAYERS}
    lies, ours, theirs = ({"team": 2, "carried_by": who, "x": 0, "y": 0} for who in (None, 1, 3))
    assert flag_shown(lies, snapshot, TEAM_RED, {}) and flag_shown(ours, snapshot, TEAM_RED, {})
    assert not flag_shown(theirs, snapshot, TEAM_RED, {})
    assert not flag_shown(theirs, snapshot, TEAM_RED, {3: (8.0, 0.0, 1.2)})
    assert flag_shown(theirs, snapshot, TEAM_RED, {3: (9.0, 0.0, 0.1)}) and flag_shown(theirs, snapshot, None, {})


def mini_map(**how):
    from panda3d.core import NodePath
    arena = load_from_file("configs/maps/saltmarket.json")
    plan = floor_plan(cells_of(arena), 1.0, starts_of(arena))
    return arena, MiniMap(NodePath("corner"), plan, arena.capture_points, {0: (1, 0, 0, 1), 1: (0, 0, 1, 1)}, **how)


def test_marks_come_and_go():
    arena, mini = mini_map()
    flag = {"team": 2, "carried_by": 3, "x": 9.0, "y": 0.0}
    mini.update({"players": PLAYERS, "seen": [[3, 8.0, 0.0, 1.5]], "flags": [flag]}, TEAM_RED, 1, (0.0, 0.0, 30.0), playing=True)
    assert set(mini._robots) == {1, 2, 3} and mini._flags[2].isHidden()
    you, mate, enemy = (mini._robots[pid][0] for pid in (1, 2, 3))
    assert you.getR() == -30.0 and mate.getR() == -90.0
    assert enemy.getX() - you.getX() == pytest.approx(8.0 * mini._scale) and enemy.getSa() == pytest.approx(0.5)
    # A is at the top, and everything is within the map.
    a, b = (mini._place(*p[:2]) for p in arena.capture_points)
    assert a[1] > b[1] and all(-mini.height <= y <= 0 and 0 <= x <= mini.width for x, y, _ in (a, b))
    mini.update({"players": PLAYERS[:2], "seen": [], "flags": [{**flag, "carried_by": None}]}, TEAM_RED, 2, (5.0, 0.0, 0.0))
    assert set(mini._robots) == {1, 2} and not mini._flags[2].isHidden()


def test_round_map_turns_with_you():
    arena, mini = mini_map(around=True, reach=10)
    assert turned(-1.0, 0.0, 90.0) == pytest.approx((0.0, 1.0))  # at 90 degrees you look towards smaller x
    mini.update({"players": PLAYERS, "seen": [[3, 9.0, 0.0, 0.0], [4, 9.0, 5.0, 0.0]], "flags": []}, TEAM_RED, 1, (0.0, 0.0, 90.0), playing=True)
    assert set(mini._robots) == {1, 2, 3}  # number 4 is over 10 m away
    you, mate = mini._robots[1][0], mini._robots[2][0]
    assert (you.getX(), you.getZ(), you.getR()) == pytest.approx((RADIUS, -RADIUS, 0.0))
    assert (mate.getX(), mate.getZ(), mate.getR()) == pytest.approx((RADIUS, -1.5 * RADIUS, 0.0))  # behind you, and looks the same way
    # Far points wait at the edge, in the right direction: A is to the right, as north is there when you look west.
    a = mini._letters[0]
    assert math.hypot(a.getX() - RADIUS, a.getZ() + RADIUS) == pytest.approx(RADIUS) and a.getX() > RADIUS


@pytest.mark.parametrize("view", [(-40.0, 0.0, 0.0), (15.0, 31.0, 90.0), (20.0, -20.0, 217.0)])
def test_round_map_shows_the_right_ground(view):
    """The picture under the marks has to be at the same place as they are."""
    from panda3d.core import LPoint3f, TextureStage
    _, mini = mini_map(around=True, reach=20)
    mini.update({"players": [], "flags": []}, TEAM_RED, None, view)
    matrix, plan = mini._disc.getTexTransform(TextureStage.getDefault()).getMat(), mini._plan
    for dx, dy in ((0, 0), (7, 0), (0, 7), (-5, 9)):
        across, up, _ = mini._place(view[0] + dx, view[1] + dy)
        spot = matrix.xformPoint(LPoint3f((across - RADIUS) / RADIUS, (up + RADIUS) / RADIUS, 0))
        assert (spot.x * plan.width + plan.low_x, spot.y * plan.height + plan.low_y) == pytest.approx((view[0] + dx, view[1] + dy), abs=1e-3)


def test_switch_and_zoom():
    _, mini = mini_map()
    tall = mini.height
    mini.switch()
    assert mini.around and mini.height == 2 * RADIUS != tall and mini._whole.isHidden() and not mini._round.isHidden()
    for _ in range(20):
        mini.zoom(1)
    assert mini.reach == FARTHEST
    for _ in range(20):
        mini.zoom(-1)
    assert mini.reach == NEAREST
    mini.switch()
    assert not mini.around and mini.height == tall


def test_a_friend_stands_out_among_robots():
    """But not for those who only watch, who need the colours of the teams."""
    _, mini = mini_map()
    people = [{**p, "human": True} if p["pid"] in (1, 2) else p for p in PLAYERS]
    for team, friends in ((TEAM_RED, {2}), (None, set())):
        mini.update({"players": people, "seen": [], "flags": []}, team, 1, (0.0, 0.0, 30.0), playing=team is not None)
        assert {pid for pid, (_, look) in mini._robots.items() if look[-1]} == friends
