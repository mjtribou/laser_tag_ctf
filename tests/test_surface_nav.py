"""Finding routes over ledges, gaps, launch pads and portals."""
from types import SimpleNamespace

from game.bot_movement import RouteFollower
from game.surface_nav import SurfaceNav


def _floor(x0, x1, y0=0, y1=5, top=0):
    return {(x, y, top - 1) for x in range(x0, x1) for y in range(y0, y1)}


def _moves(nav, a, b, **kwargs):
    return [step.move for step in nav.route(a, b, **kwargs)]


START, FAR = (1.5, 2.5, 0), (12.5, 2.5, 0)


def test_open_floor_is_one_straight_walk():
    nav = SurfaceNav(_floor(0, 15))
    assert _moves(nav, START, FAR) == ["walk"]


def test_goes_round_a_wall():
    nav = SurfaceNav(_floor(0, 15) | {(7, y, z) for y in range(1, 5) for z in range(3)})
    route = nav.route(START, FAR)
    assert route and all(step.move == "walk" for step in route)
    assert min(step.pos[1] for step in route) < 1.0


def test_hops_up_one_block_but_not_two():
    assert "hop" in _moves(SurfaceNav(_floor(0, 7) | _floor(7, 15, top=1)), START, (12.5, 2.5, 1))
    assert not _moves(SurfaceNav(_floor(0, 7) | _floor(7, 15, top=2)), START, (12.5, 2.5, 2))


def test_drops_are_one_way():
    nav = SurfaceNav(_floor(0, 7, top=4) | _floor(7, 15))
    assert "drop" in _moves(nav, (1.5, 2.5, 4), FAR)
    assert not _moves(nav, FAR, (1.5, 2.5, 4))


def test_jumps_gaps_of_three_blocks_but_not_four():
    assert "gap" in _moves(SurfaceNav(_floor(0, 5) | _floor(8, 15)), START, FAR)
    assert not _moves(SurfaceNav(_floor(0, 5) | _floor(9, 15)), START, FAR)


def test_launch_pads_reach_as_high_as_their_speed_allows():
    solid = _floor(0, 7) | _floor(8, 15, top=4)
    goal = (12.5, 2.5, 4)
    pad = lambda speed: [SimpleNamespace(pos=(6.5, 2.5, 0), speed=speed)]
    assert "pad" in _moves(SurfaceNav(solid, pads=pad(10.0)), START, goal)
    assert not _moves(SurfaceNav(solid, pads=pad(8.0)), START, goal)


def test_portals_work_both_ways():
    nav = SurfaceNav(_floor(0, 5) | _floor(50, 60), portals=[SimpleNamespace(a=(3.5, 0.5, 0), b=(52.5, 0.5, 0))])
    assert "portal" in _moves(nav, START, (57.5, 2.5, 0))
    assert "portal" in _moves(nav, (57.5, 2.5, 0), START)


def test_walking_keeps_off_pads_and_portals():
    pad = SimpleNamespace(pos=(7.5, 2.5, 0), speed=10.0)
    nav = SurfaceNav(_floor(0, 15), pads=[pad])
    route = nav.route(START, FAR)
    assert len(route) > 1 and all(step.move == "walk" for step in route)
    assert all(nav.cell_at(step.pos) != nav.cell_at(pad.pos) for step in route)


def test_lanes_go_round_different_sides():
    # A wall across the middle with a way round at each end and a door in the middle.
    wall = {(20, y, z) for y in range(-15, 15) for z in range(3) if abs(y + 0.5) > 1 and abs(y + 0.5) < 13}
    nav = SurfaceNav(_floor(0, 41, -15, 15) | wall)
    crossing = {}
    for lane in (-1, 0, 1):
        route = [(1.5, 0.5, 0)] + [s.pos for s in nav.route((1.5, 0.5, 0), (39.5, 0.5, 0), lane)]
        a, b = next((a, b) for a, b in zip(route, route[1:]) if a[0] <= 20.5 <= b[0])
        crossing[lane] = a[1] + (b[1] - a[1]) * (20.5 - a[0]) / (b[0] - a[0])
    assert crossing[-1] < -12 and abs(crossing[0]) < 1.5 and crossing[1] > 12


def test_unreachable_places_are_not_destinations():
    nav = SurfaceNav(_floor(0, 10) | _floor(4, 6, 2, 4, top=6))
    nav.limit_to([START])
    assert nav.nearest((4.5, 2.5, 6))[2] == 0


def test_bots_stop_short_of_an_edge():
    follower = RouteFollower()
    follower.nav = SurfaceNav(_floor(0, 10))
    me = SimpleNamespace(x=1.5, y=2.5, z=0.9, vz=0.0, on_ground=True)
    follower.set_goal(me, (10.4, 2.5, 0), now=0.0)  # just past the end of the floor
    assert 9.0 < follower.steps[-1].pos[0] < 9.9
    assert follower.floor_ahead(me, 1.0, 0.0)
    me.x = 9.6
    assert not follower.floor_ahead(me, 1.0, 0.0)


def test_only_one_bot_searches_at_a_time():
    nav = SurfaceNav(_floor(0, 10))
    assert nav.take_turn(5.0) and not nav.take_turn(5.0) and not nav.take_turn(5.005)
    assert nav.take_turn(5.0 + 1 / 60)
