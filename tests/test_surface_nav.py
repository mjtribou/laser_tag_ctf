"""Finding routes over ledges, gaps, launch pads and portals."""
import copy
import math
import random
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from game import route_book, surface_nav
from game.bot_movement import RouteFollower
from game.surface_nav import SurfaceNav
from training.match import Match, Setup
from training.plan import KINDS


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


def _big_hall():
    """A floor with walls across it, large enough that searches take several turns."""
    walls = {(x, y, z) for x in range(10, 150, 20) for y in range(60) if (y // 10 + x // 20) % 3 for z in range(3)}
    return SurfaceNav(_floor(0, 160, 0, 60) | walls)


def test_long_searches_are_spread_over_ticks(monkeypatch):
    monkeypatch.setattr(surface_nav, "TURN_CELLS", 100)
    nav, now = _big_hall(), 100.0
    goal = (155.5, 30.5, 0)
    follower = RouteFollower()
    follower.nav, follower.lane = nav, 1
    me = SimpleNamespace(x=2.5, y=30.5, z=0.9, vz=0.0, on_ground=True)
    follower.set_goal(me, goal, now)
    assert follower.steps == [] and follower.steer(me, now) == (0.0, 0.0, False)  # still looking
    ticks = 0
    while not follower.steps:
        now += 1 / 60
        ticks += 1
        follower.steer(me, now)
        assert ticks < 60
    assert ticks > 1
    assert follower.steps[:-1] == _big_hall().route((2.5, 30.5, 0), goal, 1)
    # While looking for the next route, the old one still counts.
    follower.set_goal(me, (155.5, 2.5, 0), now + 5)
    assert follower.goal == goal and follower.steer(me, now + 5)[:2] != (0.0, 0.0)
    follower.new_life()
    assert follower.steps == [] and follower._search is None


def test_ways_home_are_ready_and_no_longer_than_a_search():
    base, away = (2.5, 30.5, 0), (155.5, 12.5, 0)
    searched, ready = _big_hall(), _big_hall()
    ready.limit_to([base])
    for lane in (-1, 0, 1):
        try:
            next(ready.search(away, base, lane))
            raise AssertionError("a way home should not need searching for")
        except StopIteration as found:
            home = found.value
        assert home and math.dist(home[-1].pos, base) < 0.1
    assert ready.route_length(away, ready.route(away, base)) <= searched.route_length(away, searched.route(away, base)) + 1.0
    assert ready.route(base, base) == []


# ---------- Books with routes ----------
@pytest.mark.parametrize("town", KINDS["assault"].arenas)
def test_the_books_with_routes_fit_the_towns_and_lead_there(town):
    """If this fails after changing a town or how robots move: python -m tools.make_routes"""
    nav = Match(Setup(town, seed=1, seconds=10.0, per_team=1)).server.nav
    goals = sorted({goal for goal, _, _ in nav._signs})
    assert len(goals) >= 500, "the book is not for this town as it is now"
    searched = copy.copy(nav)
    searched._signs, searched._routes = {}, OrderedDict()
    dice, places = random.Random(3), sorted(nav.reachable)
    for _ in range(60):
        start, goal, lane, likes = nav.point(dice.choice(places)), nav.point(dice.choice(goals)), dice.choice((-1, 0, 1)), dice.choice((-1, 0, 1))
        try:
            next(nav.search(start, goal, lane, likes))
            raise AssertionError("it should not need searching for")
        except StopIteration as found:
            steps = found.value
        by_search = searched.route(start, goal, lane, likes)
        assert bool(steps) == bool(by_search)
        if steps:
            assert steps[-1].pos == pytest.approx(goal)
    assert nav.signs_to(goals[7]) == {(lane, likes): bytes(row) for (goal, lane, likes), row in nav._signs.items() if goal == goals[7]}


def test_a_book_for_another_arena_is_not_used(tmp_path, monkeypatch):
    nav = _big_hall()
    nav.limit_to([(2.5, 30.5, 0)])
    here = nav.cell_at((100.5, 12.5, 0))
    monkeypatch.setattr(route_book, "FOLDER", tmp_path)
    route_book.write(tmp_path / "hall.npz", nav, {here: nav.signs_to(here)})
    same, other = _big_hall(), _big_hall()
    same.limit_to([(2.5, 30.5, 0)], "hall")
    assert (here, 0, 0) in same._signs
    other.cells.remove(sorted(other.cells)[500])
    other.limit_to([(2.5, 30.5, 0)], "hall")
    assert (here, 0, 0) not in other._signs
    route_book._read.cache_clear()


def test_what_is_made_once_does_not_go_by_the_book():
    """The numbers of the spots hang on some routes, and throws and commanders on those numbers."""
    nav = copy.copy(Match(Setup("saltmarket", seed=1, seconds=10.0, per_team=1)).server.nav)
    nav._made, known = None, []
    nav.make_once(lambda: known.append(len(nav._signs)))
    assert known == [len(nav._signs_home)] and len(nav._signs) > 10 * known[0]
