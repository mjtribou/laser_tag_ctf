"""A bent arena is seen as a straight one, the same way by both teams."""
import math

import pytest

from game.arena_path import ArenaPath
from game.commander.orders import Ground, Job, Lane, Order, go, place
from game.constants import TEAM_BLUE, TEAM_RED

BENT = ArenaPath([(-82, 33), (0, 33), (0, -33), (82, -33)], 15)


@pytest.mark.parametrize("spot, along, left", [
    ((-82, 33), 0, 0), ((-40, 43), 42, 10), ((-40, 23), 42, -10), ((0, 0), 115, 0), ((10, 0), 115, 10), ((82, -33), 230, 0), ((-90, 33), -8, 0),
])
def test_positions_along_a_bent_path(spot, along, left):
    assert BENT.length == 230
    assert BENT.locate(*spot) == pytest.approx((along, left))
    assert BENT.point(along, left) == pytest.approx(spot)


def test_both_teams_see_a_bent_arena_alike():
    for x, y in ((-60, 40), (5, 12), (-12, 30), (70, -20)):
        there, back = BENT.locate(x, y), BENT.locate(-x, -y)
        assert there[0] + back[0] == pytest.approx(230) and there[1] == pytest.approx(-back[1])


def test_places_on_a_dog_leg_follow_it(make_server):
    server = make_server(map_file="configs/maps/switchback.json")
    ground = server.commander_desk.ground
    m = server.mapdata
    for team, base in ((TEAM_RED, m.red_base), (TEAM_BLUE, m.blue_base)):
        assert ground.seen_by(team, *base) == pytest.approx((-115, 0, 0))
        assert ground.seen_by(team, *m.neutral_flag_stand)[:2] == pytest.approx((0, 0))
    # Half way to the flag is still in the first street, and left of it is the outer side.
    left, right = (ground.spot(TEAM_RED, place(1, lane)) for lane in (Lane.LEFT, Lane.RIGHT))
    assert left[0] < -15 and right[0] < -15 and left[1] > 33 > right[1]
    # What is left for red on the way out is left for blue as well.
    assert ground.spot(TEAM_BLUE, place(1, Lane.LEFT)) == (-left[0], -left[1], left[2])


def test_lanes_differ_on_a_dog_leg(make_server):
    server = make_server(map_file="configs/maps/switchback.json")
    m, nav = server.mapdata, server.nav

    def side(lane):
        steps = [s.pos for s in nav.route(m.red_base, m.neutral_flag_stand, lane) if -60 < s.pos[0] < -20]
        return sum(BENT.locate(x, y)[1] for x, y, _ in steps) / max(1, len(steps))

    assert side(1) > side(-1) + 5


def test_the_alley_on_a_dog_leg_is_only_for_the_right_lane(make_server):
    server = make_server(map_file="configs/maps/switchback.json")
    m, nav = server.mapdata, server.nav

    def through_alley(lane):
        return any(s.pos[0] < -15 and s.pos[1] < 15 for s in nav.route(m.red_base, m.neutral_flag_stand, lane))

    assert [through_alley(lane) for lane in (-1, 0, 1)] == [True, False, False]
