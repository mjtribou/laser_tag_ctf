"""Commanders and places for arenas with a capture point."""
import math
from dataclasses import replace

import pytest

from game.commander.desk import make_commander
from game.commander.orders import Job, Stance
from game.commander.point_ground import End, Place, PointGround, at, end_of, flag_job, other_end
from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.situation import Enemy, FlagState, Mate, Situation
from game.constants import TEAM_BLUE, TEAM_RED
from game.map_gen import load_from_file
from game.surface_nav import SurfaceNav


@pytest.fixture(scope="module")
def ground():
    m = load_from_file("configs/maps/crossroads.json")
    solid = {tuple(round(p - 0.5) for p in b.pos) for b in m.blocks}
    nav = SurfaceNav(solid, 1.0, m.pads, m.portals, path=m.path)
    nav.limit_to(m.places())
    return PointGround(nav, m, [n.pos for n in m.nav_nodes])


def situation(ground, alive=5, enemies=5, flag=FlagState.HOME, end=End.A, **more):
    """Everyone is in our street. If somebody has a flag, it is the one at ``end``."""
    carrier = 0 if flag is FlagState.OURS else None
    mates = tuple(Mate(i, True, i < alive, 0.0, (-30.0 + i, 0.0, 0.0), i == carrier, 0, 1.0, None) for i in range(5))
    foes = tuple(Enemy(10 + i, i < enemies, None, 99.0, False) for i in range(5))
    spot = mates[0].spot if carrier is not None else ground.flags[end]
    flags = tuple((flag, spot) if e is end else (FlagState.HOME, ground.flags[e]) for e in End)
    return Situation(0.0, TEAM_RED, ground, flag=flag, flag_spot=spot, round=1, flags=flags, mates=mates, enemies=foes, **more)


def near(ground, order):
    """Return which point an order sends someone to."""
    return ground.nearest_end(*ground.centre(order.place)[:2])


def test_both_teams_see_the_same_arena(ground):
    for place in Place:
        for turn in range(5):
            red, blue = ground.spot(TEAM_RED, place, turn), ground.spot(TEAM_BLUE, place, turn)
            assert blue == (-red[0], *red[1:])
            assert ground.seen_by(TEAM_BLUE, *blue) == red
    for end in End:
        red, blue = ground.holding(TEAM_RED, end), ground.holding(TEAM_BLUE, end)
        assert blue == (-red[0], *red[1:])


def test_places_belong_to_an_end():
    assert len(Place) == 21 and [end_of(p) for p in Place][:5] == [None] * 5
    for end in End:
        assert end_of(at(end, "POINT_BACK")) is end and other_end(at(end, "OUR_WAY")) == at(end.other, "OUR_WAY")
    assert other_end(Place["CENTRE"]) == Place["CENTRE"]


def test_our_side_is_the_side_of_our_base(ground):
    assert ground.centre(Place["OUR_BASE"])[0] < 0 < ground.centre(Place["THEIR_BASE"])[0]
    for end in End:
        for ours, theirs in (("FLAG_OURS", "FLAG_THEIRS"), ("OUR_WAY", "THEIR_WAY")):
            assert ground.centre(at(end, ours))[0] < ground.centre(at(end, theirs))[0]
    assert ground.centre(at(End.A, "POINT_BACK"))[1] > 40 and ground.centre(at(End.B, "POINT_BACK"))[1] < -40


def test_going_round_our_side_goes_by_our_base(ground):
    for team, sign in ((TEAM_RED, -1), (TEAM_BLUE, 1)):
        lane = (1 - 0) * ground.side(team)  # Route.OURS
        for start, goal in (ground.points, ground.points[::-1]):
            steps = ground.nav.route(start, goal, lane)
            assert max(sign * s.pos[0] for s in steps) > 15 and min(sign * s.pos[0] for s in steps) > -5


@pytest.mark.parametrize("name", POINT_PERSONALITIES)
def test_every_bot_alive_gets_an_order(ground, name):
    commander = make_commander(name, seed=1, rounds=True)
    number = 0
    for flag in FlagState:
        for end in End:
            for alive, enemies in ((5, 5), (2, 5), (5, 1), (1, 1)):
                number += 1
                s = replace(situation(ground, alive, enemies, flag, end), round=number)
                assert set(commander.decide(s)) == set(range(alive))


def test_an_outnumbered_team_defends(ground):
    commander = make_commander("Comet", seed=1, rounds=True)
    orders = commander.decide(situation(ground, 2, 5, FlagState.THEIRS, End.B))
    assert all(o.job is Job.GO and o.stance is Stance.AMBUSH and near(ground, o) is End.B for o in orders.values())


def test_a_trap_covers_both_points(ground):
    commander = make_commander("Warden", seed=1, rounds=True)
    orders = commander.decide(situation(ground))
    assert commander.plan.startswith("trap")
    assert {near(ground, o) for o in orders.values()} == set(End) and all(o.stance is Stance.AMBUSH for o in orders.values())


def test_everyone_stops_a_capture(ground):
    commander = make_commander("Warden", seed=1, rounds=True)
    orders = commander.decide(situation(ground, 2, 5, FlagState.THEIRS, capture_in=3.0, capture_at=1))
    assert set(orders.values()) == {flag_job(Job.HUNT, End.B)}


def test_some_go_to_the_far_point(ground):
    """Jester always does, and sends someone to the near one to be seen there."""
    s = replace(situation(ground, flag=FlagState.OURS), mates=tuple(replace(m, spot=(-3.0, 17.0, 1.0)) for m in situation(ground, flag=FlagState.OURS).mates))
    orders = make_commander("Jester", seed=1, rounds=True).decide(s)
    assert end_of(orders[0].place) is End.B and any(near(ground, o) is End.A for o in orders.values())
    assert end_of(make_commander("Comet", seed=1, rounds=True).decide(s)[0].place) is End.A


def test_unknown_commanders_are_refused():
    with pytest.raises(ValueError):
        make_commander("Blitz", rounds=True)  # one for the other kind of arena


def test_defenders_watch_the_ways_in_from_a_distance(ground):
    for end in End:
        for name in ("POINT_FRONT", "POINT_OURS", "POINT_THEIRS", "POINT_BACK"):
            for turn in range(4):
                spot, watched = ground.spot(TEAM_RED, at(end, name), turn), ground.watch(TEAM_RED, at(end, name), turn)
                assert watched is not None and math.dist(spot, watched) > 6.0


def test_some_defenders_look_where_the_flag_comes_from(ground):
    place = at(End.A, "POINT_FRONT")
    turn = place % 2
    for team, sign in ((TEAM_RED, 1), (TEAM_BLUE, -1)):
        theirs, ours = (ground.watch(team, place, turn, (sign * x, 30.0, 0.0)) for x in (33.0, -33.0))
        assert sign * (theirs[0] - ours[0]) > 5.0


def test_the_arena_is_surveyed_before_anyone_plays(make_server, monkeypatch):
    from game.commander import spots

    surveys, survey = [], spots.SpotMap._sight
    monkeypatch.setattr(spots.SpotMap, "_sight", lambda self, heights: surveys.append(1) or survey(self, heights))
    server = make_server(bots=2, map_file="configs/maps/crossroads.json", server={"bot": {"fill": True, "per_team_target": 2, "commanders": {"red": "Viper", "blue": "Comet"}}})
    server.commander_desk.prepare()
    done = len(surveys)
    assert done
    server.commander_desk.prepare()
    server.commander_desk.ground.spots
    assert len(surveys) == done
