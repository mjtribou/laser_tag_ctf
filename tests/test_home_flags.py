"""Arenas with a flag beside each base, where either team brings either flag to one of two points."""
import numpy as np
import pytest

from game.commander.desk import make_commander
from game.commander.hints import Adviser
from game.commander.orders import Job
from game.commander.point_features import see
from game.commander.point_ground import End, Place, flag_job
from game.commander.situation import look
from game.constants import TEAM_BLUE, TEAM_RED
from game.map_gen import load_from_file
from training.match import Match, Setup
from training.plan import KINDS

ARENAS = KINDS["plans"].usual


@pytest.fixture(scope="module", params=ARENAS)
def match(request):
    m = Match(Setup(request.param, "Warden", "Warden", seed=3, seconds=60.0, per_team=3, to_win=9, pauses=False))
    with m.world():
        while m.server.game_mode.phase != "live":
            m.tick()
        yield m


def _look(match, team):
    desk = match.server.commander_desk
    return look(match.server, team, desk.ground, match.clock, desk.orders[team], {}, (0.0, 0.0, 0.0))


def test_the_arena_says_whose_flag_is_whose():
    assert all(load_from_file(f"configs/maps/{a}.json").flags_at_home for a in ARENAS)
    assert not any(load_from_file(f"configs/maps/{a}.json").flags_at_home for a in ("crossroads", "longreach", "frontier"))


def test_both_teams_see_their_own_flag_first(match):
    for team in (TEAM_RED, TEAM_BLUE):
        flags = _look(match, team).flags
        assert flags[0][1][0] < 0.0 < flags[1][1][0], "each commander sees its base on the left"


def test_looking_the_other_way_round_swaps_the_points_but_not_the_flags(match):
    spots = match.server.commander_desk.ground.spots
    plain, mirrored = spots.told(False), spots.told(True)
    assert np.allclose(plain[:, 6:8], mirrored[:, 6:8]) and np.allclose(plain[:, 8], mirrored[:, 9])
    s = _look(match, TEAM_RED)
    assert see(s).whole.shape == see(s, mirror=True).whole.shape


def test_places_named_after_flags_are_on_the_way_to_the_points(match):
    ground = match.server.commander_desk.ground
    for end in End:
        for name in ("FLAG_OURS", "FLAG_THEIRS"):
            x, y, _ = ground._centres[Place[f"{name}_{end.name}"]]
            assert abs(x) < 25.0 and 0.0 < y / ground.points[end][1] < 0.8


def test_whoever_is_to_get_a_flag_gets_the_nearest(match):
    server, desk = match.server, match.server.commander_desk
    for me in server.gs.players.values():
        for end in End:
            job, at, text, _ = Adviser(desk)._now(me, flag_job(Job.TAKE, end), desk.ground, end, 0, match.clock)
            if job == "take":
                own = server.mapdata.flag_stands[me.team]
                assert at == pytest.approx(own) and text == f"Take your flag to {end.name}"


@pytest.mark.parametrize("arena, names", zip(ARENAS, [("Comet", "Viper"), ("Mantis", "Gambit"), ("Viper", "Convoy"), ("Phalanx", "Comet")]))
def test_a_match_is_about_both_flags_and_both_points(arena, names):
    m = Match(Setup(arena, *(make_commander(n, 5, rounds=True) for n in names), seed=5, seconds=100.0, per_team=5, to_win=9, pauses=False))
    states = set()

    def watch():
        states.update(f.at_base or f.carried_by is not None for f in m.server.gs.flags.values())

    result = m.run(watch)
    assert states == {True}, "a flag is on its stand or carried, never on the floor"
    assert any(e[1] == "pickup" and e[0] < 20.0 for e in result.events), "nobody has to fight for the first one"
