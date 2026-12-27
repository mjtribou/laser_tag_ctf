"""Classic neutral-flag mode: pickup, drop, return, capture and win."""
import pytest

from game.constants import TEAM_NEUTRAL, TEAM_RED

OPEN_FLOOR = (-50.0, 0.0)


@pytest.fixture
def game(make_server, place):
    server = make_server(server={"flag_return_seconds": 2, "captures_to_win": 2, "respawn_seconds": 1})
    runner = server.add_player("Runner")
    place(server, runner, *OPEN_FLOOR)
    return server, runner, server.gs.flags[TEAM_NEUTRAL]


def _drop_on_floor(flag, x, y):
    flag.at_base, flag.carried_by = False, None
    flag.x, flag.y, flag.z = x, y, 1.0


def _events(server):
    return [m["event"] for m in server.messagefeed]


def test_walking_onto_the_flag_picks_it_up_and_it_follows(game, place):
    server, runner, flag = game
    _drop_on_floor(flag, *OPEN_FLOOR)
    place(server, runner, *OPEN_FLOOR)
    assert flag.carried_by == runner
    assert server.gs.players[runner].carrying_flag == TEAM_NEUTRAL
    assert _events(server) == ["pickup"]

    player = place(server, runner, -45.0, 2.0)
    assert (flag.x, flag.y) == pytest.approx((player.x, player.y), abs=0.01)


def test_flag_out_of_reach_is_not_picked_up(game, run_ticks):
    server, _, flag = game
    _drop_on_floor(flag, OPEN_FLOOR[0] + 2.0, OPEN_FLOOR[1])
    run_ticks(server, 0.2)
    assert flag.carried_by is None


def test_flag_drops_on_death_then_returns_home(game, place, run_ticks):
    server, runner, flag = game
    _drop_on_floor(flag, *OPEN_FLOOR)
    place(server, runner, *OPEN_FLOOR)
    server._handle_player_death(runner)
    assert flag.carried_by is None and not flag.at_base
    assert (flag.x, flag.y) == pytest.approx(OPEN_FLOOR, abs=0.1)
    assert _events(server) == ["pickup", "drop"]

    run_ticks(server, 1.5)
    assert not flag.at_base
    run_ticks(server, 1.0)
    assert flag.at_base
    assert (flag.x, flag.y, flag.z) == tuple(server.mapdata.neutral_flag_stand)


def test_delivering_the_flag_scores_and_enough_captures_win(game, place):
    server, runner, flag = game
    player = server.gs.players[runner]
    assert player.team == TEAM_RED
    base = server.mapdata.red_base
    for capture in (1, 2):
        _drop_on_floor(flag, *OPEN_FLOOR)
        place(server, runner, *OPEN_FLOOR)
        assert flag.carried_by == runner
        place(server, runner, base[0], base[1])
        assert server.team_captures[TEAM_RED] == player.captures == capture
        assert flag.at_base and flag.carried_by is None and player.carrying_flag is None
    assert server.match_over and server.winner == TEAM_RED


def test_enemy_base_does_not_score(game, place):
    server, runner, flag = game
    _drop_on_floor(flag, *OPEN_FLOOR)
    place(server, runner, *OPEN_FLOOR)
    base = server.mapdata.blue_base
    place(server, runner, base[0], base[1])
    assert flag.carried_by == runner
    assert server.team_captures[TEAM_RED] == 0
