"""Classic neutral-flag mode: pickup, drop, return, capture and win."""
import pytest

from game.constants import TEAM_NEUTRAL, TEAM_RED

OPEN_FLOOR = (-50.0, 0.0)


@pytest.fixture
def game(make_server, place):
    server = make_server(server={"flag_return_seconds": 2, "flag_rest_seconds": 0, "captures_to_win": 2, "respawn_seconds": 1})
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


# ---------- After a capture ----------
def _capture(server, runner, flag, place):
    flag.carried_by, flag.at_base = runner, False
    server.gs.players[runner].carrying_flag = TEAM_NEUTRAL
    place(server, runner, *server.mapdata.red_base[:2])
    assert flag.carried_by is None and flag.at_base


def test_the_flag_is_away_for_a_while_after_a_capture(make_server, place, run_ticks):
    server = make_server(server={"flag_rest_seconds": 3})
    runner, flag = server.add_player("Runner", team=TEAM_RED), server.gs.flags[TEAM_NEUTRAL]
    _capture(server, runner, flag, place)
    stand = server.mapdata.neutral_flag_stand
    place(server, runner, *stand[:2])
    run_ticks(server, 2.0)
    assert flag.carried_by is None
    assert 0.5 < server.build_snapshot()["flags"][0]["back_in"] < 1.1
    run_ticks(server, 1.2)
    assert flag.carried_by == runner and flag.away_until == 0.0
    assert _events(server) == ["capture", "flag_back", "pickup"]


def test_by_default_it_is_away_for_as_long_as_the_way_back_takes(make_server):
    server = make_server()
    bases, stand = (server.mapdata.red_base, server.mapdata.blue_base), server.mapdata.neutral_flag_stand
    straight = sum(((b[0] - stand[0]) ** 2 + (b[1] - stand[1]) ** 2) ** 0.5 for b in bases) / 2 / 7.0
    assert straight <= server.game_mode.flag_rest < 2.0 * straight


def test_a_new_match_starts_with_the_flag_on_its_stand(make_server, place):
    server = make_server(server={"flag_rest_seconds": 30})
    runner, flag = server.add_player("Runner", team=TEAM_RED), server.gs.flags[TEAM_NEUTRAL]
    _capture(server, runner, flag, place)
    assert flag.away_until > 0.0
    server.game_mode.reset_match()
    assert flag.away_until == 0.0


def test_bots_wait_beside_the_stand_until_the_flag_is_back(make_server, clock, run_ticks):
    import math

    server = make_server(server={"flag_return_seconds": 5}, bots=2, map_file="configs/maps/frontier.json")
    run_ticks(server, 0.1)
    flag, stand = server.gs.flags[TEAM_NEUTRAL], server.mapdata.neutral_flag_stand
    flag.away_until = clock.t + 4.0
    pid = next(iter(server.bot_brains))
    server.move_player(pid, stand[0] - 6.0, stand[1], stand[2] + 1.0)
    from game.commander.orders import Job, Order

    server.commander_desk.commanders = {t: None for t in server.commander_desk.commanders}
    for other in server.bot_brains.values():
        other.order = None
    brain, me = server.bot_brains[pid], server.gs.players[pid]
    brain.follow(Order(Job.TAKE), 0, server.commander_desk.ground)
    run_ticks(server, 2.5)
    assert 2.0 < math.dist((me.x, me.y), stand[:2]) < 6.0
    run_ticks(server, 2.0)
    assert flag.carried_by == pid
