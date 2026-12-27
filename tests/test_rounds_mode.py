"""Rounds mode: secure, hold, recover, elimination and draw."""
import pytest

from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

ROUNDS = {
    "enabled": True,
    "to_win": 3,
    "hold_seconds": 4.0,
    "pickup_seconds": 1.0,
    "setup_seconds": 1.0,
    "round_seconds": 10.0,
}


@pytest.fixture
def game(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS})
    red, blue = server.add_player("Red"), server.add_player("Blue")
    assert [server.gs.players[p].team for p in (red, blue)] == [TEAM_RED, TEAM_BLUE]
    run_ticks(server, 1.2)
    assert server.game_mode.round_phase == "neutral"
    return server, red, blue


def _secure_for_red(server, red, place):
    flag = server.gs.flags[TEAM_NEUTRAL]
    flag.carried_by, flag.at_base = red, False
    place(server, red, *server.mapdata.red_base[:2])
    assert server.game_mode.round_phase == "secured"
    assert (flag.x, flag.y, flag.z) == tuple(server.mapdata.red_flag_stand)


def test_players_do_not_respawn_during_a_round(game, run_ticks):
    server, red, _ = game
    extra = server.add_player("Extra")
    server._handle_player_death(extra)
    run_ticks(server, 3.0)
    assert not server.gs.players[extra].alive


def test_defending_the_flag_until_time_runs_out_wins(game, place, run_ticks):
    server, red, blue = game
    _secure_for_red(server, red, place)
    assert server.team_captures == {TEAM_RED: 0, TEAM_BLUE: 0}
    run_ticks(server, 4.2)
    assert server.team_captures == {TEAM_RED: 1, TEAM_BLUE: 0}
    assert server.game_mode.round_phase == "intermission"


def test_attackers_recover_the_flag(game, place, run_ticks):
    server, red, blue = game
    _secure_for_red(server, red, place)
    stand = server.mapdata.red_flag_stand
    place(server, blue, stand[0], stand[1], settle=0.5)
    assert 0.0 < server.game_mode.round_pickup_progress < 1.0
    run_ticks(server, 0.8)
    assert server.team_captures == {TEAM_RED: 0, TEAM_BLUE: 1}


def test_leaving_the_flag_resets_recovery(game, place):
    server, red, blue = game
    _secure_for_red(server, red, place)
    stand = server.mapdata.red_flag_stand
    place(server, blue, stand[0], stand[1], settle=0.5)
    place(server, blue, 50.0, 0.0)
    assert server.game_mode.round_pickup_progress == 0.0


def test_eliminating_a_team_wins_and_the_next_round_revives_everyone(game, run_ticks):
    server, red, blue = game
    server._handle_player_death(red, attacker=blue)
    run_ticks(server, 0.1)
    assert server.team_captures == {TEAM_RED: 0, TEAM_BLUE: 1}
    run_ticks(server, 1.2)
    assert server.game_mode.round_index == 2
    assert all(p.alive for p in server.gs.players.values())


def test_round_expires_as_a_draw(game, run_ticks):
    server, _, _ = game
    run_ticks(server, 10.0)
    assert server.team_captures == {TEAM_RED: 0, TEAM_BLUE: 0}
    assert "round_draw" in [m["event"] for m in server.messagefeed]


def test_winning_enough_rounds_ends_the_match(game, run_ticks):
    server, red, blue = game
    for _ in range(3):
        server._handle_player_death(red, attacker=blue)
        run_ticks(server, 1.3)
    assert server.match_over and server.winner == TEAM_BLUE
