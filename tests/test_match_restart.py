import pytest

from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

ROUNDS = {"enabled": True, "to_win": 1, "setup_seconds": 1.0, "round_seconds": 60.0}


@pytest.mark.parametrize("rounds", [None, ROUNDS])
def test_match_restarts_after_delay(make_server, run_ticks, rounds):
    cfg = {"match_restart_seconds": 3.0}
    if rounds:
        cfg["rounds"] = rounds
    server = make_server(server=cfg)
    a, b = server.add_player("A"), server.add_player("B")
    run_ticks(server, 1.5)

    if rounds:
        server.game_mode._award_round(TEAM_BLUE, "hold")
    else:
        server.team_captures[TEAM_BLUE] = 3
    server.gs.players[a].tags = 5
    flag = server.gs.flags[TEAM_NEUTRAL]
    flag.carried_by, flag.at_base = b, False
    run_ticks(server, 1.0)

    assert server.match_over and server.winner == TEAM_BLUE
    assert 0.0 < server.build_snapshot()["match_restart_in"] < 3.0

    run_ticks(server, 2.5)
    assert not server.match_over and server.winner is None
    assert "match_restart_in" not in server.build_snapshot()
    assert server.team_captures == {TEAM_RED: 0, TEAM_BLUE: 0}
    assert server.gs.players[a].tags == 0
    assert flag.carried_by is None and flag.at_base
    assert all(p.alive for p in server.gs.players.values())

    if rounds:
        run_ticks(server, 1.5)
        assert server.game_mode.round_phase == "neutral"
        assert server.game_mode.round_index == 1
