import pytest

from game.constants import TEAM_BLUE, TEAM_RED


def _teams(server):
    out = {TEAM_RED: [0, 0], TEAM_BLUE: [0, 0]}  # [humans, bots]
    for p in server.gs.players.values():
        out[p.team][1 if p.is_bot else 0] += 1
    return out


def test_bots_make_room_for_humans_and_come_back(make_server, run_ticks):
    server = make_server(bots=3)
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [0, 3], TEAM_BLUE: [0, 3]}

    humans = [server.add_player("H1"), server.add_player("H2")]
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [1, 2], TEAM_BLUE: [1, 2]}

    for pid in humans:
        server.remove_player(pid)
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [0, 3], TEAM_BLUE: [0, 3]}


def test_bot_names_match_team_and_are_unique(make_server, run_ticks):
    server = make_server(bots=3)
    run_ticks(server, 0.1)
    pid = server.add_player("H")
    run_ticks(server, 0.1)
    server.remove_player(pid)
    run_ticks(server, 0.1)
    names = [(p.name, p.team) for p in server.gs.players.values()]
    assert len(set(names)) == 6
    assert all(n.startswith("BotR" if t == TEAM_RED else "BotB") for n, t in names)


def test_more_humans_than_target_is_allowed(make_server, run_ticks):
    server = make_server(bots=1)
    for i in range(4):
        server.add_player(f"H{i}")
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [2, 0], TEAM_BLUE: [2, 0]}


def test_no_bot_reinforcements_during_a_live_round(make_server, run_ticks):
    server = make_server(
        bots=2, server={"rounds": {"enabled": True, "setup_seconds": 0.2, "round_seconds": 60.0}}
    )
    human = server.add_player("H")
    run_ticks(server, 0.5)
    assert server.game_mode.round_phase == "neutral"
    server.remove_player(human)
    run_ticks(server, 0.05)
    assert len(server.gs.players) == 3
