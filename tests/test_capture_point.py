"""Rounds with two flags, two capture points and no respawns."""
import math

import pytest

from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED
from game.modes import CapturePointMode, NeutralFlagGameMode

CROSSROADS = "configs/maps/crossroads.json"
ROUNDS = {"to_win": 3, "hold_seconds": 5.0, "round_seconds": 20.0, "ready_seconds": 1.0, "after_seconds": 2.0}


@pytest.fixture
def game(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS}, map_file=CROSSROADS)
    red, blue = server.add_player("Red"), server.add_player("Blue")
    assert [server.gs.players[p].team for p in (red, blue)] == [TEAM_RED, TEAM_BLUE]
    run_ticks(server, 1.1)
    assert server.game_mode.phase == "live"
    return server, red, blue


def _put(server, pid, spot):
    server.move_player(pid, spot[0], spot[1], spot[2] + 1.0)


def _events(server):
    return [m["event"] for m in server.messagefeed]


def _wins(server):
    return server.team_captures[TEAM_RED], server.team_captures[TEAM_BLUE]


def test_the_arena_decides_which_game_is_played(make_server):
    assert isinstance(make_server(map_file=CROSSROADS).game_mode, CapturePointMode)
    assert type(make_server().game_mode) is NeutralFlagGameMode


def test_everyone_waits_for_the_start(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS}, map_file=CROSSROADS)
    pid = server.add_player("Red")
    me = server.gs.players[pid]
    _put(server, pid, server.mapdata.red_base)  # not right in front of a wall, as chance may have it
    run_ticks(server, 0.3)
    was = me.x, me.y
    server.inputs[pid] = {"mz": 1.0, "yaw": -90.0, "fire": True}
    run_ticks(server, 0.5)
    assert (me.x, me.y) == pytest.approx(was, abs=0.05) and not server.recent_beams
    run_ticks(server, 1.0)
    assert math.dist((me.x, me.y), was) > 0.9


@pytest.mark.parametrize("team, flag, point", [(TEAM_RED, 0, 0), (TEAM_BLUE, 0, 1), (TEAM_RED, 1, 0), (TEAM_BLUE, 1, 1)])
def test_either_team_wins_with_either_flag_at_either_point(game, run_ticks, team, flag, point):
    server, red, blue = game
    pid = red if team == TEAM_RED else blue
    m = server.mapdata
    _put(server, pid, m.flag_stands[flag])
    run_ticks(server, 0.3)
    assert server.gs.flags[TEAM_NEUTRAL + flag].carried_by == pid
    _put(server, pid, m.capture_points[point])
    run_ticks(server, 4.5)
    capture = server.game_mode.snapshot(0.0)["capture"]
    assert _wins(server) == (0, 0) and (capture["team"], capture["point"]) == (team, point) and 0.0 < capture["seconds"] < 1.0
    run_ticks(server, 0.7)
    assert _wins(server) == ((1, 0) if team == TEAM_RED else (0, 1))
    assert server.game_mode.result == {"team": team, "why": "capture"}
    assert server.gs.players[pid].captures == 1


def test_only_one_flag_can_be_carried_at_a_time(game, run_ticks):
    server, red, blue = game
    server.add_player("Red2", team=TEAM_RED)
    server.game_mode._playing = {TEAM_RED}  # so that the round goes on
    first, second = server.gs.flags.values()
    _put(server, red, server.mapdata.flag_stands[0])
    run_ticks(server, 0.3)
    _put(server, blue, server.mapdata.flag_stands[1])
    run_ticks(server, 0.5)
    assert first.carried_by == red and second.carried_by is None and second.at_base
    server._handle_player_death(red, attacker=blue)  # which unlocks the other
    run_ticks(server, 0.3)
    assert first.carried_by is None and first.at_base and second.carried_by == blue


def test_going_to_the_other_point_starts_the_capture_over(game, run_ticks):
    server, red, _ = game
    _put(server, red, server.mapdata.flag_stands[0])
    run_ticks(server, 0.3)
    for point in server.mapdata.capture_points:
        _put(server, red, point)
        run_ticks(server, 4.0)
    assert server.game_mode.at == 1 and server.game_mode.held < 4.2 and _wins(server) == (0, 0)


def test_leaving_the_point_starts_the_capture_over(game, run_ticks):
    server, red, _ = game
    m = server.mapdata
    _put(server, red, m.flag_stands[0])
    run_ticks(server, 0.3)
    _put(server, red, m.capture_points[0])
    run_ticks(server, 4.0)
    _put(server, red, m.red_base)
    run_ticks(server, 0.1)
    assert server.game_mode.held == 0.0
    _put(server, red, m.capture_points[0])
    run_ticks(server, 4.0)
    assert _wins(server) == (0, 0)
    run_ticks(server, 1.3)
    assert _wins(server) == (1, 0)


def test_being_on_the_point_without_the_flag_does_nothing(game, run_ticks):
    server, red, _ = game
    _put(server, red, server.mapdata.capture_points[1])
    run_ticks(server, 6.0)
    assert server.game_mode.holder is None and _wins(server) == (0, 0)


def test_a_dropped_flag_goes_home_at_once(game, run_ticks):
    server, red, blue = game
    server.add_player("Red2", team=TEAM_RED)
    flag = server.gs.flags[TEAM_NEUTRAL]
    server.game_mode._playing = {TEAM_RED}  # so that the round goes on
    _put(server, red, server.mapdata.flag_stands[0])
    run_ticks(server, 0.3)
    _put(server, red, (-25.0, 0.0, 0.0))
    run_ticks(server, 0.3)
    server._handle_player_death(red, attacker=blue)
    assert flag.at_base and flag.carried_by is None and (flag.x, flag.y, flag.z) == pytest.approx(server.mapdata.flag_stands[0])
    _put(server, blue, (-25.0, 0.0, 0.0))
    run_ticks(server, 0.3)
    assert flag.at_base and flag.carried_by is None, "there is nothing where it was dropped"
    _put(server, blue, server.mapdata.flag_stands[0])
    run_ticks(server, 0.3)
    assert flag.carried_by == blue


def test_nobody_comes_back_until_the_next_round(game, run_ticks):
    server, red, blue = game
    server._handle_player_death(red, attacker=blue)
    run_ticks(server, 0.1)
    assert server.game_mode.result == {"team": TEAM_BLUE, "why": "elimination"} and _wins(server) == (0, 1)
    run_ticks(server, 1.5)
    assert not server.gs.players[red].alive
    run_ticks(server, 0.6)
    assert server.game_mode.phase == "ready" and server.game_mode.round == 2
    assert all(p.alive for p in server.gs.players.values())
    assert abs(server.gs.players[blue].x - server.mapdata.blue_base[0]) < 6.0


def test_the_last_two_going_together_is_a_draw(game, run_ticks):
    server, red, blue = game
    for pid in (red, blue):
        server._handle_player_death(pid)
    run_ticks(server, 0.1)
    assert server.game_mode.result == {"team": None, "why": "elimination"} and _wins(server) == (0, 0)
    assert "round_draw" in _events(server)


def test_running_out_of_time_is_a_draw(game, run_ticks):
    server, *_ = game
    run_ticks(server, 20.0)
    assert server.game_mode.result == {"team": None, "why": "time"} and _wins(server) == (0, 0)


def test_enough_rounds_win_the_match_and_a_new_one_starts(game, run_ticks):
    server, red, blue = game
    server.cfg["server"]["match_restart_seconds"] = 2.0
    for _ in range(3):
        run_ticks(server, 0.1)
        server._handle_player_death(blue, attacker=red)
        run_ticks(server, 0.1)
        if not server.match_over:
            run_ticks(server, 3.1)
    assert server.match_over and server.winner == TEAM_RED and server.build_snapshot()["rounds"]["phase"] == "complete"
    run_ticks(server, 2.1)
    assert not server.match_over and _wins(server) == (0, 0) and server.game_mode.round == 1
    assert all(p.alive for p in server.gs.players.values())


def test_whoever_joins_during_a_round_waits_for_the_next(game, run_ticks):
    server, red, blue = game
    late = server.add_player("Late")
    run_ticks(server, 0.5)
    assert not server.gs.players[late].alive and server.game_mode.phase == "live"
    server._handle_player_death(red, attacker=blue)
    run_ticks(server, 2.2)
    assert server.gs.players[late].alive


def test_bots_make_up_the_teams_only_between_rounds(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS}, map_file=CROSSROADS, bots=2)
    run_ticks(server, 1.2)
    assert server.game_mode.phase == "live" and len(server.gs.players) == 4
    server.add_player("Person")
    run_ticks(server, 0.5)
    assert len(server.gs.players) == 5
    server.game_mode._end(None, "time")
    run_ticks(server, 2.2)
    assert len(server.gs.players) == 4


# ---------- Watching while out ----------
def test_you_watch_teammates_one_after_the_other():
    from render.watching import SOON, Watching

    players = [{"pid": i, "team": i % 2, "alive": True} for i in range(1, 7)]
    me, watching = players[0], Watching()
    assert watching.update(0.0, me, players, False) is None
    me["alive"] = False
    assert watching.update(1.0, me, players, False) is None
    assert watching.update(1.0 + SOON, me, players, False) == 3
    assert watching.update(3.0, me, players, True) == 5
    assert watching.update(3.1, me, players, True) == 5  # still the same press
    watching.update(3.2, me, players, False)
    assert watching.update(3.3, me, players, True) == 3
    players[2]["alive"] = False
    assert watching.update(3.4, me, players, True) == 5
    me["alive"] = True
    assert watching.update(4.0, me, players, False) is None


def test_the_view_from_behind_stays_out_of_walls():
    from render.watching import BEHIND, camera_behind

    assert camera_behind((0.5, 0.5, 1.0), 0.0, 0.0, set(), 1.0) == pytest.approx((0.5, 0.5 - BEHIND, 2.0))
    wall = {(x, -2, z) for x in range(-3, 4) for z in range(5)}
    assert camera_behind((0.5, 0.5, 1.0), 0.0, 0.0, wall, 1.0)[1] == pytest.approx(-0.7)
