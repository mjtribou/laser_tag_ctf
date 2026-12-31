"""Launch pads, portals, falling, and flags at different heights."""
import json
import math

import pytest

from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

STAND = 0.9


@pytest.fixture
def arena(make_server, tmp_path):
    """A small arena: a floor at 0, a deck above the flag at 4, a pad and a pair of portals."""

    def _make(**changes):
        data = {
            "bounds": [40, 20], "red_base": [-15, 0, 0], "blue_base": [15, 0, 0], "neutral_flag_stand": [0, 0, 0],
            "blocks": [{"pos": [0, 0, -0.5], "size": [40, 20, 1]}, {"pos": [0, 0, 3.5], "size": [6, 6, 1]}],
            "pads": [{"pos": [-8.5, 5.5, 0], "speed": 10}],
            "portals": [{"a": [-8.5, -5.5, 0], "b": [8.5, -5.5, 0]}],
            **changes,
        }
        path = tmp_path / "small.json"
        path.write_text(json.dumps(data))
        return make_server(map_file=str(path))

    return _make


def _put(server, pid, x, y, floor):
    server.move_player(pid, x, y, floor + STAND + 0.05)
    server.inputs[pid] = {"yaw": 0}
    return server.gs.players[pid]


def test_pad_launches_and_ordinary_jumps_stay_ordinary(arena, run_ticks):
    server = arena()
    player = _put(server, server.add_player("A", team=TEAM_RED), -8.5, 5.5, 0)
    top = 0.0

    def watch():
        nonlocal top
        top = max(top, player.z - STAND)

    run_ticks(server, 1.5, watch)
    assert 4.5 < top < 5.5
    _put(server, player.pid, -12.0, 5.5, 0)
    run_ticks(server, 3.0)
    top = 0.0
    server.inputs[player.pid] = {"yaw": 0, "jump": True}
    run_ticks(server, 0.6, watch)
    assert 1.0 < top < 1.6


def test_portal_moves_a_player_once(arena, run_ticks):
    server = arena()
    player = _put(server, server.add_player("A", team=TEAM_RED), -8.5, -5.5, 0)
    kinds = []
    run_ticks(server, 1.0, lambda: kinds.extend(e["kind"] for e in server._recent_effects[len(kinds):]))
    assert abs(player.x - 8.5) < 0.5 and abs(player.y + 5.5) < 0.5
    assert abs(player.vx) < 1.0
    assert kinds.count("portal") == 2  # one at each end
    # Running off its edge and turning round does not.
    server.inputs[player.pid] = {"yaw": -90, "mz": 1.0}
    path = []
    run_ticks(server, 0.2, lambda: path.append(player.x))
    server.inputs[player.pid] = {"yaw": 90, "mz": 1.0}
    run_ticks(server, 0.4, lambda: path.append(player.x))
    # Past the portal's edge at 9.2, but not clear of it at 10, and back over the middle.
    assert 9.2 < max(path) < 10.0 and 7.0 < player.x < 8.5
    # Moving away and coming back does.
    _put(server, player.pid, 5.0, -5.5, 0)
    run_ticks(server, 0.2)
    _put(server, player.pid, 8.5, -5.5, 0)
    run_ticks(server, 0.2)
    assert player.x < -8.0


def test_falling_counts_as_out_and_returns_the_flag(arena, run_ticks):
    server = arena()
    player = server.gs.players[server.add_player("A", team=TEAM_RED)]
    flag = server.gs.flags[TEAM_NEUTRAL]
    flag.carried_by, flag.at_base, player.carrying_flag = player.pid, False, TEAM_NEUTRAL
    _put(server, player.pid, 25.0, 0.0, 0)
    run_ticks(server, 2.0)
    assert not player.alive and player.carrying_flag is None
    assert flag.at_base and flag.carried_by is None and (flag.x, flag.y) == (0.0, 0.0)
    assert server.killfeed[-1]["cause"] == "fall"


def test_dropped_flag_settles_on_the_floor_below(arena):
    server = arena()
    server.cfg["server"]["flag_return_seconds"] = 5
    flag = server.gs.flags[TEAM_NEUTRAL]
    server._drop_flag(TEAM_NEUTRAL, 1.0, 1.0, 6.5)
    assert flag.z == 4.0
    server._drop_flag(TEAM_NEUTRAL, 10.0, 1.0, 3.0)
    assert flag.z == 0.0


def test_flag_cannot_be_taken_from_the_floor_above(arena, run_ticks):
    server = arena()
    player = _put(server, server.add_player("A", team=TEAM_RED), 0.2, 0.2, 4)
    run_ticks(server, 0.5)
    assert player.z > 4.0 and player.carrying_flag is None
    _put(server, player.pid, 0.2, 0.2, 0)
    run_ticks(server, 0.5)
    assert player.carrying_flag == TEAM_NEUTRAL


def test_players_start_at_the_height_of_their_base(arena):
    blocks = [{"pos": [0, 0, -0.5], "size": [40, 20, 1]}, {"pos": [15, 0, 2.5], "size": [10, 20, 5]}]
    server = arena(blocks=blocks, blue_base=[15, 0, 5])
    red, blue = (server.gs.players[server.add_player("P", team=t)] for t in (TEAM_RED, TEAM_BLUE))
    assert red.z - STAND == pytest.approx(0.0, abs=0.2)
    assert blue.z - STAND == pytest.approx(5.0, abs=0.2)


def test_jumping_onto_a_block_counts_as_landed_at_once(arena, run_ticks):
    """Bullet alone takes about 27 ticks (#32)."""
    server = arena(blocks=[{"pos": [0, 0, -0.5], "size": [40, 20, 1]}, {"pos": [0, 6, 0.5], "size": [40, 6, 1]}])
    player = _put(server, server.add_player("A", team=TEAM_RED), -12.0, 1.0, 0)
    run_ticks(server, 0.3)
    server.inputs[player.pid] = {"yaw": 0, "mz": 1.0}
    waited, touched = 0, False

    def watch():
        nonlocal waited, touched
        server.inputs[player.pid]["jump"] = player.on_ground and 1.2 < player.y < 3.0
        touched = touched or (player.y > 3.4 and player.vz <= 0.0 and player.z - STAND < 1.05)
        waited += touched and not player.on_ground
        if touched:
            server.inputs[player.pid]["mz"] = 0.0

    run_ticks(server, 2.0, watch)
    assert touched and waited <= 3


@pytest.mark.parametrize(
    "goal, move",
    [((-8.0, 0.5, 1.0), "hop"), ((-1.5, 0.5, 1.0), "gap"), ((8.5, 0.5, 5.0), "pad"), ((14.5, 8.5, 0.0), "drop"), ((-14.5, -8.5, 0.0), "portal")],
)
def test_bots_can_make_every_kind_of_move(make_server, run_ticks, tmp_path, monkeypatch, goal, move):
    """From the start at the left: up a block, over a gap, off a pad to a deck, down, and back by portal."""
    from game.bot_ai import AStarBotBrain, BotDecision

    blocks = [
        {"pos": [-13, 0, -0.5], "size": [6, 20, 1]},
        {"pos": [-7.5, 0, 0], "size": [5, 20, 2]},
        {"pos": [0, 0, 0], "size": [4, 20, 2]},
        {"pos": [4, 0, -0.5], "size": [4, 20, 1]},
        {"pos": [9, 0, 2], "size": [6, 20, 6]},
        {"pos": [14, 0, -0.5], "size": [4, 20, 1]},
    ]
    path = tmp_path / "course.json"
    path.write_text(json.dumps({
        "bounds": [32, 20], "red_base": [-14, 0, 0], "blue_base": [14, 0, 0], "neutral_flag_stand": [0, 5, 1],
        "blocks": blocks, "pads": [{"pos": [3.5, 0.5, 0], "speed": 12}], "portals": [{"a": [14.5, 0.5, 0], "b": [-14.5, 5.5, 0]}],
    }))
    monkeypatch.setattr(AStarBotBrain, "_evaluate_behaviors", lambda self, ctx: BotDecision("go", 1.0, goal))
    server = make_server(map_file=str(path))
    bot = server.gs.players[server.add_player("Bot", is_bot=True, team=TEAM_RED)]
    start = {"portal": (14.5, 5.5, 0.0), "drop": (8.5, 5.5, 5.0)}.get(move, (-13.5, 0.5, 0.0))
    server.move_player(bot.pid, start[0], start[1], start[2] + STAND)
    assert move in [step.move for step in server.nav.route(start, goal)]
    nearest = [99.0]
    run_ticks(server, 12.0, lambda: nearest.append(math.dist((bot.x, bot.y, bot.z - STAND), goal)))
    assert min(nearest) < 0.6 and bot.alive


def test_bots_meeting_head_on_get_past_each_other(arena, run_ticks, monkeypatch):
    from game.bot_ai import AStarBotBrain, BotDecision

    goals = {TEAM_RED: (12.0, 8.0, 0.0), TEAM_BLUE: (-12.0, 8.0, 0.0)}
    monkeypatch.setattr(AStarBotBrain, "_evaluate_behaviors", lambda self, ctx: BotDecision("go", 1.0, goals[ctx.me.team]))
    monkeypatch.setattr(AStarBotBrain, "_update_visible_enemies", lambda self, *args: ())
    server = arena()
    bots = [server.gs.players[server.add_player("Bot", is_bot=True, team=t)] for t in (TEAM_RED, TEAM_BLUE)]
    _put(server, bots[0].pid, -12.0, 8.0, 0), _put(server, bots[1].pid, 12.0, 8.0, 0)
    run_ticks(server, 9.0)
    assert bots[0].x > 11.0 and bots[1].x < -11.0
