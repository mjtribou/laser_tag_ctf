import json
import math

import pytest


@pytest.fixture
def mover(make_server, place):
    server = make_server()
    pid = server.add_player("A")
    place(server, pid, -60.0, 0.0, settle=0.3)
    return server, pid, server.gs.players[pid]


@pytest.mark.parametrize(
    "keys, speed",
    [({}, 7.0), ({"walk": True}, 4.5), ({"crouch": True}, 2.5)],
)
def test_top_speeds(mover, run_ticks, keys, speed):
    server, pid, player = mover
    server.inputs[pid] = {"yaw": 0.0, "mx": 1.0, **keys}
    run_ticks(server, 0.5)
    assert math.hypot(player.vx, player.vy) == pytest.approx(speed, rel=0.03)


def test_diagonal_is_not_faster(mover, run_ticks):
    server, pid, player = mover
    server.inputs[pid] = {"yaw": 0.0, "mx": 1.0, "mz": 1.0}
    run_ticks(server, 0.5)
    assert math.hypot(player.vx, player.vy) == pytest.approx(7.0, rel=0.03)


@pytest.mark.parametrize("yaw, direction", [(0, (0, 1)), (90, (-1, 0)), (180, (0, -1)), (-90, (1, 0))])
def test_forward_follows_yaw(mover, run_ticks, yaw, direction):
    server, pid, player = mover
    x, y = player.x, player.y
    server.inputs[pid] = {"yaw": yaw, "mz": 1.0}
    run_ticks(server, 0.5)
    dx, dy = player.x - x, player.y - y
    dist = math.hypot(dx, dy)
    assert dist > 2.0
    assert (dx / dist, dy / dist) == pytest.approx(direction, abs=0.02)


def test_player_stops_after_releasing_keys(mover, run_ticks):
    server, pid, player = mover
    server.inputs[pid] = {"yaw": 0.0, "mx": 1.0}
    run_ticks(server, 0.5)
    server.inputs[pid] = {"yaw": 0.0}
    run_ticks(server, 0.4)
    assert math.hypot(player.vx, player.vy) < 0.05


def test_jump_height_and_landing(mover, run_ticks):
    server, pid, player = mover
    ground = player.z
    peak = [ground]
    server.inputs[pid] = {"yaw": 0.0, "jump": True}
    run_ticks(server, 0.05)
    server.inputs[pid] = {"yaw": 0.0}
    run_ticks(server, 1.5, lambda: peak.append(player.z))
    expected = 5.0 ** 2 / (2 * 9.81)
    assert max(peak) - ground == pytest.approx(expected, rel=0.15)
    assert player.z == pytest.approx(ground, abs=0.02) and player.on_ground


def test_walls_stop_players(mover, place, run_ticks):
    server, pid, player = mover
    place(server, pid, -30.0, 0.0)  # block face at x=-24
    server.inputs[pid] = {"yaw": -90.0, "mz": 1.0}
    run_ticks(server, 2.0)
    assert -24.6 < player.x < -24.3


def test_overlapping_players_are_pushed_apart(make_server, place, run_ticks):
    server = make_server()
    a, b = server.add_player("A"), server.add_player("B")
    place(server, a, -60.0, 0.0, settle=0.0)
    place(server, b, -59.8, 0.0, settle=0.0)
    run_ticks(server, 0.5)
    pa, pb = server.gs.players[a], server.gs.players[b]
    assert math.hypot(pa.x - pb.x, pa.y - pb.y) > 0.75


def test_players_on_different_floors_do_not_push_each_other(make_server, place, run_ticks, tmp_path):
    path = tmp_path / "floors.json"
    path.write_text(json.dumps({
        "bounds": [20, 20], "red_base": [-5, 0, 0], "blue_base": [5, 0, 0],
        "blocks": [{"pos": [0, 0, -0.5], "size": [20, 20, 1]}, {"pos": [0, 0, 2.5], "size": [6, 6, 1]}],
    }))
    server = make_server(map_file=str(path))
    a, b = server.add_player("A"), server.add_player("B")
    server.move_player(a, 0.0, 0.0, 0.9)
    server.move_player(b, 0.1, 0.0, 3.9)
    run_ticks(server, 0.5)
    pa, pb = server.gs.players[a], server.gs.players[b]
    assert (pa.x, pb.x) == pytest.approx((0.0, 0.1), abs=1e-6)


def test_being_pushed_does_not_put_a_player_in_a_wall(mover, place, run_ticks):
    server, pid, player = mover
    other = server.add_player("B")
    place(server, pid, -24.45, 0.0, settle=0.0)  # block face at x=-24
    place(server, other, -24.9, 0.0, settle=0.0)
    server.inputs[other] = {"yaw": -90.0, "mz": 1.0}  # B runs at A, who is against the wall
    run_ticks(server, 1.0)
    assert player.x <= -24.4 + 1e-6
