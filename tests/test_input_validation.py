import math

import pytest


@pytest.mark.parametrize("bad", ["abc", None, [], {}, float("nan"), float("inf"), pytest.param(10 ** 400, id="huge")])
@pytest.mark.parametrize("key", ["mx", "mz", "yaw", "pitch", "grenade", "fire_t"])
def test_bad_values_do_not_stop_the_game(make_server, run_ticks, key, bad):
    server = make_server()
    pid = server.add_player("A")
    server.apply_client_input(pid, {key: bad, "fire": True})
    run_ticks(server, 0.1)
    player = server.gs.players[pid]
    assert all(math.isfinite(v) for v in (player.x, player.y, player.z, player.yaw_rad))


@pytest.mark.parametrize("payload", ["text", 5, None, ["mx", 1]])
def test_non_object_payload_is_ignored(make_server, run_ticks, payload):
    server = make_server()
    pid = server.add_player("A")
    server.apply_client_input(pid, payload)
    run_ticks(server, 0.1)


def test_bad_value_keeps_previous_good_value(make_server):
    server = make_server()
    pid = server.add_player("A")
    server.apply_client_input(pid, {"yaw": 45.0, "mx": 1.0})
    server.apply_client_input(pid, {"yaw": "abc", "mx": 99.0})
    assert server.inputs[pid]["yaw"] == 45.0
    assert server.inputs[pid]["mx"] == 1.0
