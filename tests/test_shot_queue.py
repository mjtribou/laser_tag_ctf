"""Every shot a client sends must be fired, whatever the frame/tick timing."""
from game.ecs import Weapon

from conftest import TICK_DT


def _weapon(server, pid):
    return server.ecs.get_component(server.pid_to_entity[pid], Weapon)


def test_shot_overwritten_before_tick_is_still_fired(make_server, run_ticks):
    server = make_server()
    pid = server.add_player("A")
    before = _weapon(server, pid).shots_remaining

    server.apply_client_input(pid, {"fire": True, "yaw": 10.0, "pitch": 1.0})
    server.apply_client_input(pid, {"fire": False, "yaw": 90.0, "pitch": 0.0})
    run_ticks(server, 2 * TICK_DT)

    assert _weapon(server, pid).shots_remaining == before - 1


def test_shot_uses_the_aim_it_was_sent_with(make_server, run_ticks):
    server = make_server(gameplay={"base_spread_deg": 0.0})
    pid = server.add_player("A")
    server.apply_client_input(pid, {"fire": True, "yaw": 0.0, "pitch": 80.0})
    server.apply_client_input(pid, {"fire": False, "yaw": 180.0, "pitch": 0.0})
    run_ticks(server, TICK_DT)

    beam = server.recent_beams[-1]
    assert beam["ez"] - beam["sz"] > 0.9 * beam["len"]


def test_sustained_fire_from_fast_client_loses_no_shots(make_server, run_ticks, clock):
    server = make_server(gameplay={"shots_per_mag": 1000})
    pid = server.add_player("A")
    sent = 0
    last = 0.0

    def two_frames():
        nonlocal sent, last
        fire = clock.t - last >= 0.1
        if fire:
            last = clock.t
            sent += 1
        server.apply_client_input(pid, {"fire": fire})
        server.apply_client_input(pid, {"fire": False})

    run_ticks(server, 5.0, two_frames)
    run_ticks(server, 0.2)
    assert sent > 40
    assert 1000 - _weapon(server, pid).shots_remaining == sent


def test_client_cannot_exceed_fire_rate(make_server, run_ticks):
    server = make_server(gameplay={"shots_per_mag": 1000, "rapid_fire_rate_hz": 10.0})
    pid = server.add_player("A")
    run_ticks(server, 5.0, lambda: server.apply_client_input(pid, {"fire": True}))
    assert 1000 - _weapon(server, pid).shots_remaining <= 52


def test_shots_sent_while_dead_are_discarded(make_server, run_ticks):
    server = make_server(server={"respawn_seconds": 0.1})
    pid = server.add_player("A")
    run_ticks(server, 0.1)
    server._handle_player_death(pid)
    server.apply_client_input(pid, {"fire": True})
    run_ticks(server, 0.5)
    assert server.gs.players[pid].alive
    assert _weapon(server, pid).shots_remaining == _weapon(server, pid).shots_per_mag
