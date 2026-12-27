import pytest

from game.ecs import Weapon

ACCURATE = {"base_spread_deg": 0.0, "spread_move_factor": 0.0, "recoil_per_shot_deg": 0.0}


@pytest.fixture
def duel(make_server, place):
    def _duel(shooter=(-60.0, 0.0), target=(-50.0, 0.0), **gameplay):
        server = make_server(server={"respawn_seconds": 1}, gameplay={**ACCURATE, **gameplay})
        a, b = server.add_player("A"), server.add_player("B")
        place(server, a, *shooter, yaw=-90.0, settle=0.0)
        place(server, b, *target, settle=0.2)
        return server, a, b

    return _duel


def _shoot(server, pid, run_ticks, yaw=-90.0):
    server.apply_client_input(pid, {"yaw": yaw, "pitch": 0.0, "fire": True})
    run_ticks(server, 0.05)


def test_hit_updates_stats_killfeed_and_respawns(duel, run_ticks):
    server, a, b = duel()
    _shoot(server, a, run_ticks)
    victim = server.gs.players[b]
    assert not victim.alive and victim.outs == 1
    assert server.gs.players[a].tags == 1
    assert server.build_snapshot()["killfeed"][-1]["victim_name"] == "B"
    run_ticks(server, 1.2)
    assert victim.alive
    base = server.mapdata.blue_base
    assert abs(victim.x - base[0]) < 9 and abs(victim.y - base[1]) < 9


def test_miss_leaves_target_alive(duel, run_ticks):
    server, a, b = duel()
    _shoot(server, a, run_ticks, yaw=-80.0)
    assert server.gs.players[b].alive


def test_walls_block_shots_and_stop_the_beam(duel, run_ticks):
    # ai_test has a block spanning x=-24..-16, y=-6..6.
    server, a, b = duel(shooter=(-30.0, 0.0), target=(-12.0, 0.0))
    _shoot(server, a, run_ticks)
    assert server.gs.players[b].alive
    assert server.recent_beams[-1]["ex"] == pytest.approx(-24.0, abs=0.05)


def test_magazine_empties_then_reloads(duel, run_ticks):
    server, a, _ = duel(shots_per_mag=3, reload_seconds=1.0, rapid_fire_rate_hz=10.0)
    weapon = server.ecs.get_component(server.pid_to_entity[a], Weapon)
    server.inputs[a] = {"yaw": 90.0, "fire": True}
    run_ticks(server, 0.35)
    assert weapon.shots_remaining == 0
    me = next(p for p in server.build_snapshot()["players"] if p["pid"] == a)
    assert me["shots"] == 0 and 0.0 < me["reload"] <= 1.0

    run_ticks(server, 0.5)
    assert weapon.shots_remaining == 0
    server.inputs[a] = {"yaw": 90.0}
    run_ticks(server, 0.6)
    assert weapon.shots_remaining == 3
