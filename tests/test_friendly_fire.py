import pytest


@pytest.mark.parametrize("enabled", [True, False])
def test_server_setting_controls_laser_friendly_fire(make_server, enabled):
    server = make_server(
        server={"friendly_fire": enabled},
        gameplay={"base_spread_deg": 0.0, "spread_move_factor": 0.0},
    )
    a = server.gs.players[server.add_player("A")]
    b = server.gs.players[server.add_player("B")]
    b.team = a.team
    a.x, a.y, a.z, a.yaw_rad, a.pitch_rad = 0.0, 0.0, 30.0, 0.0, 0.0
    b.x, b.y, b.z = 0.0, 5.0, 30.4

    server.inputs[a.pid] = {"fire": True}
    server._sync_inputs_to_ecs()
    server.combat_system.update(1 / 60)
    assert b.alive is (not enabled)
