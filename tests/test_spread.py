from game.ecs import Weapon


def test_spread_grows_while_firing_and_recovers(make_server, run_ticks):
    server = make_server(gameplay={"recoil_per_shot_deg": -0.2, "base_spread_deg": 0.15})
    pid = server.add_player("A")
    weapon = server.ecs.get_component(server.pid_to_entity[pid], Weapon)

    server.inputs[pid] = {"fire": True}
    run_ticks(server, 1.0)
    assert weapon.spread_deg > 0.15

    server.inputs[pid] = {"fire": False}
    run_ticks(server, 2.0)
    assert abs(weapon.spread_deg - 0.15) < 1e-3
