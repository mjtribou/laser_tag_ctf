from game.constants import TEAM_NEUTRAL


def _give_flag(server, pid):
    flag = server.gs.flags[TEAM_NEUTRAL]
    flag.carried_by = pid
    flag.at_base = False
    server.gs.players[pid].carrying_flag = TEAM_NEUTRAL
    return flag


def test_flag_drops_and_returns_when_carrier_leaves(make_server, run_ticks):
    server = make_server(server={"flag_return_seconds": 1})
    pid = server.add_player("A")
    run_ticks(server, 0.1)
    flag = _give_flag(server, pid)
    player = server.gs.players[pid]
    where = (player.x, player.y)

    server.remove_player(pid)
    assert flag.carried_by is None
    assert (flag.x, flag.y) == where

    run_ticks(server, 1.5)
    assert flag.at_base


def test_corpse_is_removed_when_player_leaves(make_server, run_ticks):
    server = make_server()
    pid = server.add_player("A")
    run_ticks(server, 0.1)
    server._handle_player_death(pid)
    assert pid in server._corpse_np
    server.remove_player(pid)
    assert pid not in server._corpse_np
    assert pid not in server._corpse_node
