import math


def test_snapshot_follows_the_corpse(make_server, run_ticks):
    server = make_server(server={"respawn_seconds": 30})
    pid = server.add_player("A")
    run_ticks(server, 0.5)
    p = server.gs.players[pid]
    start = (p.x, p.y, p.z)
    server._handle_player_death(pid, hit_point=start, shot_dir=(-1.0, 0.0, 0.2))
    run_ticks(server, 0.5)

    body = server._corpse_np[pid].getPos()
    snap = next(q for q in server.build_snapshot()["players"] if q["pid"] == pid)
    assert math.dist((snap["x"], snap["y"], snap["z"]), tuple(body)) < 1e-3
    assert math.dist(start, tuple(body)) > 0.5
