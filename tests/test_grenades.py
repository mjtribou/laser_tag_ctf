import math

import pytest


@pytest.fixture
def setup(make_server, place):
    def _setup(friendly_fire=False, **gameplay):
        cfg = {"grenade_fuse": 1.0, "grenade_radius": 5.0, "grenade_knockback": 1.0, **gameplay}
        server = make_server(server={"friendly_fire": friendly_fire, "respawn_seconds": 30}, gameplay=cfg)
        # Join order alternates teams: thrower and mate are red, enemies blue.
        pids = {name: server.add_player(name) for name in ("thrower", "enemy", "mate", "far")}
        for name, x in (("thrower", -60.0), ("enemy", -50.0), ("mate", -48.0), ("far", -40.0)):
            place(server, pids[name], x, 0.0, settle=0.0)
        return server, pids

    return _setup


def _explode_at(server, pids, run_ticks, x):
    server._spawn_grenade(server.gs.players[pids["thrower"]], 0.0)
    grenade = next(iter(server._grenades.values()))
    grenade["ball"].at = (x, 0.0, 1.3)
    grenade["ball"].gravity, grenade["ball"].speed = 0.0, (0.0, 0.0, 0.0)  # hold it in place
    run_ticks(server, 0.9)
    assert all(p.alive for p in server.gs.players.values())
    run_ticks(server, 0.2)
    assert not server._grenades
    return {name: server.gs.players[pid].alive for name, pid in pids.items()}


def test_explodes_after_fuse_within_radius_sparing_teammates(setup, run_ticks):
    server, pids = setup()
    alive = _explode_at(server, pids, run_ticks, -49.0)
    assert alive == {"thrower": True, "enemy": False, "mate": True, "far": True}
    assert server.gs.players[pids["thrower"]].tags == 1
    assert server.killfeed[-1]["cause"] == "grenade"
    assert len(server.build_snapshot()["explosions"]) == 1
    assert server.build_snapshot()["explosions"][0]["id"] == server.build_snapshot()["explosions"][0]["id"]  # for clients that miss one
    run_ticks(server, 0.6)
    assert server.build_snapshot()["explosions"] == []


def test_friendly_fire_includes_teammates(setup, run_ticks):
    server, pids = setup(friendly_fire=True)
    alive = _explode_at(server, pids, run_ticks, -49.0)
    assert alive == {"thrower": True, "enemy": False, "mate": False, "far": True}


def test_client_throw_spawns_exactly_one_grenade_that_travels(setup, run_ticks):
    server, pids = setup(grenade_fuse=5.0)
    thrower = pids["thrower"]
    server.apply_client_input(thrower, {"yaw": -90.0, "pitch": 0.0, "grenade": 1.5})
    run_ticks(server, 0.1)
    assert len(server._grenades) == 1
    start = server.build_snapshot()["grenades"][0]["x"]
    run_ticks(server, 0.4)
    assert len(server._grenades) == 1
    assert server.build_snapshot()["grenades"][0]["x"] > start + 5.0


# ai_test has a 5 m high block spanning x=-24..-16, y=-6..6.
@pytest.mark.parametrize(
    "victim_y, z, survives",
    [
        (0.0, 1.3, True),  # block fully between them
        (7.5, 1.3, False),  # same distance away, but past the corner
        (0.0, 7.5, True),  # above the roof, victim tucked against the wall
    ],
)
def test_walls_block_the_blast(setup, place, run_ticks, victim_y, z, survives):
    server, pids = setup(grenade_radius=14.0)
    enemy = place(server, pids["enemy"], -15.5, victim_y, settle=0.0)
    server._spawn_grenade(server.gs.players[pids["thrower"]], 0.0)
    grenade = next(iter(server._grenades.values()))
    grenade["ball"].gravity, grenade["ball"].speed = 0.0, (0.0, 0.0, 0.0)
    grenade["ball"].at = (-25.0, victim_y, z)
    run_ticks(server, 1.1)
    assert not server._grenades
    assert enemy.alive is survives


def test_low_cover_does_not_protect_an_exposed_head(setup):
    server, pids = setup()
    enemy = server.gs.players[pids["enemy"]]

    class LowWall:
        @staticmethod
        def ray_hits_solid(start, end, **_):
            return end[2] < enemy.z + 0.4

    server._voxel_query = LowWall()
    assert server._blast_reaches((enemy.x - 2.0, enemy.y, enemy.z), enemy)


# ---------- On its way ----------
def test_it_goes_where_it_was_worked_out_to_go_however_long_a_tick_is(make_server, place, run_ticks):
    from game.throwing import flight

    ends = []
    for hz in (60, 30, 20):
        server = make_server()
        a = server.add_player("A")
        place(server, a, -60.0, 0.0, yaw=-60.0, settle=0.3)
        me = server.gs.players[a]
        me.pitch_rad = 0.4
        server._spawn_grenade(me, 0.9)
        ball, query = next(iter(server._grenades.values()))["ball"], server._voxel_query
        told = flight(query.solid, query.cube, ball.at, ball.speed, 3.0)[-1]
        while server._grenades:
            server._update_grenades(1.0 / hz)
        assert ball.at == told
        ends.append(ball.at)
    assert ends[0] == ends[1] == ends[2]


def test_it_goes_through_players_but_not_through_walls(make_server, place):
    server = make_server()
    a, b = server.add_player("A"), server.add_player("B")
    ends = []
    for away in (2.0, 50.0):
        place(server, a, -60.0, 0.0, yaw=-90.0, settle=0.0)
        place(server, b, -60.0 + away, 0.0, settle=0.0)
        me = server.gs.players[a]
        me.yaw_rad, me.pitch_rad = -math.pi / 2, 0.0
        server._spawn_grenade(me, 0.6)
        ball = next(iter(server._grenades.values()))["ball"]
        for _ in range(60):
            server._update_grenades(1.0 / 60.0)
        ends.append(ball.at)
        server.clear_grenades()
    assert ends[0] == ends[1] and ends[0][0] > -55.0


def test_it_does_not_start_in_a_wall():
    from game.throwing import has_room, out_of_hand

    wall = {(1, y, z) for y in range(-3, 3) for z in range(4)}
    eye, hand = (0.6, 0.5, 1.5), (1.25, 0.5, 1.5)
    at = out_of_hand(wall, 1.0, eye, hand)
    assert not has_room(wall, 1.0, hand) and has_room(wall, 1.0, at) and eye[0] < at[0] < 0.81
    assert out_of_hand(set(), 1.0, eye, hand) == hand
