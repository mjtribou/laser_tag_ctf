"""Smoke, sensors, choosing a gadget, and how many in a team may have the same blaster."""
import random

import pytest

from game.bot_ai import sightings
from game.bot_vision import eye_of
from game.constants import TEAM_BLUE, TEAM_RED
from game.ecs import Weapon
from game.gadgets import BLAST, SENSOR, SMOKE, Field, smoke_between

TOWN = "configs/maps/saltmarket.json"


def test_how_much_smoke_is_in_between():
    assert smoke_between((-10, 0, 0), (10, 0, 0), (0, 0, 0), 4.0) == pytest.approx(8.0)
    assert smoke_between((0, 0, 0), (10, 0, 0), (0, 0, 0), 4.0) == pytest.approx(4.0)  # from inside
    assert smoke_between((-1, 0, 0), (1, 0, 0), (0, 0, 0), 4.0) == pytest.approx(2.0)
    assert smoke_between((-10, 5, 0), (10, 5, 0), (0, 0, 0), 4.0) == 0.0
    assert smoke_between((5, 0, 0), (10, 0, 0), (0, 0, 0), 4.0) == 0.0  # it is behind


def test_a_cloud_comes_and_goes(clock):
    field = Field(clock)
    field.add_smoke(1, (0.0, 0.0, 1.0), {"smoke_radius": 4.0, "smoke_seconds": 8.0})
    a, b = (-10.0, 0.0, 1.0), (10.0, 0.0, 1.0)
    seen = []
    for _ in range(90):
        seen.append(not field.hides(a, b))
        field.update([], lambda *_: True, lambda *_: None)
        clock.t += 0.1
    first, last = seen.index(False), 89 - seen[::-1].index(False)
    assert 0 < first <= 5 and 70 <= last <= 80 and not any(seen[first:last]) and not field.clouds
    assert not field.hides(a, (-5.0, 0.0, 1.0))


def throw(server, run_ticks, pid, gadget, power=0.4, seconds=3.0):
    server.want_gadget(pid, gadget)
    server.ecs.get_component(server.pid_to_entity[pid], Weapon).gadget = gadget
    server.inputs[pid]["grenade"] = power
    run_ticks(server, seconds)


def test_smoke_hides_people_from_bots_and_the_other_way(make_server, run_ticks, place):
    server = make_server(gameplay={"hits_to_tag": 3})
    red, blue = server.add_player("Red", team=TEAM_RED), server.add_player("Blue", team=TEAM_BLUE)
    a, b = place(server, red, -60, 0, yaw=-90), place(server, blue, -36, 0, yaw=90)
    assert server._in_sight(eye_of(a), eye_of(b))
    run_ticks(server, 0.6)
    assert blue in sightings(TEAM_RED) and red in sightings(TEAM_BLUE)
    server.field.add_smoke(9, (-48.0, 0.0, 1.5), {})
    run_ticks(server, 1.0)
    when = clock_of(server)
    run_ticks(server, 2.0)
    assert sightings(TEAM_RED)[blue][1] <= when and sightings(TEAM_BLUE)[red][1] <= when
    run_ticks(server, 7.0)
    assert sightings(TEAM_RED)[blue][1] > when + 5.0  # it is gone


def clock_of(server):
    import time
    return time.time()


def test_smoke_does_not_hurt_or_stop_shots(make_server, run_ticks, place):
    server = make_server()
    red, blue = server.add_player("Red", team=TEAM_RED), server.add_player("Blue", team=TEAM_BLUE)
    place(server, red, -60, 0, yaw=-90)
    target = place(server, blue, -45, 0)
    throw(server, run_ticks, red, SMOKE)
    assert server.field.clouds and target.alive
    assert not server.explosions() and server.build_snapshot()["smoke"][0]["r"] == 4.5
    server.apply_client_input(red, {"yaw": -90.0, "pitch": 0.0, "fire": True})
    run_ticks(server, 0.2)
    assert not target.alive


def test_sensor_finds_enemies_and_can_be_shot(make_server, run_ticks, place):
    server = make_server()
    red, blue = server.add_player("Red", team=TEAM_RED), server.add_player("Blue", team=TEAM_BLUE)
    place(server, red, -60, 0, yaw=90)  # with their back to everything
    spy = place(server, blue, -38, 0, yaw=90)
    server.field.add_sensor(5, TEAM_RED, red, (-44.0, 0.0, 1.3), {"sensor_reach": 9.0})
    run_ticks(server, 0.5)
    assert blue in sightings(TEAM_RED) and server.build_snapshot()["sensors"][0]["sees"]
    server.field.shot(TEAM_RED, (-60.0, 0.0, 1.3), (-40.0, 0.0, 1.3))
    assert server.field.sensors  # one's own shots do nothing
    server.field.shot(TEAM_BLUE, (-38.0, 0.0, 1.8), (-50.0, 0.0, 0.8))
    assert not server.field.sensors
    assert spy.alive


def test_everyone_has_one_sensor_and_it_runs_out(clock):
    field = Field(clock)
    for sid in (1, 2):
        field.add_sensor(sid, TEAM_RED, 7, (0.0, 0.0, 0.0), {"sensor_seconds": 5.0})
    assert [s.sid for s in field.sensors] == [2]
    field.blast(TEAM_RED, (1.0, 0.0, 0.0), 5.0, lambda *_: True)
    assert field.sensors
    clock.t += 5.1
    field.update([], lambda *_: True, lambda *_: None)
    assert not field.sensors


def test_a_thrown_sensor_stands_on_the_floor(make_server, run_ticks, place):
    server = make_server()
    red = server.add_player("Red", team=TEAM_RED)
    place(server, red, -60, 0, yaw=-90)
    throw(server, run_ticks, red, SENSOR)
    sensor, = server.field.sensors
    floor = server.nav.floor_below(*sensor.at)
    assert sensor.at[2] - floor == pytest.approx(0.3) and sensor.at[0] > -59.0
    assert server.gs.players[red].grenades == 0


# ---------- Choosing ----------
def blasters(server, pids):
    return [server.gs.players[pid].blaster for pid in pids]


def test_a_gadget_is_chosen_before_the_round(make_server, run_ticks):
    server = make_server(map_file=TOWN)
    pid = server.add_player("Me", team=TEAM_RED)
    server.apply_client_input(pid, {"gadget": SMOKE})
    assert server.gs.players[pid].gadget == SMOKE
    server.apply_client_input(pid, {"gadget": "bazooka"})
    server.apply_client_input(pid, {"gadget": ["smoke"]})
    assert server.gs.players[pid].gadget == SMOKE
    server.add_player("You", team=TEAM_BLUE)
    run_ticks(server, server.game_mode.ready_seconds + 0.5)
    assert server.game_mode.phase == "live"
    server.apply_client_input(pid, {"gadget": SENSOR})
    assert server.gs.players[pid].gadget == SMOKE  # not in the middle of a round
    server.game_mode._get_ready()
    assert server.gs.players[pid].gadget == SENSOR


def test_only_two_have_the_same_blaster(make_server):
    server = make_server(map_file=TOWN)
    pids = [server.add_player(f"P{i}", team=TEAM_RED) for i in range(5)]
    for i, pid in enumerate(pids):
        server.want_blaster(pid, "longshot")
    have = blasters(server, pids)
    assert have[:2] == ["longshot"] * 2 and max(have.count(b) for b in set(have)) <= 2
    server.want_blaster(pids[0], "scatter")  # makes room for the next one who asked
    assert blasters(server, pids)[1:3] == ["longshot"] * 2


def test_people_come_before_bots(make_server):
    server = make_server(map_file=TOWN)
    bots = [server.add_player(f"B{i}", is_bot=True, team=TEAM_RED) for i in range(4)]
    for pid in bots:
        server.want_blaster(pid, "longshot")
    assert blasters(server, bots).count("longshot") == 2
    me = server.add_player("Me", team=TEAM_RED)
    server.want_blaster(me, "longshot")
    assert blasters(server, [me]) == ["longshot"] and blasters(server, [*bots, me]).count("longshot") == 2


def test_nobody_loses_a_blaster_in_a_round(make_server, run_ticks):
    server = make_server(map_file=TOWN)
    first = [server.add_player(f"P{i}", team=TEAM_RED) for i in range(3)]
    server.add_player("Foe", team=TEAM_BLUE)
    for pid in first[1:]:
        server.want_blaster(pid, "longshot")
    run_ticks(server, server.game_mode.ready_seconds + 0.5)
    before = blasters(server, first)
    server.want_blaster(first[0], "longshot")
    assert blasters(server, first) == before


def test_big_teams_have_enough_for_everyone(make_server):
    server = make_server(map_file=TOWN)
    pids = [server.add_player(f"P{i}", team=TEAM_RED) for i in range(8)]
    for pid in pids:
        server.want_blaster(pid, "pulse")
    assert blasters(server, pids).count("pulse") == 3


def test_without_the_limit_all_can_have_the_same(make_server):
    server = make_server(map_file=TOWN, gameplay={"same_blaster_limit": 0})
    pids = [server.add_player(f"P{i}", team=TEAM_RED) for i in range(5)]
    for pid in pids:
        server.want_blaster(pid, "longshot")
    assert set(blasters(server, pids)) == {"longshot"}


# ---------- Robots ----------
def test_robots_use_all_gadgets(make_server, run_ticks):
    random.seed(4)
    server = make_server(map_file=TOWN, bots=5, gameplay={"hits_to_tag": 3}, server={"bot": {
        "fill": True, "per_team_target": 5, "commanders": {"red": "Convoy", "blue": "Warden"}, "skill": {}, "fov_deg": [90, 60]}})
    thrown, clouds, sensors, limits = set(), set(), set(), []

    def look():
        thrown.update((gid, g["gadget"]) for gid, g in server._grenades.items())
        clouds.update(c.cid for c in server.field.clouds)
        sensors.update(s.sid for s in server.field.sensors)
        for team in (TEAM_RED, TEAM_BLUE):
            have = [p.blaster for p in server.gs.players.values() if p.team == team]
            limits.append(max((have.count(b) for b in set(have)), default=0))

    run_ticks(server, 150.0, look)
    kinds = [k for _, k in thrown]
    print({k: kinds.count(k) for k in set(kinds)}, len(clouds), len(sensors))
    assert clouds and sensors and BLAST in kinds and max(limits) <= 2


def test_a_cloud_looks_as_big_as_it_is():
    """People and robots should agree on where nobody sees through."""
    from render.gadgets import OUTER, cloud_size, rim, spill, wisp

    assert cloud_size(0.0, 8.0) == 0.0 and cloud_size(4.0, 8.0) == 1.0 and cloud_size(8.0, 8.0) == 0.0
    assert rim(1.0) == 1.0 and rim(0.9) == rim(OUTER) == wisp(0.99, 0.0) == spill(OUTER) == 0.0
    edge = 0.99 * 4.5  # as far out as this, robots still see nothing
    assert smoke_between((-10, edge, 0), (10, edge, 0), (0, 0, 0), 4.5) > 1.0


# ---------- Commanders ----------
@pytest.mark.parametrize("names", [("Raider", "Spider"), ("Convoy", "Warden")])
def test_commanders_choose_from_what_is_left(names):
    from collections import Counter

    from game.gadgets import GADGETS
    from training.match import Match, Setup

    match, chosen = Match(Setup("saltmarket", *names, seed=3, seconds=60.0, to_win=9, pauses=False)), []

    def note(situation, commander, orders):
        if situation.arming:
            assert situation.blasters_left == (2, 2, 2)
            chosen.append((dict(commander.arms), dict(getattr(commander, "gadgets", {}))))

    match.server.commander_desk.watchers.append(note)
    match.run()
    assert len(chosen) >= 2
    for arms, gadgets in chosen:
        assert len(arms) == 5 and max(Counter(arms.values()).values()) <= 2
        assert set(gadgets.values()) <= set(GADGETS) and len(gadgets) in ((5,) if names[0] == "Raider" else (0,))


def test_people_leave_less_for_robots(make_server):
    server = make_server(map_file=TOWN)
    me = server.add_player("Me", team=TEAM_RED)
    server.add_player("B", is_bot=True, team=TEAM_RED)
    server.want_blaster(me, "longshot")
    assert server.game_mode.blasters_left(TEAM_RED) == (2, 2, 1) and server.game_mode.blasters_left(TEAM_BLUE) == (2, 2, 2)


def test_commanders_know_where_sensors_and_smoke_are(make_server):
    server = make_server(map_file=TOWN, bots=2)
    server._ensure_bot_fill()
    a, b = server.mapdata.capture_points
    server.field.add_sensor(1, TEAM_BLUE, 9, (a[0], a[1], a[2] + 0.3), {})
    server.field.add_sensor(2, TEAM_RED, 8, (b[0], b[1], b[2] + 0.3), {})
    server.field.add_smoke(3, (b[0], b[1], b[2] + 1.3), {})
    from game.commander.plans import lying_about

    s = server.commander_desk.situation(TEAM_BLUE, 0.0)
    end = int(s.ground.nearest_end(*s.sensors[0][:2]))
    assert len(s.sensors) == 1 and len(s.smoke) == 1
    seen = lying_about(s, False)
    assert seen[end] == 0.5 and seen[2 + (1 - end)] == 0.5 and seen.sum() == 1.0
    assert list(lying_about(s, True)) == [seen[1], seen[0], seen[3], seen[2]]
