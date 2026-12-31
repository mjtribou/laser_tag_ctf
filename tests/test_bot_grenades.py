"""Grenades are limited, and bots throw them where they want them, get away from them, and wait for each other."""
import math
import random
from dataclasses import replace

import pytest

from game.bot_grenades import blast_reaches, shelter
from game.bot_skill import PERFECT
from game.bot_vision import open_between
from game.commander.orders import Job, Order, Stance
from game.commander.point_ground import End, at, flag_job, go
from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED
from game.throwing import Arm, Throw, aim, flight

ARENA = "configs/maps/carousel.json"
ROUNDS = {"to_win": 9, "hold_seconds": 5.0, "round_seconds": 600.0, "ready_seconds": 0.5, "after_seconds": 0.5}


def _start(make_server, run_ticks, names):
    server = make_server(server={"rounds": ROUNDS}, map_file=ARENA)
    pids = [server.add_player(name, is_bot=name != "Blue", team=TEAM_BLUE if name == "Blue" else TEAM_RED) for name in names]
    server.commander_desk.commanders.update({TEAM_RED: None, TEAM_BLUE: None})
    run_ticks(server, 0.7)
    assert server.game_mode.phase == "live"
    return server, *pids


@pytest.fixture
def arena(make_server, run_ticks):
    """A live round with a red bot, and a blue player who does nothing."""
    return _start(make_server, run_ticks, ["Red", "Blue"])


@pytest.fixture
def pair(make_server, run_ticks):
    """The same with two red bots."""
    return _start(make_server, run_ticks, ["Red", "Late", "Blue"])


def _put(server, pid, spot):
    server.move_player(pid, spot[0], spot[1], spot[2] + 0.95)


def _told(server, pid, order):
    server.bot_brains[pid].follow(order, 0, server.commander_desk.ground)


# ---------- How many ----------
def test_one_grenade_and_then_a_wait(make_server, run_ticks):
    server = make_server(gameplay={"grenade_wait_seconds": 2.0, "grenade_fuse": 9.0})
    pid = server.add_player("Red")

    def throw():
        server.apply_client_input(pid, {"yaw": -90.0, "pitch": 0.0, "grenade": 0.5})
        run_ticks(server, 0.1)
        return len(server._grenades)

    def shown():
        return next((p["grenades"], p["grenade_in"]) for p in server.build_snapshot()["players"] if p["pid"] == pid)

    assert shown() == (1, 0.0) and throw() == 1
    assert shown()[0] == 0 and 1.8 < shown()[1] < 2.0
    assert throw() == 1  # nothing to throw
    run_ticks(server, 2.0)
    assert shown() == (1, 0.0) and throw() == 2


def test_a_supply_fills_up_one_by_one(make_server, run_ticks):
    server = make_server(gameplay={"grenade_wait_seconds": 1.0, "grenade_supply": 3, "grenade_fuse": 9.0})
    me = server.gs.players[server.add_player("Red")]
    for _ in range(3):
        server.apply_client_input(me.pid, {"yaw": -90.0, "pitch": 0.0, "grenade": 0.5})
        run_ticks(server, 0.05)
    assert me.grenades == 0 and len(server._grenades) == 3
    run_ticks(server, 1.1)
    assert me.grenades == 1
    run_ticks(server, 5.0)
    assert me.grenades == 3


def test_a_new_round_brings_a_new_grenade_and_takes_away_old_ones(arena, run_ticks):
    server, red, blue = arena
    server._spawn_grenade(server.gs.players[red], 0.3)
    server.gs.players[red].grenades = 0
    server._handle_player_death(blue, attacker=red)
    run_ticks(server, 0.7)
    assert server.game_mode.round == 2 and not server._grenades and server.gs.players[red].grenades == 1


# ---------- Throwing ----------
def test_throws_go_where_they_are_meant_to(arena, run_ticks):
    """Worked out with the simple flight, and thrown with the real physics."""
    server, red, _ = arena
    server.bot_brains.clear()
    server.inputs[red] = {}
    server.cfg["gameplay"]["grenade_radius"] = 0.0  # it is about where they go
    nav, arm, dice, me = server.nav, Arm(server.cfg["gameplay"]), random.Random(3), server.gs.players[red]
    cells, misses, hidden = sorted(nav.reachable), [], 0
    while len(misses) < 24:
        here, there = (nav.point(dice.choice(cells)) for _ in range(2))
        if not 9.0 < math.dist(here[:2], there[:2]) < 24.0 or abs(here[2] - there[2]) > 4.0:
            continue
        _put(server, red, here)
        run_ticks(server, 0.1)
        eye = (me.x, me.y, me.z + 0.5)
        throw = aim(arm, nav.solid, nav.cube, (me.x, me.y, me.z), there, 4.0, lambda end: blast_reaches(nav, end, there, 10.0))
        if throw is None:
            continue
        me.yaw_rad, me.pitch_rad = throw.yaw, throw.pitch
        server._spawn_grenade(me, throw.power)
        grenade = next(iter(server._grenades.values()))
        while server._grenades:
            end = tuple(grenade["np"].getPos())
            run_ticks(server, 1 / 60)
        misses.append(math.dist(end, there))
        hidden += not open_between(nav.solid, nav.cube, eye, (*there[:2], there[2] + 0.9))
    assert sorted(misses)[15] < 5.0 and hidden >= 8  # over cover and round corners, too; one in six hits something on the way


def test_a_flight_stops_at_walls_and_floors():
    solid = {(5, 0, z) for z in range(4)}
    path = flight(solid, 1.0, (0.5, 0.5, 1.5), (12.0, 0.0, 3.0), 3.0)
    assert max(p[0] for p in path) <= 4.81 and path[-1][2] == pytest.approx(0.2, abs=0.01)


def test_a_bot_throws_as_ordered_and_only_once(arena, run_ticks):
    server, red, _ = arena
    x, y, z = server.mapdata.capture_points[0]
    nav = server.nav
    start = min((nav.point(c) for c in nav.reachable if math.dist(nav.point(c)[:2], (x, y)) > 18.0), key=lambda p: math.dist(p, (x, y, z)))
    _put(server, red, start)
    server.bot_brains[red].hands.skill = PERFECT
    _told(server, red, replace(go(at(End.A, "POINT_FRONT"), Stance.RUSH), grenade=True))
    thrown = []
    server_spawn = server._spawn_grenade
    server._spawn_grenade = lambda owner, power, *kind: (thrown.append(owner.pid), server_spawn(owner, power, *kind))
    ends = None
    for _ in range(int(6.0 * 60)):
        run_ticks(server, 1 / 60)
        ends = next((tuple(g["np"].getPos()) for g in server._grenades.values()), ends)
    assert thrown == [red] and math.dist(ends, (x, y, z)) < 4.0


def test_a_bot_that_sees_somebody_shoots_instead(arena, run_ticks):
    server, red, blue = arena
    base = server.mapdata.red_base
    _put(server, blue, (base[0] + 9.0, base[1], base[2]))
    brain = server.bot_brains[red]
    server.gs.players[red].yaw_rad = -math.pi / 2
    brain.hands.throw = Throw(0.0, 0.0, 1.0, base)
    brain.decide(server.gs.players[red], server.gs, server.mapdata)
    if brain.last_visible:
        assert brain.hands.throw is None


# ---------- Getting away ----------
def test_shelter_is_out_of_reach_of_the_blast(arena):
    nav = arena[0].nav
    dice, found = random.Random(2), 0
    for cell in dice.sample(sorted(nav.reachable), 25):
        feet = nav.point(cell)
        blast = (feet[0] + 1.0, feet[1], feet[2] + 0.2)
        place = shelter(nav, feet, blast, 10.0, 2.3)
        found += place is not None and not blast_reaches(nav, blast, place, 10.0)
    assert found >= 18  # there is not always time


@pytest.mark.parametrize("friendly", [False, True])
def test_bots_run_from_grenades_of_the_other_team(arena, run_ticks, friendly):
    server, red, blue = arena
    spot = server.commander_desk.ground.spot(TEAM_RED, at(End.A, "FLAG_OURS"), 0)
    _put(server, red, spot)
    _told(server, red, go(at(End.A, "FLAG_OURS"), Stance.AMBUSH))
    run_ticks(server, 0.3)
    server._spawn_grenade(server.gs.players[red if friendly else blue], 0.0)
    grenade = next(iter(server._grenades.values()))
    grenade["np"].setPos(spot[0] + 2.0, spot[1], spot[2] + 0.4)
    dodged = False
    while server._grenades:
        run_ticks(server, 1 / 60)
        dodged |= server.bot_brains[red].last_decision.name == "dodge"
    assert dodged is not friendly and server.gs.players[red].alive


def test_nobody_leaves_a_capture_that_is_won_first(arena, run_ticks):
    server, red, blue = arena
    server.gs.flags[TEAM_NEUTRAL].carried_by, server.gs.players[red].carrying_flag = red, TEAM_NEUTRAL
    _told(server, red, flag_job(Job.TAKE, End.A))
    _put(server, red, server.commander_desk.ground.holding(TEAM_RED, 0))
    run_ticks(server, 3.0)
    x, y, z = server.mapdata.capture_points[0]
    server._spawn_grenade(server.gs.players[blue], 0.0)
    next(iter(server._grenades.values()))["np"].setPos(x + 2.0, y, z + 0.5)
    run_ticks(server, 2.3)
    assert server.game_mode.result == {"team": TEAM_RED, "why": "capture"}


# ---------- Going together ----------
@pytest.mark.parametrize("together", [False, True])
def test_those_who_go_together_arrive_together(pair, run_ticks, together):
    server, red, late, blue = pair
    base = server.mapdata.red_base
    _put(server, blue, server.mapdata.blue_base)
    _put(server, late, base)
    ahead = min((server.nav.point(c) for c in server.nav.reachable if server.nav.point(c)[0] > base[0] + 11.0), key=lambda p: math.dist(p[:2], (base[0] + 11.5, base[1])))
    _put(server, red, ahead)
    order = replace(go(at(End.A, "FLAG_OURS"), Stance.RUSH), together=together)
    for pid in (red, late):
        _told(server, pid, order)
    gap = []
    for _ in range(30):
        run_ticks(server, 0.1)
        gap.append(server.gs.way_left(late) - server.gs.way_left(red))
    assert (min(gap[-8:]) < 7.0) is together


def test_waiting_has_an_end(pair, run_ticks):
    """If the other one is stuck, someone has to go on alone."""
    server, red, late, _ = pair
    order = replace(go(at(End.B, "FLAG_OURS"), Stance.RUSH), together=True)
    for pid in (red, late):
        _told(server, pid, order)
    ahead = server.nav.point(server.nav.nearest((server.mapdata.red_base[0] + 11.5, 0.0, 0.0)))
    _put(server, red, ahead)
    for _ in range(95):
        _put(server, late, server.mapdata.red_base)
        run_ticks(server, 0.1)
    assert math.dist((server.gs.players[red].x, server.gs.players[red].y), ahead[:2]) > 5.0


def test_grenades_are_in_replays():
    from tools import bot_replay

    replay = bot_replay.record("stockyard", red="Jester", blue="Convoy", seconds=40, seed=4)
    assert replay["grenades"] and replay["blast"] > 0 and not replay["errors"]
    for thrower, team, first, path, off, end in replay["grenades"]:
        assert replay["players"][thrower]["team"] == team and len(path) <= 46
        if off is not None:
            assert math.dist(path[-1], end) < 3.0 and off == pytest.approx((first + len(path)) / replay["fps"], abs=0.2)
