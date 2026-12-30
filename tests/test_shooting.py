"""The rules for what a shot hits, shared by the server and the clients that draw their own shots."""
import math
import random

import pytest

from conftest import ROOT
from game import shooting

ARENAS = sorted(p.stem for p in (ROOT / "configs" / "maps").glob("*.json"))


def _random_shots(server, seed, count):
    dice, size = random.Random(seed), server.mapdata.bounds
    while count:
        start = (dice.uniform(-0.5, 0.5) * size[0], dice.uniform(-0.5, 0.5) * size[1], dice.uniform(0.0, 9.0))
        if tuple(math.floor(v) for v in start) not in server.nav.solid:
            count -= 1
            yield start, shooting.shot_direction(dice.uniform(-3.1, 3.1), dice.uniform(-1.2, 1.2), 0.0, (0.0, 0.0))


@pytest.mark.parametrize("arena", ARENAS)
def test_shots_stop_at_the_first_block(make_server, arena):
    server = make_server(map_file=f"configs/maps/{arena}.json")
    solid = server.nav.solid
    assert server.nav.cube == 1.0

    def inside(start, direction, gone):
        return tuple(math.floor(s + d * gone) for s, d in zip(start, direction)) in solid

    walls = 0
    for start, direction in _random_shots(server, arena, 400):
        gone = shooting.distance_to_wall(solid, 1.0, start, direction, 60.0)
        clear = 60.0 if gone is None else gone - 1e-6
        # Open all the way there, and solid straight after.
        assert not any(inside(start, direction, i * 0.05) for i in range(int(clear / 0.05) + 1) if i * 0.05 < clear)
        if gone is not None:
            walls += 1
            assert inside(start, direction, gone + 1e-6)
    assert walls > 100


def test_a_shot_straight_along_the_grid():
    solid = {(5, 0, 0)}
    assert shooting.distance_to_wall(solid, 1.0, (0.5, 0.5, 0.5), (1.0, 0.0, 0.0), 50.0) == 4.5
    assert shooting.distance_to_wall(solid, 1.0, (0.5, 0.5, 0.5), (-1.0, 0.0, 0.0), 50.0) is None
    assert shooting.distance_to_wall(solid, 1.0, (0.5, 0.5, 0.5), (1.0, 0.0, 0.0), 4.0) is None


def test_the_first_player_in_the_way_is_hit_unless_behind_a_wall():
    places = [("far", (20.0, 0.5, 0.5)), ("near", (10.0, 0.6, 0.4)), ("behind", (-5.0, 0.5, 0.5)), ("aside", (8.0, 3.0, 0.5))]
    shot = dict(start=(0.5, 0.5, 0.5), direction=(1.0, 0.0, 0.0), reach=100.0, places=places, radius=0.4, height=1.8)
    end, who, hit = shooting.trace(set(), 1.0, **shot)
    assert who == "near" and hit and end[0] == pytest.approx(9.6)
    end, who, hit = shooting.trace({(7, 0, 0)}, 1.0, **shot)
    assert who is None and hit and end[0] == 7.0
    end, who, hit = shooting.trace(set(), 1.0, **{**shot, "places": []})
    assert who is None and not hit and end[0] == 100.5


def test_a_numbered_shot_always_strays_the_same_way():
    assert shooting.shot_chance(3, 7) == shooting.shot_chance(3, 7)
    assert len({shooting.shot_chance(pid, n) for pid in range(5) for n in range(50)}) == 250
    assert shooting.shot_chance(3, None) != shooting.shot_chance(3, None)


def test_shots_stay_inside_the_spread_and_fill_it():
    aim = shooting.shot_direction(0.7, 0.3, 0.0, (0.0, 0.0))
    strays = []
    for n in range(3000):
        direction = shooting.shot_direction(0.7, 0.3, 2.0, shooting.shot_chance(1, n))
        assert math.hypot(*direction) == pytest.approx(1.0)
        strays.append(math.degrees(math.acos(min(1.0, sum(a * b for a, b in zip(aim, direction))))))
    assert max(strays) <= 2.0 + 1e-6 and max(strays) > 1.9
    assert sum(s < 1.0 for s in strays) / len(strays) == pytest.approx(0.25, abs=0.04)  # even across the circle


def test_a_shooter_can_work_out_its_own_shots(make_server, run_ticks, clock, place):
    """Running and firing in bursts, with the shooter keeping its own count of recoil."""
    server = make_server(gameplay={"shots_per_mag": 1000})
    pid = server.add_player("A")
    place(server, pid, -30.0, 10.0)
    rules, dice = server.cfg["gameplay"], random.Random(2)
    recoil, number, last, expected, beams, fired = 0.0, 0, -1.0, [], [], []

    def frame():
        nonlocal recoil, number, last
        if fired:  # by now the server has done the move that came with the shot
            me = server.gs.players[pid]
            *aim, before = fired.pop()
            spread = shooting.spread_degrees(rules, math.hypot(me.vx, me.vy), me.on_ground, before)
            expected.append(shooting.shot_direction(*aim, spread, shooting.shot_chance(pid, len(expected))))
        beams.extend(b for b in server.combat_system.beam_events if b not in beams)
        recoil = shooting.recoil_after_time(rules, recoil, 1 / 60)
        if clock.t - last < 0.1 or (number // 8) % 2 and clock.t - last < 0.4:
            return
        last = clock.t
        yaw, pitch, forward = dice.uniform(-180, 180), dice.uniform(-20, 5), dice.choice((0.0, 1.0))
        fired.append((math.radians(yaw), math.radians(pitch), recoil))
        server.apply_client_input(pid, {"yaw": yaw, "pitch": pitch, "mz": forward, "fire": True, "shot": number})
        recoil = shooting.recoil_after_shot(rules, recoil)
        number += 1

    run_ticks(server, 10.0, frame)
    frame()
    run_ticks(server, 0.1, lambda: beams.extend(b for b in server.combat_system.beam_events if b not in beams))
    assert number > 40 and len(beams) == number
    for beam, direction in zip(beams, expected):
        real = [(beam["e" + k] - beam["s" + k]) / beam["len"] for k in "xyz"]
        assert math.dist(real, direction) < math.radians(0.1)
