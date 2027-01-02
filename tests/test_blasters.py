"""The three blasters: what they do, who gets which, and how robots use them."""
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest

from game import shooting
from game.blasters import BLASTERS, LONGSHOT, PULSE, SCATTER, known, rules_for
from game.commander.desk import make_commander
from game.constants import TEAM_BLUE, TEAM_RED
from game.ecs import Weapon
from game.gadgets import GADGETS
from game.map_gen import load_from_file
from game.shooting import distance_to_wall
from game.surface_nav import ANY, OPEN, TIGHT, SurfaceNav
from game.bot_vision import open_between
from training.match import Match, Setup
from training.report import REACHES, _by_reach, _gadgets

ROOT = Path(__file__).resolve().parents[1]
GAMEPLAY = json.loads((ROOT / "configs" / "defaults.json").read_text())["gameplay"]
STILL = {"base_spread_deg": 0.0, "spread_move_factor": 0.0, "recoil_per_shot_deg": 0.0}


def _weapon(server, pid):
    return server.ecs.get_component(server.pid_to_entity[pid], Weapon)


# ---------- Rules ----------
def test_a_blaster_only_says_what_is_different():
    assert rules_for(GAMEPLAY, PULSE) == GAMEPLAY and rules_for({}, SCATTER) == {}
    for blaster in (SCATTER, LONGSHOT):
        rules = rules_for(GAMEPLAY, blaster)
        assert rules["shots_per_mag"] != GAMEPLAY["shots_per_mag"] and rules["run_speed"] == GAMEPLAY["run_speed"]
    assert [known(x) for x in (SCATTER, None, "cannon", ["pulse"], 3)] == [SCATTER, PULSE, PULSE, PULSE, PULSE]


def test_shots_stray_more_from_someone_who_moves():
    for blaster in BLASTERS:
        rules = rules_for(GAMEPLAY, blaster)
        still, walk, run, jump = (shooting.spread_degrees(rules, speed, ground, 0.0) for speed, ground in ((0, True), (2.5, True), (7, True), (0, False)))
        assert still < walk < run == jump
        assert shooting.spread_degrees(rules, 14.0, True, 0.0) == run  # no worse than that
    still, run = ([shooting.spread_degrees(rules_for(GAMEPLAY, b), speed, True, 0.0) for b in BLASTERS] for speed in (0, 7))
    assert still[2] < still[0] < still[1] and max(run) == run[2]  # the longshot is best when it stands, and worst when it runs


def _health(server, pid):
    return next(p["hp"] for p in server.build_snapshot()["players"] if p["pid"] == pid)


# ---------- Shooting ----------
@pytest.fixture
def duel(make_server, place):
    def _duel(blaster, metres, **gameplay):
        server = make_server(server={"respawn_seconds": 60}, gameplay={"hits_to_tag": 3, "rapid_fire_rate_hz": 5.0, **gameplay})
        a, b = server.add_player("A"), server.add_player("B")
        server.want_blaster(a, blaster)
        server.game_mode.hand_out_blaster(a)
        place(server, a, -60.0, 0.0, yaw=-90.0, settle=0.0)
        place(server, b, -60.0 + metres, 0.0, settle=0.2)
        return server, a, b

    return _duel


def _fire(server, pid, run_ticks, times=1, wait=1.0, first=0):
    beams = []
    for number in range(first, first + times):
        server.apply_client_input(pid, {"yaw": -90.0, "pitch": 0.0, "fire": True, "shot": number})
        run_ticks(server, wait, lambda: beams.extend(b for b in server.combat_system.beam_events if b not in beams))
    return beams


def test_a_scatter_shot_is_many_that_count_half_each(duel, run_ticks):
    server, a, b = duel(SCATTER, 2.0)
    beams = _fire(server, a, run_ticks)
    pellets = GAMEPLAY["blasters"][SCATTER]["pellets"]
    assert [x["pellet"] for x in beams] == list(range(pellets)) and {x["kind"] for x in beams} == {SCATTER}
    assert len({(x["ey"], x["ez"]) for x in beams}) == pellets  # each its own way
    assert not server.gs.players[b].alive and server.gs.players[a].tags == 1  # all at once, and out only once
    assert _weapon(server, a).shots_remaining == GAMEPLAY["blasters"][SCATTER]["shots_per_mag"] - 1


def test_a_scatter_is_of_little_use_far_away(duel, run_ticks):
    server, a, b = duel(SCATTER, 42.0, hits_to_tag=1)  # past the walls between
    server.move_player(a, -60.0, 12.0, 0.95)
    server.move_player(b, -18.0, 12.0, 0.95)
    _fire(server, a, run_ticks)
    assert server.gs.players[b].alive


def test_half_a_hit_is_what_is_left_and_shown(duel, run_ticks):
    server, a, b = duel(SCATTER, 6.0, blasters={SCATTER: {"pellets": 1, "hit_cost": 0.5, **STILL}})
    _fire(server, a, run_ticks, times=3)
    shown = next(p for p in json.loads(json.dumps(server.build_snapshot()))["players"] if p["pid"] == b)
    assert shown["hp"] == 1.5 and shown["alive"]
    _fire(server, a, run_ticks, first=3)
    assert json.dumps(_health(server, b)) == "1"  # and not 1.0
    _fire(server, a, run_ticks, times=2, first=4)
    assert not server.gs.players[b].alive


def test_a_longshot_takes_two_hits_at_once(duel, run_ticks):
    server, a, b = duel(LONGSHOT, 30.0)
    _fire(server, a, run_ticks)
    assert server.gs.players[b].alive and _health(server, b) == 1
    _fire(server, a, run_ticks, first=1)
    assert not server.gs.players[b].alive


def test_each_blaster_has_its_own_pace(duel, run_ticks):
    for blaster in BLASTERS:
        server, a, _ = duel(blaster, 60.0, shots_per_mag=60)
        rules, start = rules_for(server.cfg["gameplay"], blaster), _weapon(server, a).shots_remaining
        server.inputs[a] = {"fire": True}
        run_ticks(server, 2.0)
        fired = start - _weapon(server, a).shots_remaining
        assert 0 <= fired - math.floor(2.0 * rules["rapid_fire_rate_hz"]) <= 1


def test_the_second_shot_comes_no_sooner_than_the_others(duel, run_ticks, clock):
    server, a, _ = duel(LONGSHOT, 30.0)
    server.inputs[a], beams = {"fire": True}, []
    run_ticks(server, 2.5, lambda: beams.extend(b["t"] for b in server.combat_system.beam_events if b["t"] not in beams))
    between = 1.0 / rules_for(server.cfg["gameplay"], LONGSHOT)["rapid_fire_rate_hz"]
    assert len(beams) >= 3 and all(late - early > between - 0.07 for early, late in zip(beams, beams[1:]))


def test_the_shooter_can_work_out_every_pellet(duel, run_ticks):
    server, a, _ = duel(SCATTER, 60.0)
    rules = rules_for(server.cfg["gameplay"], SCATTER)
    for beam in _fire(server, a, run_ticks):
        way = shooting.shot_direction(math.radians(-90.0), 0.0, rules["base_spread_deg"], shooting.shot_chance(a, 0, beam["pellet"]))
        assert math.dist(way, [(beam["e" + k] - beam["s" + k]) / beam["len"] for k in "xyz"]) < 1e-3


# ---------- Choosing ----------
@pytest.fixture
def rounds(make_server, run_ticks):
    server = make_server(server={"rounds": {"enabled": True, "seconds": 5.0, "ready_seconds": 1.0, "over_seconds": 0.5, "to_win": 5}}, map_file="configs/maps/longreach.json")
    return server, server.add_player("Red", team=TEAM_RED), server.add_player("Blue", team=TEAM_BLUE)


def _until(server, run_ticks, phase):
    for _ in range(1200):
        if server.game_mode.phase == phase:
            return
        run_ticks(server, 1 / 60)
    raise AssertionError(f"never {phase}")


def test_people_choose_before_each_round_and_not_during_it(rounds, run_ticks):
    server, red, _ = rounds
    _until(server, run_ticks, "ready")
    server.apply_client_input(red, {"blaster": LONGSHOT})
    assert _weapon(server, red).blaster == LONGSHOT and _weapon(server, red).shots_remaining == GAMEPLAY["blasters"][LONGSHOT]["shots_per_mag"]
    _until(server, run_ticks, "live")
    for nonsense in ("cannon", 7, ["pulse"], {"a": 1}, None):
        server.apply_client_input(red, {"blaster": nonsense})
    server.apply_client_input(red, {"blaster": SCATTER})
    assert _weapon(server, red).blaster == LONGSHOT
    assert next(p for p in server.build_snapshot()["players"] if p["pid"] == red)["blaster"] == LONGSHOT
    server._handle_player_death(red)
    _until(server, run_ticks, "ready")
    assert _weapon(server, red).blaster == SCATTER


@pytest.mark.parametrize("names", [("Comet", "Vulture"), ("Viper", "Drifter")])
def test_commanders_hand_them_out_every_round(names):
    match, seen = Match(Setup("longreach", *names, seed=4, seconds=100.0, per_team=5, to_win=9, pauses=False)), {}

    def look():
        mode = match.server.game_mode
        if mode.phase == "live":
            seen.setdefault((mode.round, "begin"), {p.pid: p.blaster for p in match.server.gs.players.values()})
            seen[mode.round, "end"] = {p.pid: p.blaster for p in match.server.gs.players.values()}

    match.run(look)
    count = max(number for number, _ in seen)
    assert count >= 2 and all(seen[n, "begin"] == seen[n, "end"] for n in range(1, count + 1))
    assert len({b for has in seen.values() for b in has.values()}) >= 2  # not all the same


def test_scripted_commanders_have_their_favourites():
    counts = {}
    for name in ("Comet", "Convoy", "Vulture"):
        match = Match(Setup("longreach", name, "Warden", seed=1, seconds=60.0, per_team=5, to_win=9, pauses=False))
        chosen = []
        arms = match.server.commander_desk.commanders[TEAM_RED]
        match.run(lambda: chosen.append(tuple(arms.arms.values())))
        every = [b for has in set(chosen) for b in has]
        counts[name] = {b: every.count(b) / max(1, len(every)) for b in BLASTERS}
    assert counts["Comet"][LONGSHOT] == 0.0 < counts["Vulture"][LONGSHOT]


# ---------- Ways ----------
@pytest.fixture(scope="module")
def crossroads():
    m = load_from_file(str(ROOT / "configs/maps/crossroads.json"))
    nav = SurfaceNav({tuple(round(v - 0.5) for v in b.pos) for b in m.blocks}, 1.0, m.pads, m.portals, path=m.path)
    nav.limit_to(m.places())
    return m, nav


def test_robots_can_go_by_ways_that_suit_them(crossroads):
    m, nav = crossroads
    view = dict(zip(nav._ids, nav._views()))
    seen, long = {}, {}
    for likes in (TIGHT, ANY, OPEN):
        ways = [nav.route(base, point, lane, likes) for base in (m.red_base, m.blue_base) for point in m.capture_points for lane in (-1, 0, 1)]
        assert all(ways)
        long[likes] = sum(nav.route_length(base, way) for base, way in zip([m.red_base] * 6 + [m.blue_base] * 6, ways))
        spots = []
        for way in ways:
            for a, b in zip(way, way[1:]):
                steps = max(1, int(math.dist(a.pos, b.pos)))
                spots += [nav.nearest([p + (q - p) * i / steps for p, q in zip(a.pos, b.pos)]) for i in range(steps)]
        seen[likes] = np.mean([view[s] for s in spots if s in view])
    assert seen[TIGHT] < seen[ANY] < seen[OPEN]
    assert max(long.values()) < 1.15 * min(long.values())


@pytest.mark.parametrize("name", ["crossroads", "carousel", "bearpit", "stockyard", "wormhole", "longreach", "homestretch", "orbit", "undertow", "backstreets"])
def test_every_arena_has_an_open_way_and_a_tight_one(name):
    m = load_from_file(str(ROOT / f"configs/maps/{name}.json"))
    nav = SurfaceNav({tuple(round(v - 0.5) for v in b.pos) for b in m.blocks}, 1.0, m.pads, m.portals, path=m.path)
    nav.limit_to(m.places())
    views = np.array([v for cell, v in zip(nav._ids, nav._views()) if cell in nav.reachable])
    assert np.sum(views < 5.0) > 150  # places from where one sees no further than this many metres, in the alleys
    if m.flags_at_home:  # and in the larger arenas, there are places to see far from, but not everywhere
        some = [nav.point(c) for c in sorted(nav.reachable)[::97]]
        ways = [(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0.0, 2 * math.pi, 24, endpoint=False)]
        far = [max(distance_to_wall(nav.solid, nav.cube, (x, y, z + 1.4), way, 60.0) or 60.0 for way in ways) for x, y, z in some]
        assert 0.15 < np.mean(np.array(far) > 40.0) < 0.75
    else:  # in the others, along the avenues
        for x, way in ((-31.5, -1), (-31.5, 1), (31.5, -1), (31.5, 1)):
            assert open_between(nav.solid, nav.cube, (x, 6.0 * way, 1.5), (x, 30.0 * way, 1.5))


def test_each_blaster_has_a_look_of_its_own():
    raw = (ROOT / "models" / "blasters.glb").read_bytes()
    model = json.loads(raw[20:20 + int.from_bytes(raw[12:16], "little")])
    nodes = {n["name"]: n for n in model["nodes"]}
    assert set(nodes) == {*BLASTERS, *(f"{b}-muzzle" for b in BLASTERS)} and len({nodes[b]["mesh"] for b in BLASTERS}) == 3
    for blaster in BLASTERS:  # shots come out at its front, which is where z is least in this format
        front = min(model["accessors"][p["attributes"]["POSITION"]]["min"][2] for p in model["meshes"][nodes[blaster]["mesh"]]["primitives"])
        assert abs(front - nodes[f"{blaster}-muzzle"]["translation"][2]) < 0.03


# ---------- For training ----------
def test_matches_count_who_had_what_and_which_blaster_won():
    result = Match(Setup("longreach", "Vulture", "Shade", seed=4, seconds=60.0, per_team=5, to_win=9, pauses=False)).run()
    begun = [sum(has.values()) for has in result.arms]
    assert begun[0] == begun[1] >= 5 and begun[0] % 5 == 0
    assert [sum(has.values()) for has in result.gadgets] == begun and all(set(has) <= set(GADGETS) for has in result.gadgets)
    assert 0 < sum(result.duels.values()) <= sum(result.tags) and all(set(d.split(">")) <= set(BLASTERS) for d in result.duels)
    assert {who: len(metres) for who, metres in result.ranges.items()} == result.duels
    assert all(0 <= m < 150 for metres in result.ranges.values() for m in metres)


def test_the_training_page_shows_who_picks_which_grenade():
    new, old = {"name": "Raider", "file": "Raider-0002.npz"}, {"name": "Raider-0001", "file": "Raider-0001.npz"}
    matches = [
        {"round": 1, "red": new, "blue": {"name": "Warden"}},  # from before they were noted down
        {"round": 2, "red": new, "blue": {"name": "Warden"}, "gadgets": [{"smoke": 3, "blast": 1}, {"sensor": 4}]},
        {"round": 2, "red": old, "blue": {"name": "Warden"}, "gadgets": [{"blast": 4}, {"blast": 4}]},
        {"round": 3, "red": new, "blue": {"name": "Warden"}, "gadgets": [{"smoke": 4}, {"sensor": 4}]},  # nobody has learned from this yet
    ]
    found = _gadgets(matches, matches, {1: 0.1, 2: 0.2})
    assert found["now"]["Raider"] == {"blast": [0.125, 8], "smoke": [0.875, 8], "sensor": [0.0, 8]} and found["now"]["Warden"]["sensor"] == [0.667, 12]
    assert set(found["lines"]) == {"Raider"} and found["lines"]["Raider"]["smoke"] == [[0.2, 0.75, 4]]
    assert _gadgets(matches[:1], matches[:1], {1: 0.1}) == {}


def test_who_wins_from_how_far():
    matches = [{"ranges": {"scatter>pulse": [2, 3, 3, 20], "pulse>scatter": [1, 20, 20, 20], "scatter>scatter": [5]}}, {"ranges": {"longshot>scatter": [3], "scatter>longshot": [2]}}, {}]
    pairs = _by_reach(matches)["pairs"]
    near, far = bisect_right(REACHES, 2), bisect_right(REACHES, 20)
    assert pairs["scatter"]["pulse"][near] == [0.75, 4] and pairs["pulse"]["scatter"][near] == [0.25, 4]
    assert pairs["scatter"]["pulse"][far] == [0.25, 4]
    assert pairs["scatter"]["all"][near] == [0.625, 6]
    assert pairs["scatter"]["all"][far] is None  # it met no longshot there
    assert _by_reach([{"duels": {"scatter>pulse": 3}}]) == {}  # from before distances were kept


def test_robots_shoot_scatters_at_any_distance():
    """How far it is of use is up to the spread."""
    match, far = Match(Setup("quayside", "Convoy", "Warden", seed=4, seconds=60.0, per_team=5, to_win=9, pauses=False)), []
    brains, players = match.server.bot_brains, match.server.gs.players

    def look():
        for pid, brain in brains.items():
            p = players[pid]
            if p.alive and p.blaster == SCATTER and brain._may_fire and brain.last_visible:
                far.append(min((math.dist((p.x, p.y), (players[q].x, players[q].y)) for q in players if players[q].team != p.team and players[q].alive), default=0.0))

    match.run(look)
    assert max(far) > 20.0
