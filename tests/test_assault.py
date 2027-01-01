"""Rounds in which red attacks and blue defends, and the towns made for them."""
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from game.bot_vision import open_between
from game.commander.assault import ATTACKS, DEFENCES, STYLES, AssaultCommander, AssaultGround
from game.commander.desk import make_commander
from game.commander.orders import Job
from game.commander.point_ground import End
from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.situation import Enemy, FlagState, Mate, Situation
from game.constants import CAPTURE_POINT_RADIUS, TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED
from game.map_gen import load_from_file
from game.modes import AssaultMode
from render.block_textures import look_of
from training.match import Match, Setup

ROOT = Path(__file__).resolve().parents[1]
TOWNS = ("saltmarket", "terraces", "quayside")
RULES = {"to_win": 2, "ready_seconds": 1.0, "hold_seconds": 3.0, "round_seconds": 20.0}
ROUNDS = {"after_seconds": 2.0}
towns = pytest.mark.parametrize("town", TOWNS)


def _town(name):
    return f"configs/maps/{name}.json"


@pytest.fixture
def game(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS, "assault": RULES}, map_file=_town("saltmarket"))
    red, blue = server.add_player("Red"), server.add_player("Blue")
    assert [server.gs.players[p].team for p in (red, blue)] == [TEAM_RED, TEAM_BLUE]
    run_ticks(server, 1.1)
    assert type(server.game_mode) is AssaultMode and server.game_mode.phase == "live"
    return server, red, blue


def _put(server, pid, spot):
    server.move_player(pid, spot[0], spot[1], spot[2] + 1.0)


def _flag(server):
    return server.gs.flags[TEAM_NEUTRAL]


def _wins(server):
    return server.team_captures[TEAM_RED], server.team_captures[TEAM_BLUE]


# ---------- Rules ----------
@pytest.mark.parametrize("point", [0, 1])
def test_attackers_win_by_holding_the_flag_on_either_point(game, run_ticks, point):
    server, red, _ = game
    _put(server, red, server.mapdata.flag_stands[0])
    run_ticks(server, 0.2)
    assert _flag(server).carried_by == red
    _put(server, red, server.mapdata.capture_points[point])
    run_ticks(server, 2.5)
    assert _wins(server) == (0, 0)
    run_ticks(server, 0.8)
    assert _wins(server) == (1, 0) and server.game_mode.result == {"team": TEAM_RED, "why": "capture"}


def test_defenders_cannot_touch_the_flag_and_it_stays_where_it_falls(game, run_ticks):
    server, red, blue = game
    m = server.mapdata
    _put(server, blue, m.flag_stands[0])
    run_ticks(server, 0.3)
    assert _flag(server).carried_by is None
    x, y, z = m.capture_points[0]
    server._drop_flag(TEAM_NEUTRAL, x - 6.0, y, z)
    _put(server, blue, (x - 6.0, y, z))
    run_ticks(server, 5.0)
    assert not _flag(server).at_base and _flag(server).carried_by is None
    assert math.dist((_flag(server).x, _flag(server).y), (x - 6.0, y)) < 0.1
    _put(server, blue, m.blue_base)
    _put(server, red, (x - 6.0, y, z))
    run_ticks(server, 0.2)
    assert _flag(server).carried_by == red


def test_time_is_on_the_side_of_the_defenders(game, run_ticks):
    server, red, _ = game
    _put(server, red, server.mapdata.flag_stands[0])
    run_ticks(server, 17.5)  # of 20 seconds
    _put(server, red, server.mapdata.capture_points[0])
    run_ticks(server, 2.0)
    assert server.game_mode.capture_under_way() is not None  # too late, though
    run_ticks(server, 1.0)
    assert _wins(server) == (0, 1) and server.game_mode.result == {"team": TEAM_BLUE, "why": "time"}


@pytest.mark.parametrize("out, winner", [(TEAM_RED, TEAM_BLUE), (TEAM_BLUE, TEAM_RED), (None, TEAM_BLUE)])
def test_the_last_team_standing_wins_and_the_defenders_if_there_is_none(game, run_ticks, out, winner):
    server, red, blue = game
    for pid in (red, blue):
        if out in (None, server.gs.players[pid].team):
            server.gs.players[pid].alive = False
    run_ticks(server, 0.1)
    assert server.game_mode.result == {"team": winner, "why": "elimination"}


def test_nobody_can_set_off_before_the_start(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS, "assault": {**RULES, "ready_seconds": 2.0}}, map_file=_town("saltmarket"))
    red, blue = server.add_player("Red"), server.add_player("Blue")
    run_ticks(server, 0.3)
    at = server.gs.players[red]
    server.move_player(red, at.x, 6.5, at.z)  # from some of the places where red may begin, a crate is right ahead
    was = {pid: (server.gs.players[pid].x, server.gs.players[pid].y) for pid in (red, blue)}
    moved = lambda: {pid: math.dist((server.gs.players[pid].x, server.gs.players[pid].y), was[pid]) for pid in was}
    server.inputs[red] = {"mz": 1.0, "yaw": -90.0, "fire": True}
    server.inputs[blue] = {"mz": 1.0, "yaw": 90.0, "fire": True}
    run_ticks(server, 1.5)
    assert server.game_mode.phase == "ready" and max(moved().values()) < 0.05
    assert not server.recent_beams and server.own_state(red) is None and server.own_state(blue) is None
    run_ticks(server, 1.0)
    assert server.game_mode.phase == "live" and server.recent_beams and min(moved().values()) > 1.0


def test_nobody_changes_sides_and_the_first_to_enough_wins_the_match(game, run_ticks):
    server, red, blue = game
    for n in range(2):
        server.gs.players[red].alive = False
        run_ticks(server, 0.1)
        assert _wins(server) == (0, n + 1) and server.game_mode.snapshot(0.0)["attackers"] == TEAM_RED
        run_ticks(server, 3.2 if n == 0 else 0.0)
    assert server.match_over and server.winner == TEAM_BLUE


def test_the_usual_rules_are_for_four_rounds():
    rules = json.loads((ROOT / "configs" / "defaults.json").read_text())["server"]["assault"]
    assert rules["to_win"] == 4 and rules["round_seconds"] >= 60.0


# ---------- Towns ----------
@towns
def test_a_town_gives_both_teams_a_chance(make_server, town):
    server = make_server(map_file=_town(town))
    m, nav = server.mapdata, server.nav

    def seconds(a, b):
        return min(nav.route_length(a, nav.route(a, b, lane)) for lane in (-1, 0, 1)) / 7.0

    assert m.assault and m.name and m.about
    flag, points = m.flag_stands[0], m.capture_points
    assert seconds(m.red_base, flag) < 2.0, "the flag is right outside the attackers' base"
    ways = [seconds(flag, p) for p in points]
    assert 8.0 < min(ways) and max(ways) < 1.25 * min(ways) < 18.0, "either point is worth it"
    assert points[0][1] > 0.0 > points[1][1], "A is in the north"
    # Defenders get there first, but cannot be at both. A is a little closer to them than B.
    lead = [seconds(m.red_base, flag) + way - seconds(m.blue_base, point) for way, point in zip(ways, points)]
    assert 1.5 < min(lead) and max(lead) < 5.5 and 0.5 < lead[0] - lead[1] < 2.0 and seconds(m.blue_base, points[0]) < seconds(m.blue_base, points[1])
    assert seconds(*points) > 7.0
    eyes = [nav.point(c) for c in nav.reachable]
    ours, theirs = ([(x, y, z + 1.5) for x, y, z in eyes if math.dist((x, y), base[:2]) < 6.0][::3] for base in (m.red_base, m.blue_base))
    assert not any(open_between(nav.solid, nav.cube, a, b) for a in ours for b in theirs), "nobody shoots from base to base"


@towns
@pytest.mark.parametrize("end", list(End), ids="AB")
def test_a_point_can_be_attacked_from_more_than_one_side_and_has_cover(make_server, town, end):
    server = make_server(map_file=_town(town))
    m, ground, nav = server.mapdata, server.commander_desk.ground, server.nav
    assert isinstance(ground, AssaultGround)
    spot, point = ground.holding(TEAM_RED, end), m.capture_points[end]
    assert math.dist(spot[:2], point[:2]) < CAPTURE_POINT_RADIUS and nav.cell_at(spot) in nav.reachable
    ways = [nav.route(m.flag_stands[0], point, lane) for lane in (-1, 0, 1)]
    before = [next(s.pos for s in reversed(way) if math.dist(s.pos[:2], point[:2]) > 14.0) for way in ways]
    assert max(math.dist(a, b) for a in before for b in before) > 8.0


@towns
def test_everyone_sees_a_town_as_it_is(make_server, town):
    """The halves are not alike, so nothing is turned round for blue."""
    ground = make_server(map_file=_town(town)).commander_desk.ground
    assert ground.seen_by(TEAM_BLUE, 1.0, 2.0, 3.0) == (1.0, 2.0, 3.0) and ground.side(TEAM_RED) == ground.side(TEAM_BLUE)
    nav = ground.nav
    for number in range(len(ground._spots)):
        for turn in range(5):
            spot = ground.spot(TEAM_BLUE, number, turn)
            assert spot == ground.spot(TEAM_RED, number, turn) and nav.cell_at(spot) in nav.reachable


def test_towns_look_alike_and_like_nothing_else():
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    usual, town = look_of(cfg), look_of(cfg, "town")
    assert town["images"] != usual["images"] and all((ROOT / f"{town['images']}_{kind}.jpg").exists() for kind in ("base", "normal", "rough", "glow"))
    for path in sorted((ROOT / "configs" / "maps").glob("*.json")):
        m = load_from_file(str(path))
        assert (m.look == "town") == (path.stem in TOWNS) == m.assault
        if m.look:
            assert {str(b.box_type) for b in m.blocks} <= set(town["types"])


# ---------- Commanders ----------
def test_every_commander_knows_how_to_attack_and_to_defend():
    assert set(STYLES) == set(POINT_PERSONALITIES)
    for attack, defence in STYLES.values():
        assert set(attack) <= set(ATTACKS) and set(defence) <= set(DEFENCES)
    assert isinstance(make_commander("scripted", rounds=True, side="attack"), AssaultCommander)


@towns
def test_bots_play_it_out(town):
    """Attackers get the flag and bring it to a point; defenders go to both."""
    match = Match(Setup(town, make_commander("Convoy", 1, rounds=True, side="attack"), make_commander("Warden", 2, rounds=True, side="defend"), seed=3, seconds=60.0, pauses=False, to_win=9))
    server, seen = match.server, {"carried": False, "guards": set(), "ends": 0}

    def look():
        flag = server.gs.flags[TEAM_NEUTRAL]
        if flag.carried_by is not None:
            assert server.gs.players[flag.carried_by].team == TEAM_RED
            seen["carried"] = True
        for order in server.commander_desk.orders[TEAM_BLUE].values():
            if order.job is Job.GO:
                seen["guards"].add(server.commander_desk.ground.end_of(order.place))
    match.run(look)
    assert seen["carried"] and {End.A, End.B} <= seen["guards"] and sum(_wins(server)) >= 1


def test_defenders_all_go_to_where_the_flag_is_seen():
    """It takes the flag to win at a point, so nobody has to stay at the other one."""
    commander = make_commander("Warden", 1, rounds=True, side="defend")
    match = Match(Setup("saltmarket", "none", commander, seed=5, seconds=30.0, pauses=False))
    server, ground = match.server, match.server.commander_desk.ground
    bots = tuple(Mate(i, True, True, 0.0, ground.points[i % 2], False, 0, 1.0, None) for i in range(5))
    x, y, z = ground.points[End.A]
    enemies = tuple(Enemy(10 + i, True, (x - 20.0 - i, y, z), 0.5, i == 0) for i in range(3))
    orders = commander.decide(Situation(0.0, TEAM_BLUE, ground, FlagState.THEIRS, (x - 20.0, y, z), round=1, mates=bots, enemies=enemies))
    assert len(orders) == 5 and all(ground.end_of(o.place) == End.A for o in orders.values())
    feint = tuple(replace(e, carrying=False) for e in enemies)
    orders = commander.decide(Situation(3.0, TEAM_BLUE, ground, FlagState.THEIRS, (x - 40.0, y, z), round=1, mates=bots, enemies=feint))
    assert {ground.end_of(o.place) for o in orders.values()} == {End.A, End.B}


def test_updates_say_who_is_a_person(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS, "assault": RULES}, bots=3, map_file=_town("terraces"))
    me = server.add_player("Red", team=TEAM_RED)
    run_ticks(server, 0.2)
    assert [p["pid"] for p in server.build_snapshot()["players"] if p.get("human")] == [me]


def test_scores_say_how_strong_robots_are(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS, "assault": RULES}, bots=3, map_file=_town("terraces"))
    me = server.add_player("Red", team=TEAM_RED)
    run_ticks(server, 0.2)
    for pid, brain in server.bot_brains.items():
        brain.skill = replace(brain.skill, wits=0.1 * pid, aim=0.1 * pid, eyes=0.1 * pid)
    shown = {p["pid"]: p.get("rating") for p in server.build_snapshot()["players"]}
    assert shown.pop(me) is None  # people have a rating only on the ladder
    ratings = [shown[pid] for pid in sorted(shown)]
    assert len(ratings) >= 5 and ratings == sorted(ratings) and 700 < ratings[0] < ratings[-1] < 2100


def test_people_are_told_what_to_do(make_server, run_ticks):
    server = make_server(server={"rounds": ROUNDS, "assault": RULES}, bots=3, map_file=_town("terraces"))
    server.commander_desk._chosen = {TEAM_RED: "Comet", TEAM_BLUE: "Warden"}
    server.commander_desk.new_match()
    server.commander_desk.strict = True
    red, blue = server.add_player("Red", team=TEAM_RED), server.add_player("Blue", team=TEAM_BLUE)
    run_ticks(server, 3.0)
    from time import time
    for pid in (red, blue):
        hint = server.commander_desk.adviser.tell(pid, time())
        assert hint and hint["text"] and "our side" not in hint["text"].lower()


def test_commanders_with_a_map_see_a_town_as_it_is():
    """Nothing is turned round for the defenders, and there is one flag for both ends."""
    import numpy as np

    from game.commander.plans import LAYOUT
    from game.commander.spots import SPOTS
    from training.match import CommanderEnv

    seen = {}
    for team in (TEAM_RED, TEAM_BLUE):
        s = CommanderEnv(team).reset(Setup("terraces", "Comet", "Warden", seed=3, seconds=30, per_team=3))
        view, spots = LAYOUT.see(s), s.ground.spots
        assert len(spots.places) == SPOTS and len(view.flags) == 2 and view.flags[0] == view.flags[1]
        assert [spots.nearest(m.spot) for m in sorted(s.mates, key=lambda m: m.pid)] == list(view.at)
        assert all(np.isfinite(x).all() and np.abs(x).max() < 6.0 for x in (view.mates, view.enemies, view.whole, spots.facts))
        seen[team] = view, spots
    x, y, z = seen[TEAM_BLUE][1].stand(TEAM_BLUE, 5)
    assert (x, y, z) == seen[TEAM_BLUE][1].stand(TEAM_RED, 5) == pytest.approx(tuple(seen[TEAM_BLUE][1].places[5]))
    assert seen[TEAM_RED][0].mates[0, 2] < 0 < seen[TEAM_BLUE][0].mates[0, 2]  # on their own side of the town


def test_learned_commanders_do_what_they_have_learned(tmp_path, monkeypatch):
    from game.commander import policy
    from game.commander.point_features import POINTS

    monkeypatch.setattr(policy, "FOLDER", tmp_path)
    weights = {f"{name}.{what}": __import__("numpy").zeros((to, into) if what == "weight" else to) for name, (into, to) in policy.layers(POINTS).items() for what in ("weight", "bias")}
    policy.save(tmp_path / "attack" / "Raider.npz", weights, {}, POINTS)
    assert make_commander("learned", 1, rounds=True, side="attack").name == "Raider" and make_commander("Raider", 1, rounds=True, side="attack").mirror is False
    assert isinstance(make_commander("learned", 1, rounds=True, side="defend"), AssaultCommander)  # nobody has learned that yet
