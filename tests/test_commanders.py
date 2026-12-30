"""Commanders give orders from what their team knows, and bots carry them out."""
import math
import random

import pytest

from game.commander.desk import DECIDE_SECONDS, SOONEST, CommanderDesk, make_commander
from game.commander.orders import PLACES, Job, Lane, Order, Stance, go, lane_of, place, place_name, turns
from game.commander.scripted import PERSONALITIES
from game.commander.situation import FlagState
from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

FRONTIER = "configs/maps/frontier.json"
MAPS = ["reactor", "skyline", "ziggurat", "pinball", "trench", "warp_works", "frontier", "switchback", "canyon", "dockyard"]


class Fixed:
    """Gives everyone the same order, and remembers what it was told."""

    plan = "as told"

    def __init__(self, order=None, name="Fixed"):
        self.order, self.name, self.told = order, name, []

    def reset(self):
        self.told.clear()

    def decide(self, situation):
        self.told.append(situation)
        return {m.pid: self.order for m in situation.bots} if self.order else {}


@pytest.fixture
def play(make_server, run_ticks):
    """Start a match with these commanders and run it for a while."""

    def _play(red="none", blue="none", seconds=1.0, bots=2, map_file=FRONTIER, seed=1):
        random.seed(seed)
        server = make_server(bots=bots, map_file=map_file)
        server.commander_desk = CommanderDesk(server, {"red": red, "blue": blue})
        server.commander_desk.strict = True
        run_ticks(server, seconds)
        return server

    return _play


def _team(server, team):
    return [p for p in server.gs.players.values() if p.team == team]


# ---------- Places ----------
def test_places_are_named_from_the_teams_own_side():
    assert place_name(place(0, Lane.LEFT)) == "our base, left" and place_name(place(4, Lane.RIGHT)) == "their base, right"
    assert {lane_of(n) for n in range(PLACES)} == set(Lane)


@pytest.mark.parametrize("name", MAPS)
def test_every_place_can_be_reached_and_is_fair(play, name):
    server = play(bots=1, seconds=0.1, map_file=f"configs/maps/{name}.json")
    ground, m = server.commander_desk.ground, server.mapdata
    for number in range(PLACES):
        for turn in range(5):
            red, blue = ground.spot(TEAM_RED, number, turn), ground.spot(TEAM_BLUE, number, turn)
            assert blue == (-red[0], -red[1], red[2])
            assert server.nav.route(m.red_base, red) and server.nav.route(m.blue_base, blue)
    # Left, seen facing the enemy, is higher y for red. The places run from home to away.
    assert ground.centre(place(2, Lane.LEFT))[1] > 0 > ground.centre(place(2, Lane.RIGHT))[1]
    along = [ground.centre(place(d, Lane.CENTRE))[0] for d in range(5)]
    assert along == sorted(along) and ground.nearest_place(along[3], 0.0) == place(3, Lane.CENTRE)


def test_bots_with_the_same_order_get_different_turns():
    same = go(2, Lane.LEFT)
    assert turns({5: same, 3: same, 4: Order(Job.TAKE), 9: go(2, Lane.RIGHT)}) == {3: 0, 5: 1, 4: 0, 9: 0}


# ---------- What a commander is told ----------
def test_both_teams_see_the_same_thing_from_their_own_side(play):
    red, blue = Fixed(), Fixed()
    server = play(red, blue, bots=2)
    for commander, team in ((red, TEAM_RED), (blue, TEAM_BLUE)):
        s = commander.told[-1]
        assert s.team == team and s.flag is FlagState.HOME and len(s.bots) == 2 and len(s.enemies) == 2
        assert all(m.spot[0] < -80 for m in s.mates)  # their own base is behind them
        assert all(e.spot is None for e in s.enemies)  # 200 m away, behind walls


def test_enemies_are_only_known_once_seen(play, run_ticks):
    red = Fixed()
    server = play(red, bots=1)
    me, enemy = _team(server, TEAM_RED)[0], _team(server, TEAM_BLUE)[0]
    server.bot_brains.pop(enemy.pid)
    server.inputs[enemy.pid] = {}
    server.move_player(enemy.pid, me.x, me.y + 6, me.z)
    me.yaw_rad = 0.0  # facing along +y, so straight at them
    server.bot_brains[me.pid]._engagement_range = 0.0
    now = server.start_time + 1.0
    server.bot_brains[me.pid].decide(me, server.gs, server.mapdata)
    seen = server.commander_desk.situation(TEAM_RED, now).enemies[0]
    assert seen.alive and math.dist(seen.spot, (me.x, me.y + 6, me.z)) < 0.5
    enemy.alive = False
    assert server.commander_desk.situation(TEAM_RED, now).enemies[0].spot is None


def test_an_enemy_carrier_is_where_the_team_believes_and_not_where_they_are(play, run_ticks):
    red = Fixed(Order(Job.GO, place(0, Lane.LEFT)))
    server = play(red, bots=1)
    enemy, flag = _team(server, TEAM_BLUE)[0], server.gs.flags[TEAM_NEUTRAL]
    server.bot_brains.pop(enemy.pid)
    server.inputs[enemy.pid] = {}
    flag.carried_by, flag.at_base, enemy.carrying_flag = enemy.pid, False, TEAM_NEUTRAL
    server.move_player(enemy.pid, 0.5, 0.5, 1.9)
    run_ticks(server, 0.6)
    assert red.told[-1].flag is FlagState.THEIRS
    server.move_player(enemy.pid, 0.5, -25.5, 0.9)  # not on the way home, and nobody saw
    run_ticks(server, 4.0)
    x, y, _ = red.told[-1].flag_spot
    assert x > 15 and y > -20


# ---------- When it decides ----------
def test_decides_once_in_every_two_seconds_and_when_the_flag_changes_hands(play, run_ticks):
    red, blue = Fixed(go(0, Lane.LEFT)), Fixed(go(0, Lane.LEFT))
    server = play(red, blue, bots=1, seconds=20.1)
    for told in (red.told, blue.told):
        since = [s.now - told[0].now for s in told]
        assert [int(t / DECIDE_SECONDS) for t in since if t < 20.0] == list(range(len([t for t in since if t < 20.0])))
        gaps = [b - a for a, b in zip(since, since[1:])]
        assert min(gaps) >= SOONEST - 0.02 and max(gaps) - min(gaps) > 0.5  # nobody can predict them
    assert sum(abs(a.now - b.now) > 0.05 for a, b in zip(red.told[1:], blue.told[1:])) >= 6  # nor do they keep step
    server.commander_desk._next[TEAM_RED] = server.commander_desk._last[TEAM_RED] + 3.0
    run_ticks(server, 0.6)
    before, flag = len(red.told), server.gs.flags[TEAM_NEUTRAL]
    flag.at_base, flag.carried_by, flag.x, flag.y = False, None, 40.0, 0.0
    run_ticks(server, 0.55)
    assert len(red.told) == before + 1 and red.told[-1].flag is FlagState.LOOSE


def test_a_broken_commander_does_not_stop_the_game(play, run_ticks, capsys):
    class Broken(Fixed):
        def decide(self, situation):
            raise RuntimeError("oops")

    server = play(bots=1)
    server.commander_desk = CommanderDesk(server, {"red": Broken()})
    run_ticks(server, 3.0)
    assert "oops" in capsys.readouterr().out
    assert all(b.last_decision is not None for b in server.bot_brains.values())  # they choose for themselves


def test_people_are_teammates_but_not_ordered_about(play, run_ticks):
    red = Fixed(go(0, Lane.LEFT))
    server = play(red, bots=2)
    pid = server.add_player("Ann", team=TEAM_RED)
    run_ticks(server, 4.1)
    s = red.told[-1]
    ann = next(m for m in s.mates if m.pid == pid)
    assert not ann.ours_to_order and ann not in s.bots and pid not in server.commander_desk.orders[TEAM_RED]


# ---------- Carrying out orders ----------
def test_go_means_going_there_and_keeping_watch(play):
    server = play(Fixed(go(1, Lane.RIGHT)), bots=3, seconds=16)
    ground, bots = server.commander_desk.ground, _team(server, TEAM_RED)
    spots = [ground.spot(TEAM_RED, place(1, Lane.RIGHT), i) for i in range(3)]
    for bot in bots:
        assert min(math.dist((bot.x, bot.y), s[:2]) for s in spots) < 1.5
        assert server.bot_brains[bot.pid].last_decision.name == "hold_place"
    assert min(math.dist((a.x, a.y), (b.x, b.y)) for a in bots for b in bots if a is not b) > 2.0


def test_the_lane_decides_the_way_round(play):
    def furthest(lane):
        server = play(Fixed(Order(Job.TAKE, lane=lane)), bots=1, seconds=0.5)
        server.bot_brains[_team(server, TEAM_RED)[0].pid].mover  # the route is worked out by now
        return [y for _, y in server.bot_brains[_team(server, TEAM_RED)[0].pid].mover.path]

    assert max(furthest(Lane.LEFT)) > 12 and min(furthest(Lane.RIGHT)) < -12


def test_an_ambush_waits_until_they_are_close(play, run_ticks):
    server = play(Fixed(go(2, Lane.LEFT, Stance.AMBUSH)), bots=1, map_file="tests/maps/ai_test.json")
    me, enemy = _team(server, TEAM_RED)[0], _team(server, TEAM_BLUE)[0]
    brain = server.bot_brains[me.pid]
    server.bot_brains.pop(enemy.pid)
    x, y, z = server.commander_desk.ground.spot(TEAM_RED, place(2, Lane.LEFT), 0)
    fired = {}
    for away, facing in ((25.0, False), (8.0, False), (25.0, True)):
        server.move_player(me.pid, x, y, z + 0.9)
        enemy.x, enemy.y, enemy.z, enemy.alive = x + away, y, z + 0.9, True
        me.yaw_rad = -math.pi / 2
        enemy.yaw_rad = math.pi / 2 if facing else 0.0
        brain._clear_view = lambda mapdata: (lambda a, b: True)
        brain.decide(me, server.gs, server.mapdata)
        fired[away, facing] = brain._may_fire
    assert fired == {(25.0, False): False, (8.0, False): True, (25.0, True): True}  # unless they have been spotted


def test_escorts_surround_the_carrier(play, run_ticks):
    server = play(Fixed(Order(Job.ESCORT)), bots=4, seconds=0.5, map_file="tests/maps/ai_test.json")
    bots, flag = _team(server, TEAM_RED), server.gs.flags[TEAM_NEUTRAL]
    lead = bots[0]
    flag.carried_by, flag.at_base, lead.carrying_flag = lead.pid, False, TEAM_NEUTRAL
    targets = [server.bot_brains[b.pid].decide(b, server.gs, server.mapdata) and server.bot_brains[b.pid].last_decision for b in bots]
    assert targets[0].name == "return_flag"  # whoever has the flag brings it home
    assert all(t.name == "escort_carrier" for t in targets[1:])
    assert len({tuple(round(v) for v in t.target) for t in targets[1:]}) == 3


# ---------- Personalities ----------
@pytest.mark.parametrize("name", PERSONALITIES)
def test_every_personality_plays_a_match(play, name):
    server = play(make_commander(name, seed=3), "Blitz", bots=5, seconds=25, map_file="configs/maps/trench.json")
    desk = server.commander_desk
    assert desk.commanders[TEAM_RED].name == name and desk.commanders[TEAM_RED].plan
    assert set(desk.orders[TEAM_RED]) == {p.pid for p in _team(server, TEAM_RED)}
    assert sum(p.tags for p in server.gs.players.values()) > 0


def test_hammer_attacks_together(play, run_ticks):
    server = play("Hammer", bots=5, seconds=0.5)
    for _ in range(60):
        run_ticks(server, 0.5)
        xs = sorted(p.x for p in _team(server, TEAM_RED))
        if xs[-1] > -25 or server.commander_desk.commanders[TEAM_RED].plan == "storm: go" and any(e.last_visible for e in server.bot_brains.values()):
            break  # the first of them is nearly at the flag, or in a fight
    assert server.commander_desk.commanders[TEAM_RED].plan == "storm: go"
    assert xs[-1] - xs[2] < 25  # and most are close behind


def test_a_new_match_brings_new_commanders(play):
    server = play("random", "Spider")
    seen = set()
    for _ in range(12):
        server.commander_desk.new_match()
        seen.add(server.commander_desk.commanders[TEAM_RED].name)
        assert server.commander_desk.commanders[TEAM_BLUE].name == "Spider"
    assert len(seen) > 2
    with pytest.raises(ValueError, match="Hammer"):
        make_commander("Napoleon")


def test_commanders_know_when_a_captured_flag_is_due(make_server, clock, run_ticks):
    from game.commander.situation import FlagState

    server = make_server(bots=2)
    run_ticks(server, 0.1)
    next(iter(server.gs.flags.values())).away_until = clock.t + 6.0
    for team in (0, 1):
        s = server.commander_desk.situation(team, clock.t)
        assert s.flag is FlagState.HOME and s.flag_returns_in == pytest.approx(6.0)
