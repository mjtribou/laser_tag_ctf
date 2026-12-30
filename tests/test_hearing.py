"""Robots hear enemies, about as well as people do."""
import math
import random
import statistics
import time
from types import SimpleNamespace

import pytest

from game.bot_ai import BLUR, Lookout, report_enemy
from game.constants import TEAM_BLUE, TEAM_RED
from game.hearing import Hearing
from training.match import Match, Setup

FLOOR = 0.9


class Hall:
    """A server with nothing but robots, on a floor without walls unless given some."""

    def __init__(self, *robots, walls=()):
        self.hearing = Hearing(SimpleNamespace(solid=set(walls), cube=1.0), 7.0)
        self.gs = SimpleNamespace(players={r.pid: r for r in robots})
        self.now = 100.0

    def thrown(self):
        return []

    def go(self, seconds):
        for _ in range(round(seconds * 10)):
            for r in self.gs.players.values():
                r.x, r.y = r.x + 0.1 * r.vx, r.y + 0.1 * r.vy
            self.now += 0.1
            self.hearing.listen(self, self.now)
        return self.hearing


def _robot(pid, x, y=0.0, team=TEAM_BLUE, vx=0.0, vy=0.0, crouching=False):
    return SimpleNamespace(pid=pid, team=team, x=x, y=y, z=FLOOR, vx=vx, vy=vy, alive=True, crouching=crouching, walking=False, reload_end=0.0)


def _heard(*robots, seconds=1.0, walls=()):
    return {r.kind for r in Hall(*robots, walls=walls).go(seconds).rumours(1)}


def test_who_runs_is_heard_and_who_creeps_is_not():
    me = _robot(1, 0.0, team=TEAM_RED)
    assert _heard(me, _robot(2, 12.0, vy=7.0)) == {"motor"}
    assert _heard(me, _robot(2, 12.0, vy=2.5, crouching=True)) == set()
    assert _heard(me, _robot(2, 12.0)) == set()
    assert _heard(me, _robot(2, 45.0, vy=7.0)) == set()


def test_walking_is_next_to_silent_in_the_real_rules(make_server, run_ticks, place):
    from game.noise_finder import NoiseFinder

    def loud(keys):
        server = make_server()
        pid = server.add_player("A")
        place(server, pid, -60.0, 0.0, settle=0.3)
        finder = NoiseFinder(server.nav.solid, server.nav.cube, (), 7.0)
        server.inputs[pid] = {"yaw": 0.0, "mx": 1.0, **keys}
        run_ticks(server, 0.6, lambda: finder.hear(server.build_snapshot()))
        return finder.motors[pid][1]

    assert loud({}) > 0.9 and loud({"walk": True}) < 0.04 and loud({"crouch": True}) < 0.04


def test_robots_know_what_their_own_team_sounds_like():
    assert _heard(_robot(1, 0.0, team=TEAM_RED), _robot(2, 8.0, team=TEAM_RED, vy=7.0)) == set()

    def after(owner, *effects, beam=None):
        mate, enemy = _robot(2, 8.0, team=TEAM_RED), _robot(3, 9.0)
        hall = Hall(_robot(1, 0.0, team=TEAM_RED), mate, *([enemy] if owner != 2 else []))
        hall.go(0.3)
        for kind, x in effects:
            hall.hearing.effect({"kind": kind, "x": x, "y": 0.0, "z": FLOOR})
        if beam is not None:
            hall.hearing.shots([{"t": hall.now + 0.05, "sx": beam, "sy": 0.0, "sz": 1.4, "ex": beam, "ey": 30.0, "ez": 1.4, "owner": owner, "hit": False}])
        return {r.kind for r in hall.go(0.1).rumours(1)}

    assert after(2, beam=8.0) == set() and after(3, beam=9.0) == {"shot"}
    assert after(2, ("portal", 8.0), ("launch", 8.0)) == set()
    assert after(3, ("portal", 8.6)) == set()  # it may as well have been the teammate next to it
    assert after(3, ("portal", 11.0)) == {"portal"}


def test_walls_muffle_and_so_does_a_robots_own_motor():
    wall = [(6, y, z) for y in range(-30, 40) for z in range(-1, 8)]
    still, runs = _robot(1, 0.0, team=TEAM_RED), _robot(1, 0.0, team=TEAM_RED, vy=7.0)
    assert _heard(still, _robot(2, 14.0, vy=7.0)) == {"motor"}
    assert _heard(still, _robot(2, 14.0, vy=7.0), walls=wall) == {"motor"}
    assert _heard(runs, _robot(2, 14.0, vy=7.0)) == set()
    assert _heard(runs, _robot(2, 5.0, vy=7.0)) == {"motor"}


def test_the_guess_is_rough_and_listening_again_does_not_average_it_out():
    random.seed(3)

    def off(x):
        out = []
        for _ in range(150):
            hall = Hall(_robot(1, 0.0, team=TEAM_RED), _robot(2, x, -3.0, vy=7.0))
            first = hall.go(0.8).rumours(1)[0]
            enemy = hall.gs.players[2]
            out.append(math.dist(first.spot[:2], (enemy.x, enemy.y)))
        return statistics.median(out)

    assert 0.3 < off(4.0) < off(12.0) < off(24.0) < 24.0
    hall = Hall(_robot(1, 0.0, team=TEAM_RED), _robot(2, 10.0, vy=7.0))
    turns = []
    for _ in range(8):
        rumour, enemy = hall.go(0.1).rumours(1), hall.gs.players[2]
        if rumour:
            turns.append(math.atan2(rumour[0].spot[1], rumour[0].spot[0]) - math.atan2(enemy.y, enemy.x))
    steady = turns[2:]  # once the motor is up to speed
    assert len(steady) > 3 and max(steady) - min(steady) < math.radians(2.0)


def test_whoever_is_out_is_forgotten_and_so_are_old_noises():
    hall = Hall(_robot(1, 0.0, team=TEAM_RED), _robot(2, 10.0, vy=7.0))
    hall.go(0.6)
    enemy = hall.gs.players[2]
    enemy.vy = 0.0
    assert hall.go(1.0).rumours(1) and hall.hearing.newest([1])
    assert not hall.go(5.0).rumours(1) and hall.hearing.newest([1]) is None
    enemy.vy = 7.0
    assert hall.go(0.8).rumours(1)
    enemy.alive = False
    assert not hall.go(0.2).rumours(1)


def test_shots_are_heard_in_practice_matches_too():
    match, kinds = Match(Setup("crossroads", "Comet", "Comet", 4, 40.0, 5)), set()
    match.run(lambda: kinds.update(r.kind for pid in match.server.gs.players for r in match.server.hearing.rumours(pid)))
    assert {"motor", "shot"} <= kinds


@pytest.mark.parametrize("hearing", [True, False])
def test_a_bot_turns_to_someone_running_behind_it(make_server, run_ticks, place, hearing):
    server = make_server(server={"bot": {"hearing": hearing, "commanders": {"red": "none", "blue": "none"}, "fill": False, "per_team_target": 0}})
    bot, enemy = server.add_player("Bot", is_bot=True, team=TEAM_RED), server.add_player("Eve", team=TEAM_BLUE)
    brain, me = server.bot_brains[bot], server.gs.players[bot]
    brain.mover.steer = lambda *_: (0.0, 0.0, False)  # stand still and listen
    place(server, enemy, 9.0, -8.0)
    place(server, bot, 0.0, 0.0)
    me.yaw_rad = math.pi / 2  # to the other side
    leads = []

    def run_up():
        server.inputs[enemy] = {"yaw": 0.0, "mz": 1.0}
        leads.append(brain._lead(me, time.time()))

    run_ticks(server, 1.2, run_up)
    assert any(leads) is hearing


def test_bots_look_where_their_team_saw_someone(make_server):
    server = make_server(server={"bot": {"hearing": False, "commanders": {"red": "none", "blue": "none"}, "fill": False, "per_team_target": 0}})
    bot = server.add_player("Bot", is_bot=True, team=TEAM_RED)
    brain, me = server.bot_brains[bot], server.gs.players[bot]
    report_enemy(TEAM_RED, SimpleNamespace(pid=9, x=me.x + 10.0, y=me.y, z=me.z), 100.0)
    assert brain._lead(me, 101.0) == pytest.approx((me.x + 10.0, me.y, me.z))
    assert brain._lead(me, 110.0) is None  # too long ago
    report_enemy(TEAM_RED, SimpleNamespace(pid=9, x=me.x + 80.0, y=me.y, z=me.z), 110.0)
    assert brain._lead(me, 110.0) is None  # too far away to matter


def test_people_who_spin_report_nobody():
    def looks(turn):
        me = SimpleNamespace(pid=1, team=TEAM_RED, x=0.0, y=0.0, z=FLOOR, yaw_rad=-math.pi / 2, pitch_rad=0.0, alive=True)
        enemy = SimpleNamespace(pid=2, team=TEAM_BLUE, x=10.0, y=0.0, z=FLOOR, alive=True, carrying_flag=None)
        eyes, seen = Lookout(TEAM_RED, lambda a, b: True, (360.0, 60.0)), 0
        for i in range(10):
            seen += eyes.look(me, [enemy], 100.0 + 0.1 * i)
            me.yaw_rad += turn * 0.1
        return seen

    assert looks(0.0) > 0 and looks(1.3 * BLUR) == 0
