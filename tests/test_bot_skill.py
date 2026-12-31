"""Bots differ in how soon they notice, how well they aim and turn, and how much they see."""
import math
import random
import statistics
from types import SimpleNamespace

import pytest

from game.bot_ai import AStarBotBrain
from game.bot_skill import PERFECT, BotSkill, roll
from game.constants import TEAM_BLUE, TEAM_RED

POOR, GOOD = BotSkill(0.2, 0.2, 0.2), BotSkill(0.9, 0.9, 0.9)


def _brain(skill):
    return AStarBotBrain(TEAM_RED, (-30, 0, 0), (30, 0, 0), engaged_turn_rate_deg=420.0, skill=skill)


def _robot(pid, x, team=TEAM_BLUE):
    return SimpleNamespace(pid=pid, team=team, x=x, y=0.0, z=0.9, yaw_rad=-math.pi / 2, pitch_rad=0.0, alive=True, carrying_flag=None)


def _notices_after(skill, x, solid=None):
    brain, me, enemy = _brain(skill), _robot(1, 0.0, TEAM_RED), _robot(2, x)
    gs = SimpleNamespace(players={1: me, 2: enemy})
    mapdata = SimpleNamespace(blocks=solid or [], cube_size=1.0)
    for i in range(60):
        if brain._update_visible_enemies(me, gs, mapdata, 100.0 + i / 20):
            return i / 20
    return math.inf


def test_every_trait_makes_a_bot_better():
    assert GOOD.reaction < POOR.reaction and GOOD.aim_error < POOR.aim_error
    assert GOOD.turning > POOR.turning and GOOD.view > POOR.view
    assert (PERFECT.reaction, PERFECT.aim_error, PERFECT.turning, PERFECT.view) == (0.0, 0.0, 1.0, 1.0)


def test_noticing_takes_time_and_longer_from_afar_or_when_half_hidden():
    assert _notices_after(PERFECT, 10) == 0.0
    near, far = _notices_after(POOR, 10), _notices_after(POOR, 60)
    assert _notices_after(GOOD, 10) < near < far
    low_wall = SimpleNamespace(pos=(8.0, 0.0, 0.5), size=(1.0, 20.0, 1.0))
    assert _notices_after(POOR, 9.2, [low_wall]) > near


def test_someone_out_of_view_for_long_has_to_be_noticed_again():
    brain, me, enemy = _brain(POOR), _robot(1, 0.0, TEAM_RED), _robot(2, 10.0)
    part = (enemy.x, enemy.y, enemy.z)
    assert not brain._noticed(me, enemy, part, 100.0)
    brain._in_view[2] = (0.9, 100.9)  # for how long, and until when
    assert brain._noticed(me, enemy, part, 101.0)  # a glimpse lost for a moment
    assert not brain._noticed(me, enemy, part, 105.0)


def test_only_time_in_view_counts_and_turning_fast_blurs():
    enemy, me = _robot(2, 10.0), _robot(1, 0.0, TEAM_RED)
    part = (enemy.x, enemy.y, enemy.z)
    steady, glimpses, spinning = _brain(POOR), _brain(POOR), _brain(POOR)
    spinning._spin = math.radians(300.0)
    looks = [steady._noticed(me, enemy, part, 100.0 + i / 10) for i in range(10)]
    assert not looks[0] and looks[-1]
    assert not any(glimpses._noticed(me, enemy, part, 100.0 + 0.8 * i) for i in range(10))  # as when turning round and round
    assert not any(spinning._noticed(me, enemy, part, 100.0 + i / 10) for i in range(10))


@pytest.mark.parametrize("skill, most", [(PERFECT, 0.0), (GOOD, 1.2), (POOR, 6.0)])
def test_aim_strays_with_skill(skill, most):
    random.seed(1)
    brain, me = _brain(skill), _robot(1, 0.0, TEAM_RED)
    brain._aim_point, brain._aim_rate, brain._on_guard = (20.0, 0.0, 1.44), 100.0, False
    off = []
    for i in range(600):
        brain._turn(me, (0.0, 0.0), 1000.0 + i / 60)
        off.append(abs(math.degrees(me.yaw_rad) + 90))
    assert statistics.mean(off) <= most and (most == 0.0) == (max(off) < 1e-6)


def test_rolled_skills_vary_around_the_level():
    dice = random.Random(1)
    rolled = [roll({"level": 0.5, "spread": 0.2}, dice) for _ in range(400)]
    aims = [s.aim for s in rolled]
    assert statistics.mean(aims) == pytest.approx(0.5, abs=0.04) and statistics.stdev(aims) > 0.15
    assert all(0.0 <= v < 1.0 for s in rolled for v in (s.wits, s.aim, s.eyes))
    assert any(abs(s.aim - s.wits) > 0.2 for s in rolled)  # not everyone is an all-rounder
    assert roll({}) == PERFECT


def test_teams_can_have_their_own_level_and_commanders_know_only_their_own(make_server, run_ticks):
    server = make_server(bots=3)
    server.cfg["server"]["bot"]["skill"] = {"red": {"level": 0.95, "spread": 0.01}, "blue": {"level": 0.1, "spread": 0.01}}
    run_ticks(server, 0.2)
    by_team = {t: [server.bot_brains[p.pid].skill.aim for p in server.gs.players.values() if p.team == t] for t in (0, 1)}
    assert min(by_team[TEAM_RED]) > 0.85 and max(by_team[TEAM_BLUE]) < 0.2
    s = server.commander_desk.situation(TEAM_RED, server.start_time)
    assert sorted(m.skill.aim for m in s.mates) == sorted(by_team[TEAM_RED])
    assert not any(hasattr(e, "skill") for e in s.enemies)


def test_bots_for_children_are_worse_than_beginners():
    zero, child = BotSkill(0.0, 0.0, 0.0), BotSkill(-1.0, -1.0, -1.0)
    assert child.reaction > 1.5 * zero.reaction and child.aim_error > 1.5 * zero.aim_error
    assert 0.0 < child.turning < zero.turning and 0.0 < child.view < zero.view
    times = [0.1 * i for i in range(240)]
    assert all(zero.shoots(t) for t in times) and 0.2 < sum(child.shoots(t) for t in times) / len(times) < 0.4
    assert child.known() == zero and GOOD.known() is GOOD
    dice = random.Random(1)
    low = [roll({"level": -0.6, "spread": 0.1}, dice) for _ in range(200)]
    assert -0.75 < sum(s.aim for s in low) / 200 < -0.45 and min(s.aim for s in low) >= -1.0
    assert min(roll({"level": 0.1, "spread": 0.3}, dice).aim for _ in range(200)) == 0.0  # as ever
