import math
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.bot_ai import AStarBotBrain, BotDecision
from game.constants import TEAM_RED, TEAM_BLUE
from game.surface_nav import Step


def _make_map(blocks):
    return SimpleNamespace(
        blocks=list(blocks),
        red_base=(-10.0, 0.0, 0.0),
        blue_base=(10.0, 0.0, 0.0),
        neutral_flag_stand=(0.0, 0.0, 0.0),
        bounds=(30.0, 30.0),
        cube_size=1.0,
        agent_radius=0.5,
        nav_nodes=[],
        nav_links=[],
    )


def _make_entities():
    me = SimpleNamespace(
        pid=1,
        team=TEAM_RED,
        x=-5.0,
        y=0.0,
        z=0.9,
        yaw_rad=0.0,
        pitch_rad=0.0,
        alive=True,
        carrying_flag=None,
    )
    enemy = SimpleNamespace(
        pid=2,
        team=TEAM_BLUE,
        x=5.0,
        y=0.0,
        z=0.9,
        yaw_rad=0.0,
        pitch_rad=0.0,
        alive=True,
    )
    gs = SimpleNamespace(players={1: me, 2: enemy}, flags={})
    return me, enemy, gs


def test_has_line_of_sight_blocks_wall():
    wall = SimpleNamespace(pos=(0.0, 0.0, 1.5), size=(1.0, 6.0, 3.0))
    mapdata = _make_map([wall])

    brain = AStarBotBrain(TEAM_RED, base_pos=(-10.0, 0.0, 0.0), enemy_base=(10.0, 0.0, 0.0))
    me, enemy, _ = _make_entities()

    assert brain._has_line_of_sight(me, enemy, mapdata) is False


def test_decide_fire_requires_clear_sight():
    wall = SimpleNamespace(pos=(0.0, 0.0, 1.5), size=(1.0, 6.0, 3.0))
    map_blocked = _make_map([wall])
    map_clear = _make_map([])

    brain_blocked = AStarBotBrain(TEAM_RED, base_pos=(-10.0, 0.0, 0.0), enemy_base=(10.0, 0.0, 0.0))
    me_blocked, enemy_blocked, gs_blocked = _make_entities()

    brain_blocked._evaluate_behaviors = lambda ctx: BotDecision("hold", 0.0, (ctx.me.x, ctx.me.y, ctx.me.z))

    inputs_blocked = brain_blocked.decide(me_blocked, gs_blocked, map_blocked)
    assert inputs_blocked["fire"] is False

    brain_clear = AStarBotBrain(TEAM_RED, base_pos=(-10.0, 0.0, 0.0), enemy_base=(10.0, 0.0, 0.0))
    me_clear, enemy_clear, gs_clear = _make_entities()

    brain_clear._evaluate_behaviors = lambda ctx: BotDecision("hold", 0.0, (ctx.me.x, ctx.me.y, ctx.me.z))

    me_clear.yaw_rad = -math.pi / 2  # already facing the enemy
    inputs_clear = brain_clear.decide(me_clear, gs_clear, map_clear)
    assert inputs_clear["fire"] is True


@pytest.mark.parametrize("ticks_a_think", [1, 6])
def test_bots_turn_at_their_real_speed_and_fire_once_on_target(monkeypatch, ticks_a_think):
    clock = [1000.0]
    monkeypatch.setattr("game.bot_ai.time.time", lambda: clock[0])
    brain = AStarBotBrain(TEAM_RED, (-10.0, 0.0, 0.0), (10.0, 0.0, 0.0), engaged_turn_rate_deg=420.0, fov_deg=(360, 180))
    brain._evaluate_behaviors = lambda ctx: BotDecision("hold", 0.0, (ctx.me.x, ctx.me.y, ctx.me.z))
    me, enemy, gs = _make_entities()
    mapdata = _make_map([])
    me.yaw_rad = math.pi / 2  # facing directly away
    brain._turned_at = clock[0]
    for tick in range(60):
        inputs = brain.steer(me) if tick % ticks_a_think else brain.decide(me, gs, mapdata)
        off = abs((math.degrees(me.yaw_rad) + 90 + 180) % 360 - 180)
        assert inputs["yaw"] == pytest.approx(math.degrees(me.yaw_rad))
        assert inputs["fire"] == (off < 3.0)
        if inputs["fire"]:
            break
        clock[0] += 1 / 60
    assert tick / 60 == pytest.approx(180 / 420, abs=0.04)


def test_a_bot_that_has_not_turned_for_long_does_not_snap_round(monkeypatch):
    monkeypatch.setattr("game.bot_ai.time.time", lambda: 1000.0)
    brain = AStarBotBrain(TEAM_RED, (-10.0, 0.0, 0.0), (10.0, 0.0, 0.0), engaged_turn_rate_deg=420.0, fov_deg=(360, 180))
    me, enemy, gs = _make_entities()
    me.yaw_rad = math.pi / 2
    brain.decide(me, gs, _make_map([]))
    assert abs(math.degrees(me.yaw_rad) - 90) <= 42.1


def test_decide_strafes_when_aiming_off_path():
    mapdata = _make_map([])

    brain = AStarBotBrain(TEAM_RED, base_pos=(0.0, 0.0, 0.0), enemy_base=(0.0, 20.0, 0.0))
    me, enemy, gs = _make_entities()
    me.x = 0.0
    me.yaw_rad = -math.pi / 2
    enemy.x = 10.0
    enemy.y = 0.0

    target_pos = (0.0, 20.0, 0.0)

    brain._evaluate_behaviors = lambda ctx: BotDecision("advance", 0.0, target_pos)

    inputs = brain.decide(me, gs, mapdata)

    assert inputs["fire"] is True
    assert inputs["yaw"] < 0.0  # Looking toward enemy on +X axis
    assert inputs["mz"] == pytest.approx(0.0, abs=1e-6)
    assert inputs["mx"] < -0.5  # Strafing left to keep moving toward goal


def test_decide_keeps_yaw_on_path_when_enemy_blocked():
    wall = SimpleNamespace(pos=(0.0, 0.0, 1.5), size=(1.0, 6.0, 3.0))
    mapdata = _make_map([wall])

    brain = AStarBotBrain(TEAM_RED, base_pos=(0.0, 0.0, 0.0), enemy_base=(0.0, 20.0, 0.0))
    me, enemy, gs = _make_entities()
    enemy.x = 10.0
    enemy.y = 0.0

    target_pos = (0.0, 20.0, 0.0)

    brain._evaluate_behaviors = lambda ctx: BotDecision("advance", 0.0, target_pos)

    inputs = brain.decide(me, gs, mapdata)

    assert inputs["fire"] is False
    expected_yaw = math.degrees(math.atan2(-(target_pos[0] - me.x), target_pos[1] - me.y))
    enemy_yaw = math.degrees(math.atan2(-(enemy.x - me.x), enemy.y - me.y))
    assert abs(inputs["yaw"] - expected_yaw) < abs(inputs["yaw"] - enemy_yaw)
    assert inputs["yaw"] > enemy_yaw + 30.0  # avoid tracking enemy through wall
    assert inputs["mz"] > 0.5  # continue moving toward goal


def test_debug_payload_includes_path_nodes():
    brain = AStarBotBrain(TEAM_RED, base_pos=(0.0, 0.0, 0.0), enemy_base=(10.0, 0.0, 0.0))
    brain.mover.steps = [Step((float(i), 0.0, 0.0), "walk") for i in range(8)]
    brain.mover.index = 2
    brain.last_decision = BotDecision("test", 1.0, (10.0, 0.0, 0.0))
    me = SimpleNamespace(pid=1, team=TEAM_RED, x=0.0, y=0.0, z=0.0, carrying_flag=None)

    payload = brain.debug_payload(me, now=0.0)

    assert "path_nodes" in payload
    assert payload["path_nodes"] == [[float(i), 0.0] for i in range(2, 8)]
