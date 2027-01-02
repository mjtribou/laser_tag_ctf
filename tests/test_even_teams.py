import json
import random
import statistics
from pathlib import Path

import pytest

from game.bot_skill import BotSkill
from game.constants import TEAM_BLUE, TEAM_RED
from game.even_teams import deal, evener_without, gap, rating
from game.ladder.host import settings
from game.ladder.levels import levels
from training.match import Setup, config

ROOT = Path(__file__).resolve().parents[1]
SKILL = {"level": 0.6, "spread": 0.2, "even": True}
TEAMS = (TEAM_RED, TEAM_BLUE)


def _ratings(server):
    return [list(server._robot_ratings(team).values()) for team in TEAMS]


@pytest.fixture
def even_server(make_server, run_ticks):
    random.seed(3)
    server = make_server(bots=5)
    server.cfg["server"]["bot"]["skill"] = dict(SKILL)
    run_ticks(server, 0.05)
    return server


def test_teams_are_even_but_robots_still_differ():
    dice, apart, all_ = random.Random(5), [], []
    for _ in range(60):
        dealt = deal(SKILL, {t: [] for t in TEAMS}, {t: 5 for t in TEAMS}, dice)
        red, blue = ([rating(s) for s in dealt[t]] for t in TEAMS)
        assert len(red) == len(blue) == 5
        apart.append(gap(red, blue))
        all_ += [s.aim for t in TEAMS for s in dealt[t]]
    assert statistics.mean(apart) < 15 and max(apart) < 60  # by luck alone it would be about 100 on average
    assert statistics.mean(all_) == pytest.approx(0.6, abs=0.04) and statistics.stdev(all_) > 0.15


def test_a_newcomer_makes_up_for_what_a_team_lacks():
    poor, good = (rating(BotSkill(v, v, v)) for v in (0.3, 0.6))
    dealt = deal(SKILL, {TEAM_RED: [good] * 4, TEAM_BLUE: [good] * 4 + [poor]}, {TEAM_RED: 1, TEAM_BLUE: 0}, random.Random(2))
    assert rating(dealt[TEAM_RED][0]) < good and dealt[TEAM_BLUE] == []
    assert gap([], [good]) == 0.0
    apart = evener_without({1: good, 2: poor, 3: good}, [good, good])
    assert min(apart, key=apart.get) == 2


def test_teams_stay_even_when_people_come_and_go(even_server, run_ticks):
    server = even_server
    apart = [gap(*_ratings(server))]
    for _ in range(12):
        person = server.add_player("H")
        run_ticks(server, 0.05)
        red, blue = _ratings(server)
        assert sorted((len(red), len(blue))) == [4, 5]
        apart.append(gap(red, blue))
        server.remove_player(person)
        run_ticks(server, 0.05)
        red, blue = _ratings(server)
        assert len(red) == len(blue) == 5
        apart.append(gap(red, blue))
    assert statistics.mean(apart) < 40 and max(apart) < 120


def test_only_usual_servers_have_even_teams():
    assert json.loads((ROOT / "configs" / "defaults.json").read_text())["server"]["bot"]["skill"]["even"] is True
    job = {"map": "quayside", "port": 1, "people": []}
    assert not settings(job)["server"]["bot"]["skill"]  # each robot's level was chosen
    assert "even" not in config(Setup("quayside"))["server"]["bot"]["skill"]  # commanders are to meet uneven teams too


def test_the_same_dice_give_the_same_learned_commander():
    from game.commander.desk import make_commander

    def draws():
        random.seed(11)
        return make_commander("learned", rounds=True, side="attack")._dice.random(4).tolist()

    assert draws() == draws()


def test_a_server_can_have_robots_of_one_level(monkeypatch):
    import argparse
    import asyncio

    import server

    found = {}

    class Enough(Exception):
        pass

    def look(cfg, *rest, **more):
        found.update(cfg["server"]["bot"]["skill"])
        raise Enough

    monkeypatch.setattr(server, "LaserTagServer", look)
    for level in (1, 10):
        args = argparse.Namespace(config=str(Path(server.__file__).parent / "configs" / "defaults.json"), commanders=None, robot_level=level)
        with pytest.raises(Enough):
            asyncio.run(server.main_async(args))
        assert found["even"] and (found["level"], found["spread"]) == (levels()[level - 1].skill, 0.05)
        robots = [rating(s) for team in deal(found, {0: [], 1: []}, {0: 5, 1: 5}).values() for s in team]
        assert abs(sum(robots) / 10 - levels()[level - 1].rating) < 150
