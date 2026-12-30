"""Why commanders give their orders."""
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, "tools")
import bot_replay
from game.commander.desk import make_commander
from game.commander.orders import Job
from game.commander.plans import LAYOUT
from game.commander.point_ground import End, Place, flag_job, go
from game.commander.policy import command, learned, load
from game.commander.situation import FlagState
from training.insight import AIMS, CHOICES, FLAGS, GROUPS, LOSSES, SEEN, Insight, aims, apart, choice_of, facts, wishes, without, words
from training.match import Match, Setup
from training.upgrade import upgrade


def _decisions(red, seconds=30.0):
    seen = []
    match = Match(Setup("crossroads", red, "Comet", 3, seconds, 5))
    match.server.commander_desk.watchers.append(lambda s, c, o: seen.append((s, c, o)) if s.team == 0 else None)
    match.run()
    return seen


@pytest.fixture(scope="module")
def viper():
    return _decisions(make_commander("Viper", 5, rounds=True))


def test_wishes_are_what_the_commander_really_does(viper):
    s, c, _ = next(d for d in viper[3:] if any(m.alive for m in d[0].bots))
    c.decide(s)  # it keeps to one team plan from here on
    told, _ = wishes(c, s)
    assert all(w.shape == (CHOICES,) and w.sum() == pytest.approx(1.0, abs=1e-4) for w in told.values())
    counts = {pid: np.zeros(CHOICES) for pid in told}
    for _ in range(1500):
        for pid, order in c.decide(s).items():
            counts[pid][choice_of(order)] += 1 / 1500
    assert apart(told, counts) < 0.07


def test_asking_does_not_change_the_match():
    def play(ask):
        match = Match(Setup("crossroads", make_commander("Viper", 5, rounds=True), "Comet", 3, 20.0, 5))
        if ask:
            mind = Insight()
            match.server.commander_desk.watchers.append(lambda s, c, o: mind.follow(s, c, o, {}) if s.team == 0 else None)
        match.run()
        return [(p.pid, round(p.x, 6), round(p.y, 6)) for p in match.server.gs.players.values()]

    assert play(True) == play(False)


def test_one_thing_can_be_put_back(viper):
    s = viper[2][0]
    lost = replace(s, mates=(replace(s.mates[0], alive=False), *s.mates[1:]), flag=FlagState.THEIRS, flags=((FlagState.THEIRS, s.flags[0][1]), s.flags[1]))
    assert without(lost, s, LOSSES).mates[0].alive and without(lost, s, LOSSES).flag is FlagState.THEIRS
    assert without(lost, s, FLAGS).flags == s.flags and not without(lost, s, FLAGS).mates[0].alive
    assert all(without(s, s, g) == s for g in GROUPS)
    said = facts(lost, s, {s.mates[0].pid: "BotR1"})
    assert [(f.group, f.text) for f in said] == [(FLAGS, "they have flag A"), (LOSSES, f"we lost R1, {sum(m.alive for m in lost.mates)} left")]
    assert facts(s, s, {}) == []


def test_enemies_are_news_once(viper):
    s = viper[2][0]
    unseen = replace(s, enemies=tuple(replace(e, spot=None, seen_ago=99.0) for e in s.enemies))
    seen = replace(s, enemies=(replace(s.enemies[0], spot=s.ground.points[End.B], seen_ago=0.1), *unseen.enemies[1:]))
    assert [(f.group, f.text) for f in facts(seen, unseen, {})] == [(SEEN, "an enemy seen near B")]
    assert facts(seen, seen, {}) == []


@pytest.mark.parametrize("name", ["Viper", "Warden", "planner"])
def test_every_kind_of_commander_can_be_followed(name):
    who = name
    if name == "Viper":
        who = make_commander(name, 5, rounds=True)
    if name == "planner":
        who = command("Planner", upgrade(load(learned(True)["Mantis"])[0], to=LAYOUT), LAYOUT.version, 5)
    mind, done = Insight(), []
    for s, c, orders in _decisions(who, 24.0):
        done.append(mind.follow(s, c, orders, {}))
    assert done[0].fresh and not done[0].facts and len(done) > 8
    asked = [d for d in done if d.weights]
    assert bool(asked) is (name != "Warden")
    assert all(set(d.weights) == set(GROUPS) and all(0.0 <= w <= 1.0 for w in d.weights.values()) for d in asked)
    assert all(d.aims.shape == (len(AIMS),) and d.aims.sum() == pytest.approx(1.0, abs=1e-3) for d in asked)


def test_orders_in_words():
    assert words(flag_job(Job.TAKE, End.A)) == "take flag A" and words(flag_job(Job.TAKE, End.B), ours=True) == "bring it to B"
    assert all(words(go(p)) for p in Place) and words(go(Place["POINT_BACK_B"])) == "guard B from behind"
    assert aims({1: np.eye(CHOICES)[choice_of(go(Place["POINT_BACK_B"]))]})[AIMS.index("guard a point")] == 1.0


def test_replays_tell_what_was_ordered():
    replay = bot_replay.record("crossroads", seconds=45, seed=2, red="Viper", blue="Warden")
    red, blue = replay["commanders"][0], replay["commanders"][1]
    assert red["version"] == load(learned(True)["Viper"])[1]["version"] and blue["version"] == 0 and len(red["decisions"]) > 8
    assert red["decisions"][0]["fresh"] and red["about"]
    whys = [d["why"] for told in (red, blue) for d in told["decisions"]]
    assert [] in whys and {w for why in whys for w in why} & {"out", "enemy"}
    for told in (red, blue):
        frames = [d["f"] for d in told["decisions"]]
        assert frames == sorted(frames) and frames[-1] <= replay["frames"]
        for d in told["decisions"]:
            assert set(d["changed"]) <= set(d["orders"]) and all(len(o) == 6 for o in d["orders"].values())
    assert any("weights" in d for d in red["decisions"]) and not any("weights" in d for d in blue["decisions"])


def test_triggers_are_summed_up():
    from training.triggers import summary

    def row(match, kind, weight):
        return {"who": "Viper", "match": match, "bots": 5, "changed": 1, "weights": dict.fromkeys(GROUPS, 0.1), "facts": [(kind, weight, [0.5, 0.5, 0, 0, 0, 0, 0], [0.1, 0.9, 0, 0, 0, 0, 0])] if kind else []}

    rows = [row(m, "an enemy is out", 0.4) for m in range(40)] + [row(m, "time is short", 0.9) for m in range(3)] + [row(m, None, 0) for m in range(40)]
    told = summary(rows)["Viper"]
    assert [e["kind"] for e in told["events"]] == ["an enemy is out"]  # the other was too rare
    assert told["events"][0]["weight"] == pytest.approx(0.4) and told["events"][0]["shift"][0][1:] in ([0.5, 0.1], [0.5, 0.9])
    assert told["calm"] == pytest.approx(0.2)
