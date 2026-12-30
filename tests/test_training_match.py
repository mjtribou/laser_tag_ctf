"""Headless matches: quick, repeatable, and playable one decision at a time."""
import random
import time
from dataclasses import replace

from game.commander.orders import Job, Order
from game.commander.scripted import PERSONALITIES, ScriptedCommander
from game.constants import TEAM_BLUE, TEAM_RED
from training.match import CommanderEnv, Match, Setup, play

QUICK = Setup("trench", "Hammer", "Blitz", seed=5, seconds=25)


def test_the_same_setup_gives_the_same_match_whatever_came_before():
    first = play(QUICK)
    play(Setup("pinball", seed=2, seconds=5))
    random.random()
    assert play(QUICK) == first and sum(first.tags) > 0
    assert play(replace(QUICK, seed=6)).events != first.events


def test_a_match_leaves_the_clock_and_the_dice_alone():
    clock = time.time
    random.seed(3)
    expected = random.random()
    random.seed(3)
    play(replace(QUICK, seconds=1))
    assert time.time is clock and random.random() == expected


def test_the_result_adds_up():
    match = Match(replace(QUICK, seconds=40, to_win=1))
    r = match.run()
    for team in (TEAM_RED, TEAM_BLUE):
        assert sum(e[1:] == ("tag", team) for e in r.events) == r.tags[team]
        assert sum(e[1:] == ("capture", team) for e in r.events) == r.captures[team]
    assert r.score(TEAM_RED) + r.score(TEAM_BLUE) == 1
    assert match.server.match_over == (max(r.captures) == 1)
    assert not match.server.bot_debug


def test_stepping_through_a_match_is_the_same_as_playing_it():
    red = ScriptedCommander(PERSONALITIES["Hammer"], seed=1)
    whole = Match(replace(QUICK, red=ScriptedCommander(PERSONALITIES["Hammer"], seed=1)))
    whole.run()
    env = CommanderEnv(TEAM_RED)
    situation, over, steps = env.reset(QUICK), False, 0
    red.reset()
    while not over:
        situation, over = env.step(red.decide(situation))
        steps += 1
    assert env.match.result.events == whole.result.events and steps >= 12


def test_orders_from_outside_are_followed():
    env = CommanderEnv(TEAM_BLUE)
    situation = env.reset(QUICK)
    assert situation.team == TEAM_BLUE and len(situation.bots) == 5
    situation, _ = env.step({m.pid: Order(Job.HUNT) for m in situation.bots})
    assert {m.order for m in situation.mates} == {Order(Job.HUNT)}


def test_any_match_can_be_watched_again():
    from tools.bot_replay import record

    replay, result = record(setup=QUICK), play(QUICK)
    tags = [round(t / replay["fps"], 1) for t, kind, who, *_ in replay["events"] if kind == "tag" and who]
    assert len(tags) == sum(result.tags)
