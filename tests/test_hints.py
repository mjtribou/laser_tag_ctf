"""People are told what their commander would have them do, and their team knows whom they see."""
import json
import math

import pytest

from game.bot_ai import sightings
from game.commander.desk import make_commander
from game.commander.hints import SETTLED, Hint, second_opinion
from game.commander.orders import Job
from game.commander.point_ground import End, Place, flag_job, go
from game.constants import TEAM_BLUE, TEAM_RED
from training.match import Match, Setup


def _match(red="Warden", blue="Comet", seconds=60.0):
    match = Match(Setup(arena="crossroads", red=red, blue=blue, seconds=seconds, seed=3))
    with match.world():
        pid = match.server.add_player("Ann", team=TEAM_RED)
        match.server._ensure_bot_fill()
    return match, pid



@pytest.mark.parametrize("name", ["Warden", "Viper", "Drifter"])
def test_a_person_gets_hints_and_bots_keep_their_orders(name):
    match, pid = _match(red=name)
    desk, jobs, told = match.server.commander_desk, set(), []
    with match.world():
        while match.elapsed < 14.0 and not match.over:
            match.tick()
            hint = desk.adviser.tell(pid, match.clock)
            if hint is not None:
                json.dumps(hint)
                jobs.add(hint["job"])
                told.append(hint)
                assert 0 < len(hint["text"]) <= 40 and len(hint["at"]) == 3 and all(math.isfinite(v) for v in hint["at"])
            assert pid not in desk.orders[TEAM_RED]
    assert len(told) > 100 and jobs <= {"take", "escort", "hunt", "go", "carry"}
    numbers = [h["n"] for h in told]
    assert numbers == sorted(numbers)


@pytest.mark.parametrize("name", ["Viper", "Drifter"])
def test_asking_for_a_hint_does_not_change_the_match(name):
    def play(hints):
        match, _ = _match(red=make_commander(name, 5, rounds=True), blue=make_commander("Mantis", 6, rounds=True), seconds=12.0)
        match.server.commander_desk.hints_on = hints
        with match.world():
            while not match.over:
                match.tick()
        return [(p.pid, round(p.x, 6), round(p.y, 6), p.alive) for p in match.server.gs.players.values()]

    assert play(True) == play(False)


def test_no_hints_for_the_fallen_or_without_a_commander():
    match, pid = _match()
    with match.world():
        for _ in range(300):
            match.tick()
        tell = match.server.commander_desk.adviser.tell
        assert tell(pid, match.clock) is not None and tell(999, match.clock) is None
        match.server.game_mode.phase = "over"
        assert tell(pid, match.clock) is None
    match, pid = _match(red="none")
    with match.world():
        for _ in range(200):
            match.tick()
        assert match.server.commander_desk.adviser.tell(pid, match.clock) is None


def test_a_hint_only_changes_when_the_commander_means_it():
    hint, a, b = Hint(), flag_job(Job.TAKE, End.A), go(Place["CENTRE"])
    hint.consider(a, "", 1, 0.0)
    first = hint.number
    hint.consider(b, "", 1, 2.0)
    hint.consider(a, "", 1, 4.0)
    hint.consider(b, "", 1, 6.0)
    assert hint.number == first and hint.order is a
    hint.consider(b, "", 1, 8.0)
    assert hint.number > first and hint.order is b  # twice in a row
    hint.consider(a, "", 2, 8.5)
    assert hint.order is a and 8.5 - 8.0 < SETTLED  # a flag changed hands


def test_a_second_opinion_leaves_the_commander_as_it_was():
    commander = make_commander("Viper", 5, rounds=True)
    twin = second_opinion(commander)
    assert twin.weights is commander.weights and twin._dice is not commander._dice
    assert twin._dice.random() == commander._dice.random()


def test_a_team_knows_whom_a_person_sees_but_not_through_walls_or_behind():
    match, pid = _match(red="none", blue="none")
    server = match.server
    with match.world():
        for _ in range(5):
            match.tick()
        foe = next(p for p in server.gs.players.values() if p.team == TEAM_BLUE)
        me = server.gs.players[pid]
        eyes = server.lookouts[pid]
        ahead = me.yaw_rad + math.pi / 2
        everyone = [foe]
        for sign, seen in ((1, True), (-1, False)):
            sightings(TEAM_RED).pop(foe.pid, None)
            foe.x, foe.y, foe.z = me.x + sign * 4.0 * math.cos(ahead), me.y + sign * 4.0 * math.sin(ahead), me.z
            eyes._clear = lambda a, b: True
            eyes.look(me, everyone, 100.0)
            assert foe.pid not in sightings(TEAM_RED)  # a glimpse is not enough
            eyes.look(me, everyone, 100.5)
            assert (foe.pid in sightings(TEAM_RED)) is seen
        sightings(TEAM_RED).pop(foe.pid, None)
        foe.x, foe.y = me.x + 4.0 * math.cos(ahead), me.y + 4.0 * math.sin(ahead)
        eyes._clear = lambda a, b: False
        eyes.look(me, everyone, 101.0)
        eyes.look(me, everyone, 102.0)
        assert foe.pid not in sightings(TEAM_RED)


@pytest.mark.parametrize("name", ["Warden", "Viper", "Drifter", "Comet", "Phalanx"])
@pytest.mark.parametrize("arena", ["wormhole", "bearpit", "homestretch", "undertow"])
def test_those_who_watch_see_what_everyone_is_to_do(name, arena):
    match = Match(Setup(arena=arena, red=name, blue="Mirage", seconds=30.0, seed=4))
    server, told, moves = match.server, [], {}
    with match.world():
        ann = server.add_player("Ann", team=TEAM_RED)
        server._ensure_bot_fill()
        everyone = server.gs.players
        while match.elapsed < 14.0 and not match.over:
            match.tick()
            both = json.loads(json.dumps(server._hints_for(None, match.clock)))["hints"]
            for pid, hint in both.items():
                who = everyone[int(pid)]
                assert who.alive and 0 < len(hint["text"]) <= 40 and all(math.isfinite(v) for v in hint["at"])
                told.append(pid)
                moves.setdefault(pid, []).append(hint["n"])
            mine = server._hints_for(ann, match.clock)
            if everyone[ann].alive:
                assert list(mine) == ["hint"]  # nothing about the others while you play
                assert mine["hint"] is None or both[str(ann)]["text"] == mine["hint"]["text"]
            else:
                assert mine["hint"] is None and all(everyone[p].team == TEAM_RED and p != ann for p in mine["hints"])
    assert len(set(told)) >= 9 and all(n == sorted(n) for n in moves.values())
    assert all(len(set(n)) < 0.2 * len(n) for n in moves.values()), "a hint keeps its number while it says the same"


def test_those_who_are_out_only_hear_about_their_own_team():
    match, pid = _match(red="Viper", blue="Mantis")
    server = match.server
    with match.world():
        for _ in range(300):
            match.tick()
        server.gs.players[pid].alive = False
        told = server._hints_for(pid, match.clock)
        assert told["hint"] is None and len(told["hints"]) >= 2
        assert {server.gs.players[p].team for p in told["hints"]} == {TEAM_RED}
        server.match_over = True
        assert server._hints_for(pid, match.clock + 1.0)["hints"] == {}


def test_nothing_to_tell_without_commanders_or_points():
    match, pid = _match(red="none", blue="none")
    with match.world():
        for _ in range(30):
            match.tick()
        assert match.server._hints_for(None, match.clock) == {"hints": {}}
        assert match.server.build_snapshot()["commanders"] == {TEAM_RED: None, TEAM_BLUE: None}
    match, pid = _match(red="Viper", blue="Comet")
    with match.world():
        assert match.server.build_snapshot()["commanders"] == {TEAM_RED: "Viper", TEAM_BLUE: "Comet"}
