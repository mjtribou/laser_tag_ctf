"""Short exercises that rounds can begin with, for commanders to learn where to stand."""
import json
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from game.constants import TEAM_BLUE, TEAM_RED
from training import drills, journal
from training.league import League, Plan
from training.learn import Recipe
from training.match import Match, Setup
from training.plan import KINDS, setup
from training.rollout import Game, Player, play


def _setup(arena="crossroads", **more):
    return Setup(arena, **{"red": "Comet", "blue": "Warden", "seed": 6, "seconds": 60.0, "per_team": 5, "to_win": drills.TO_WIN, "pauses": False, "drill": "point", **more})


def _in_places(match):
    """Check that a round begins as it should, and return how many each team has."""
    server, ground = match.server, match.server.commander_desk.ground
    (key, flag), = [(k, f) for k, f in server.gs.flags.items() if f.carried_by is not None]
    carrier, end = server.gs.players[flag.carried_by], list(server.gs.flags).index(key)
    assert carrier.team == drills.attackers(match) and carrier.carrying_flag == key and carrier.alive
    alive = {t: [p for p in server.gs.players.values() if p.team == t and p.alive] for t in (TEAM_RED, TEAM_BLUE)}
    spots = ground.spots
    if ground.flags_at_home:
        assert end == carrier.team, "it is their own flag"
        end = int(alive[1 - carrier.team][0].y < 0.0)  # they bring it to either point
    point = spots.nearest(ground.points[end])
    for p in alive[1 - carrier.team]:
        x = p.x if p.team == TEAM_RED else -p.x
        assert spots.walk[point, spots.nearest((x, p.y, p.z - drills.STAND))] <= drills.AROUND
        assert math.dist((p.x, p.y), (flag.x, flag.y)) > 8.0
    everyone = alive[TEAM_RED] + alive[TEAM_BLUE]
    assert all(math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) > 0.9 for i, a in enumerate(everyone) for b in everyone[i + 1:])
    assert all(2 <= len(a) <= 5 for a in alive.values())
    return len(alive[TEAM_RED]), len(alive[TEAM_BLUE])


@pytest.mark.parametrize("arena", KINDS["plans"].arenas)
def test_a_drill_begins_with_a_flag_on_its_way_and_the_others_near_the_point(arena):
    match = Match(_setup(arena))
    mode, seen, sizes = match.server.game_mode, 0, []
    attacking = []
    with match.world():
        while not match.over:
            if mode.round != seen:
                seen = mode.round
                sizes.append(_in_places(match))
                attacking.append(drills.attackers(match))
            match.tick()
            if mode.phase == "live":
                assert mode.ends_at - match.clock <= drills.SECONDS + 0.1
    assert len(sizes) >= 2 and len(set(attacking[:2])) == 2, "the teams take turns"
    assert sum(match.result.captures) <= seen


def test_the_same_drill_is_the_same_again_and_others_are_not():
    def told(seed):
        r = play(Game(_setup(seed=seed, red=None, blue=None), Player("Comet"), Player("Warden"))).result
        return r.events, r.captures

    assert told(6) == told(6) != told(7)


def test_how_a_round_begins_is_no_credit_to_the_last_orders_of_the_one_before():
    played = play(Game(_setup(red=None, blue=None), Player("Gambit"), Player("Vulture"), keep=(TEAM_RED, TEAM_BLUE)))
    for team, trace in played.traces.items():
        first = [i for i in range(len(trace.rounds)) if i == 0 or trace.rounds[i] != trace.rounds[i - 1]]
        assert len(first) >= 3
        won = 0
        for a, b in zip(first, [*first[1:], len(trace.rounds)]):
            # Attackers begin with a flag, which is worth something already; the rest is what they win or lose
            total = float(trace.rewards[a:b].sum())
            assert min(abs(total - x) for x in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)) < 0.5 and abs(total) < 1.75
            won += (total > 0.45) - (total < -0.55)
        ours, theirs = played.result.captures[:: 1 if team == TEAM_RED else -1]
        assert abs(won - (ours - theirs)) <= 2


def test_drills_are_a_share_of_matches_and_are_not_counted_as_whole_ones():
    dice = random.Random(3)
    made = [setup(dice, kind="plans", arenas=("bearpit", "wormhole"), drills=0.4) for _ in range(300)]
    assert {s.arena for s in made} == {"bearpit", "wormhole"}
    assert 0.3 < sum(bool(s.drill) for s in made) / 300 < 0.5
    assert all((s.to_win == drills.TO_WIN) == bool(s.drill) for s in made)
    assert setup(random.Random(5), kind="plans") == setup(random.Random(5), kind="plans", drills=0.0)
    game = Game(_setup(seconds=8.0, red="random", blue="random"), Player("Comet"), Player("Warden"))
    entry = json.loads(json.dumps(journal.match_entry(play(game))))
    assert journal.game_of(entry) == game and journal.whole([entry, {**entry, "drill": ""}]) == [{**entry, "drill": ""}]


def test_there_are_no_drills_without_capture_points():
    with pytest.raises(ValueError):
        Match(Setup("trench", "Hammer", "Blitz", drill="point"))
    with pytest.raises(ValueError):
        Match(_setup(drill="something"))


# ---------- From other matches ----------
@pytest.fixture(scope="module")
def moments():
    """What a whole match has to offer."""
    return play(Game(Setup("wormhole", seed=8, seconds=100.0, per_team=5, to_win=9, pauses=False), Player("Convoy"), Player("Comet"))).moments


def test_moments_are_from_shortly_before_the_first_robot_goes_out(moments):
    assert len(moments) >= 2
    for m in moments:
        assert drills.size_of(m) == ("wormhole", 5) and all(r[5] > 0 for r in m["robots"]) and 0 < m["left"] < 100
        assert json.loads(json.dumps(m)) == m
    # Noting them down does not change the match.
    setup = Setup("wormhole", "Convoy", "Comet", seed=8, seconds=30.0, per_team=5, to_win=9, pauses=False)
    plain = Match(setup).run().events
    watched = Match(setup)  # only now, as what teams know of enemies is cleared for a new match
    assert plain == watched.run(drills.Watcher(watched).look).events


def test_a_round_goes_on_from_a_moment(moments):
    # Mostly nobody has been seen yet and the flags are on their stands, so make up for that in one of them
    m = moments[0]
    x, y, z = m["robots"][2][1:4]
    moments = [{**m, "seen": [[[7, 3.0, 4.0, 0.95, 1.5]], [[1, -3.0, 4.0, 0.95, 0.5]]], "flags": [[x, y, z, 2], m["flags"][1]]}, *moments[1:]]
    match = Match(_setup("wormhole", drill="real", moments=tuple(moments)))
    server = match.server
    with match.world():
        for number in (0, 1):
            before, after = moments[number % len(moments)], drills.note(match)
            for team in (TEAM_RED, TEAM_BLUE):  # the same places, though others may stand there
                was, now = (sorted([*r[1:4], *r[5:8]] for r in m["robots"] if r[0] == team) for m in (before, after))
                assert all(a == pytest.approx(b, abs=0.02) for a, b in zip(was, now))
                was, now = (sorted(s[1:] for s in m["seen"][team]) for m in (before, after))
                assert len(was) == len(now) and all(a == pytest.approx(b, abs=0.11) for a, b in zip(was, now))
            assert [(f[3] >= 0, f[3] == -2) for f in after["flags"]] == [(f[3] >= 0, f[3] == -2) for f in before["flags"]]
            while server.game_mode.round == number + 1:
                match.tick()
                if server.game_mode.phase == "live":
                    assert server.game_mode.ends_at - match.clock <= before["left"] + 0.1


def test_each_team_keeps_its_own_flag_when_a_moment_is_turned_round():
    match = Match(_setup("homestretch"))
    with match.world():
        while match.server.game_mode.phase != "live":
            match.tick()
        m = drills.note(match)
    t = drills.turned(m)
    assert m["home"] and {f[3] for f in m["flags"]} != {-2} and drills.turned(t) == m
    for moment in (m, t):  # whoever has a flag has their own, and the other is on the side where it belongs
        for team, (x, _, _, who) in enumerate(moment["flags"]):
            assert moment["robots"][who][0] == team if who >= 0 else (x > 0) == bool(team)


def test_a_moment_can_be_turned_round(moments):
    for m in moments:
        t = drills.turned(m)
        assert drills.turned(t) == m and drills.size_of(t) == drills.size_of(m) and [r[0] for r in t["robots"]] == [r[0] for r in m["robots"]]
        for a, b in zip(m["flags"], t["flags"]):
            assert (a[3] < 0 and a[3] == b[3]) or m["robots"][a[3]][0] == 1 - t["robots"][b[3]][0]
        for team in (0, 1):
            assert all(m["robots"][s[0]][0] == 1 - team for s in m["seen"][team]) and all(t["robots"][s[0]][0] == 1 - team for s in t["seen"][team])


def test_a_league_drills_with_moments_of_its_own(tmp_path, moments):
    league = League(tmp_path, Plan(matches=60, drills=0.5, arenas=("wormhole", "bearpit")), Recipe(), kind="plans")
    league.begin(None)
    assert not any(g.setup.drill for g in league.draw()), "there is nothing to begin from yet"
    league.moments.add([m for m in moments for _ in range(30)])
    games = league.draw()
    drilled = [g for g in games if g.setup.drill]
    assert drilled and all(g.setup.arena == "wormhole" and g.setup.per_team == 5 and len(g.setup.moments) == drills.EACH for g in drilled)
    league.save()
    assert len(League(tmp_path, Plan(), Recipe(), kind="plans").moments.all()) == len(league.moments.all())
    entry = json.loads(json.dumps(journal.match_entry(play(replace(drilled[0], setup=replace(drilled[0].setup, seconds=6.0))))))
    assert journal.game_of(entry).setup.moments == drilled[0].setup.moments


# ---------- Where one team attacks ----------
@pytest.fixture(scope="module")
def late():
    """What whole matches of attackers and defenders have to offer."""
    return [m for seed in (3, 4, 5) for m in play(Game(Setup("quayside", seed=seed, seconds=150.0, per_team=5, to_win=9, pauses=False), Player("Convoy"), Player("Warden"))).moments]


def test_attackers_practise_when_the_flag_is_lost_or_time_runs_out(late):
    lost = [m for m in late if m["flags"][0][3] == -1]
    assert lost
    for m in late:
        assert m["sides"] and {r[0] for r in m["robots"] if r[5] > 0} == {TEAM_RED, TEAM_BLUE} and 0 < m["left"] < 75
        assert json.loads(json.dumps(m)) == m
    some = drills.Collection()
    some.add(late * 20)
    drawn = some.draw(random.Random(1), "quayside", 5)
    assert len(drawn) == drills.EACH and all(m in late for m in drawn)  # never turned round


def test_moments_are_noted_once_a_round_when_time_runs_out(monkeypatch):
    monkeypatch.setattr(drills, "LATE", (68.0, 72.0))  # or it would take many rounds until one lasts that long
    match = Match(Setup("quayside", "Convoy", "Warden", seed=3, seconds=60.0, per_team=5, to_win=9, pauses=False))
    watcher = drills.LateWatcher(match)
    match.run(watcher.look)
    late = [m for m in watcher.moments if m["left"] >= 67.9]
    assert 1 <= len(late) <= match.server.game_mode.round and all(m["left"] <= 72.0 for m in late)


def test_a_round_goes_on_with_the_flag_on_the_floor_and_some_robots_out(late):
    m = next(m for m in late if m["flags"][0][3] == -1)
    match = Match(_setup("quayside", red="Convoy", drill="real", moments=(m,)))
    with match.world():
        after = drills.note(match)
        for team in (TEAM_RED, TEAM_BLUE):
            was, now = (sorted([*r[1:4], r[5], *r[9:]] for r in x["robots"] if r[0] == team and r[5] > 0) for x in (m, after))
            assert was == now  # places, hits, blasters and gadgets
        assert after["flags"][0][:2] == pytest.approx(m["flags"][0][:2], abs=0.05) and after["flags"][0][3] == -1
        while match.server.game_mode.phase != "live":
            match.tick()
        assert match.server.game_mode.ends_at - match.clock == pytest.approx(m["left"], abs=0.1)


def test_a_grenade_that_was_about_to_come_back_still_does(late):
    """Nobody may be told that it was due a million seconds ago: one such number spoilt all that was learned from a round."""
    m = json.loads(json.dumps(next(m for m in late if m["flags"][0][3] == -1)))
    for r in m["robots"]:
        r[7], r[8] = 0, 0.0
    match = Match(_setup("quayside", red="Convoy", drill="real", moments=(m,)))
    desk = match.server.commander_desk
    with match.world():
        assert all(0.0 <= mate.grenade <= 1.0 for team in (TEAM_RED, TEAM_BLUE) for mate in desk.situation(team, match.clock).mates)
        while match.server.game_mode.phase != "live":
            match.tick()
        match.tick()
        assert all(p.grenades == 1 for p in match.server.gs.players.values() if p.alive)


# ---------- Taking a point, and taking it back ----------
@pytest.mark.parametrize("arena", KINDS["assault"].arenas)
@pytest.mark.parametrize("drill", ["take", "retake"])
def test_one_team_has_settled_in_and_the_other_comes(arena, drill):
    match = Match(_setup(arena, red="Convoy", drill=drill, seconds=90.0, seed=11))
    server, ground, mode, seen, sizes = match.server, match.server.commander_desk.ground, match.server.game_mode, 0, []
    spots, there, coming = ground.spots, *((TEAM_BLUE, TEAM_RED) if drill == "take" else (TEAM_RED, TEAM_BLUE))
    with match.world():
        while not match.over:
            if mode.round != seen:
                seen = mode.round
                alive = {t: [p for p in server.gs.players.values() if p.team == t and p.alive] for t in (TEAM_RED, TEAM_BLUE)}
                sizes.append((len(alive[TEAM_RED]), len(alive[TEAM_BLUE])))
                flag, = server.gs.flags.values()
                assert not flag.at_base and (flag.carried_by is None or server.gs.players[flag.carried_by].team == TEAM_RED)
                near = [min(spots.walk[spots.nearest(p), spots.nearest((q.x, q.y, q.z - drills.STAND))] for p in ground.points) for q in alive[there]]
                assert sum(d <= drills.SETTLED + 2.0 for d in near) >= 0.5 * len(near)
                everyone = alive[TEAM_RED] + alive[TEAM_BLUE]
                assert all(math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) > 0.9 for i, a in enumerate(everyone) for b in everyone[i + 1:])
                assert min(math.dist((a.x, a.y), (b.x, b.y)) for a in alive[coming] for b in alive[there]) > 3.0
                assert mode.may_change_blaster(alive[there][0].pid) and all(p.grenades == 1 for p in everyone)
            match.tick()
            if mode.phase == "live":
                assert mode.ends_at - match.clock <= drills.TIMES[drill][1] + 0.1
    assert len(set(sizes)) >= 2 and any(a != b for a, b in sizes) and all(1 <= n <= 5 for s in sizes for n in s)


def test_notes_do_not_go_from_one_exercise_to_the_next():
    from game.commander.policy import learned

    notes = []
    for drill in ("take", ""):
        files = {side: str(next(iter(learned(side=side).values()))) for side in ("attack", "defend")}
        played = play(Game(_setup("terraces", red=None, blue=None, drill=drill, seconds=100.0), Player("Raider", files["attack"]), Player("Bastion", files["defend"]), keep=(TEAM_RED,)))
        from game.commander.plans import FINER_NOTES

        assert max(played.traces[TEAM_RED].rounds) > 1
        notes.append(max(np.abs(v.whole[-FINER_NOTES:]).max() for v in played.traces[TEAM_RED].views))
    assert notes[0] == 0.0 < notes[1]


def test_attacks_on_a_point_are_kept_too(late):
    kinds = {k: [m for m in late if m["kind"] == k] for k in ("take", "retake", "lost")}
    assert all(kinds.values())
    points = Match(Setup("quayside", "none", "none", per_team=1)).server.mapdata.capture_points
    for kind in ("take", "retake"):
        for m in kinds[kind]:
            x, y, _, who = m["flags"][0]
            assert m["robots"][who][0] == TEAM_RED and min(math.dist((x, y), p[:2]) for p in points) <= drills.ON_ITS_WAY
    some = drills.Collection()
    for kind, n in (("take", 200), ("retake", 20), ("lost", 3)):
        some.add([{**kinds[kind][0], "left": float(i)} for i in range(n)])
    drawn = [m["kind"] for m in some.draw(random.Random(1), "quayside", 5)]
    assert drawn.count("take") == drawn.count("retake") == drills.EACH // 2  # and too few of the third


def test_all_kinds_of_practice_come_up():
    dice = random.Random(1)
    drawn = [setup(dice, kind="assault", drills=0.5, moments=drills.Collection(), drill="mixed").drill for _ in range(400)]
    assert {*drawn} == {"", "take", "retake"} and 35 < drawn.count("take") < 65  # "real" needs moments, of which there are none yet


@pytest.mark.parametrize("arena", ["terraces", "crossroads"])
def test_practice_fills_its_time_and_does_not_wait_long(arena):
    """Modes have rules of their own, which once kept matches for training from being as short and as long as they should be."""
    for to_win, pauses in ((drills.TO_WIN, False), (4, True)):
        mode = Match(Setup(arena, "none", "none", per_team=1, to_win=to_win, pauses=pauses)).server.game_mode
        assert mode.to_win == to_win and (mode.ready_seconds, mode.after_seconds) == (1.0, 0.5) if not pauses else mode.ready_seconds >= 3.0
