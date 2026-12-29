"""Short exercises that rounds can begin with, for commanders to learn where to stand."""
import json
import math
import random

import pytest

from game.constants import TEAM_BLUE, TEAM_RED
from training import drills, journal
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
    spots, point = ground.spots, ground.spots.nearest(ground.points[end])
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
