"""Neither team may have an advantage from which side it starts on."""
from training.match import Match, Setup


def test_both_teams_start_as_far_from_the_middle():
    match = Match(Setup("crossroads", red="Comet", blue="Comet", seed=1, seconds=1))
    with match.world():
        spots = [{round(abs(match.server.assign_spawn(team)[0]), 2) for _ in range(400)} for team in (0, 1)]
    assert spots[0] == spots[1]


def test_neither_team_always_thinks_first():
    match = Match(Setup("crossroads", red="Comet", blue="Comet", seed=1, seconds=4))
    first = []
    for pid, brain in match.server.bot_brains.items():
        team = match.server.gs.players[pid].team

        def decide(*args, _decide=brain.decide, _team=team):
            if not first or first[-1][0] != match.elapsed:
                first.append((match.elapsed, _team))
            return _decide(*args)

        brain.decide = decide
    with match.world():
        while not match.over:
            match.tick()
    blue = sum(team for _, team in first) / len(first)
    assert len(first) > 20 and 0.2 < blue < 0.8
