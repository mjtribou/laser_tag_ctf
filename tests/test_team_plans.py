"""Commanders that make plans for the team, and remember earlier rounds."""
from types import SimpleNamespace

import numpy as np
import pytest

from game.commander.orders import Job
from game.commander.plans import HOLD, LAYOUT, NOTE, PLAN_COLUMN, PLANNED_COLUMN, PLANS, Notebook, leanings
from game.commander.point_ground import End
from game.commander.policy import load, save
from tests.test_spots import SETUP, _loud, _plain
from training.rollout import Game, Player, pack, play
from training.upgrade import upgrade


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    weights, dice = upgrade(_loud(), to=LAYOUT), np.random.default_rng(1)
    for name in ("plan", "plan_in"):
        weights[f"{name}.weight"] = (dice.normal(size=weights[f"{name}.weight"].shape) * 0.2).astype(np.float32)
    weights["plan.bias"] *= 0.0
    file = tmp_path_factory.mktemp("nets") / "Planner.npz"
    save(file, weights, {"name": "Planner"}, LAYOUT)
    return load(file)[0], play(Game(SETUP, Player("Planner", str(file)), Player("Planner2", str(file)), keep=(0, 1)))


def test_a_plan_lasts_until_its_time_is_up_or_a_flag_changes_hands(played):
    for trace in played[1].traces.values():
        plans = [a[0, PLAN_COLUMN] for a in trace.actions]
        new = [bool(a[0, PLANNED_COLUMN]) for a in trace.actions]
        assert new[0] and not all(new) and all((a[:, PLAN_COLUMN] == p).all() for a, p in zip(trace.actions, plans))
        since = trace.times[0]
        for i in range(1, len(plans)):
            assert new[i] or plans[i] == plans[i - 1]
            since = trace.times[i] if new[i] else since
            assert trace.times[i] - since < HOLD


def test_learning_and_the_game_run_the_same_network_with_plans(played):
    torch = pytest.importorskip("torch")
    from training.learn import Recipe, _batches, _look, improve
    from training.net import MapNet

    weights, data = played[0], pack(list(played[1].traces.values()))
    net = MapNet(LAYOUT)
    net.set_weights(weights)
    for b in _batches(data, 10**6):
        with torch.no_grad():
            likely, _, _, _ = _look(net, b)
        assert torch.allclose(likely * b["is_bot"], b["likely"] * b["is_bot"], atol=1e-4)
    improve(net, torch.optim.Adam(net.parameters(), 1e-3), data, Recipe(rounds=1))
    after = net.weights()
    assert not np.array_equal(after["plan.weight"], weights["plan.weight"]) and not np.array_equal(after["plan_says.weight"], weights["plan_says.weight"])


def test_upgrading_with_plans_changes_nothing_but_the_plans():
    old = upgrade(_plain())
    new = upgrade(old, to=LAYOUT)
    wider = [k for k in old if new[k].shape != old[k].shape]
    assert wider == ["mate1.weight", "enemy1.weight", "trunk1.weight"] and not new["plan_in.weight"].any() and not new["arm.weight"].any()
    for k in wider:  # what is new comes last, and says nothing yet
        assert np.array_equal(new[k][:, :old[k].shape[1]], old[k]) and not new[k][:, old[k].shape[1]:].any()
    assert all(np.array_equal(new[k], old[k]) for k in old if k not in wider)
    assert all(np.array_equal(a, b) for a, b in zip(upgrade(_plain(), to=LAYOUT).values(), new.values()))


def test_plans_lean_towards_what_they_are_called():
    says, slices = leanings(), LAYOUT.slices
    assert not says[:, PLANS.index("open")].any()
    ends = says[slices["end"]]
    assert ends[int(End.A), PLANS.index("go A")] > 0 > -1 < ends[int(End.B), PLANS.index("go A")] <= 0
    assert says[slices["job"].start + int(Job.GO), PLANS.index("hold B")] > 0


def test_the_notebook_keeps_where_everyone_went_and_who_won():
    ground = SimpleNamespace(nearest_end=lambda x, y: End.A if y > 0 else End.B)

    def moment(number, score, foes, ours, left, theirs=(), **more):
        return SimpleNamespace(round=number, score=score, time_left=left, ground=ground, known_enemies=lambda within: [SimpleNamespace(spot=(0, y, 0)) for y in foes],
                               mates=[SimpleNamespace(alive=True, spot=(0, y, 0)) for y in ours],
                               enemies=[SimpleNamespace(pid=i, blaster=b) for i, b in enumerate(theirs)], capture_in=None, capture_at=None, noticed=(), last_taken=None, **more)

    book = Notebook()
    assert not book.numbers(False).any()
    book.write(moment(1, (0, 0), [5, 5, 5, -5], [-5, -5], 0.6, ("scatter", "scatter", "", "pulse")))
    book.write(moment(2, (0, 1), [], [5], 1.0))
    last, every = book.numbers(False)[:NOTE], book.numbers(False)[NOTE:]
    assert last == pytest.approx([0.75, 0.25, 0.0, 1.0, 0.0, 1.0, 0.4, 1.0]) and np.array_equal(last, every)
    assert book.numbers(True)[:4] == pytest.approx([0.25, 0.75, 1.0, 0.0])
    assert book.blasters() == pytest.approx([1 / 3, 2 / 3, 0, 1 / 3, 2 / 3, 0])  # of those it saw
    book.write(moment(3, (1, 1), [], [5], 1.0))
    assert book.numbers(False)[4:6] == pytest.approx([1.0, 0.0]) and book.numbers(False)[NOTE + 4:NOTE + 6] == pytest.approx([0.5, 0.5])


def test_the_notebook_keeps_what_was_tried_and_how_that_worked():
    from game.commander.plans import FINER, FINER_NOTES

    ground = SimpleNamespace(nearest_end=lambda x, y: End.A if y > 0 else End.B)

    def moment(number, score, **more):
        return SimpleNamespace(**{"round": number, "score": score, "time_left": 0.5, "ground": ground, "known_enemies": lambda within: [], "mates": [], "enemies": [],
                                  "capture_in": None, "capture_at": None, "noticed": (), "last_taken": None, **more})

    book = Notebook()
    assert not book.more(False).any() and len(book.more(False)) == FINER_NOTES
    book.write(moment(1, (0, 0)))
    for plan in ("go A", "go A", "go A", "rush"):
        book.planned(PLANS.index(plan))
    smoke = ("smoke", (0, -5, 0))
    book.write(moment(1, (0, 0), noticed=(smoke,)))
    book.write(moment(1, (0, 0), noticed=(smoke, smoke, ("blast", (0, 5, 0))), capture_in=2.0, capture_at=0))
    book.write(moment(2, (1, 0), last_taken=1))
    last, every, worked = np.split(book.more(False), [FINER, 2 * FINER])
    assert np.array_equal(last, every) and worked[PLANS.index("go A")] == 0.75 and worked.sum() == 1.0
    assert last[:len(PLANS)].tolist() == [0, 0.75, 0, 0, 0, 0, 0.25, 0] and last[8:12].tolist() == [1, 1, 0, 1]  # it was nearly taken at A, and then at B
    assert last[12:].reshape(3, 2).tolist() == [[0.5, 0], [0, 1], [0, 0]]  # a blast at A, and two clouds of smoke at B
    turned = book.more(True)
    assert turned[8:12].tolist() == [1, 1, 1, 0] and turned[12:18].reshape(3, 2).tolist() == [[0, 0.5], [1, 0], [0, 0]] and np.array_equal(turned[:8], last[:8])
    book.write(moment(3, (1, 1)))  # nothing happened, and it was lost without any plan
    assert book.more(False)[2 * FINER + PLANS.index("go A")] == pytest.approx(0.375) and not book.more(False)[:FINER].any()


def test_a_team_notices_what_the_other_one_throws():
    from training.match import Match, Setup

    match = Match(Setup("quayside", "Convoy", "Warden", seed=3, seconds=60.0, per_team=5, to_win=9, pauses=False))
    desk, field, most = match.server.commander_desk, match.server.field, [0, 0]

    def look():
        for team in (0, 1):
            most[team] = max(most[team], len(field.noticed.get(team, ())))
            assert desk.situation(team, match.clock).noticed == tuple(field.noticed.get(team, ()))

    with match.world():
        while not match.over and not (all(most) and match.server.game_mode.round > 1 and match.server.game_mode.phase == "ready"):
            match.tick()
            if int(match.clock * 60) % 30 == 0:
                look()
        assert all(most) and not any(field.noticed.values()), "a new round starts with nothing"
