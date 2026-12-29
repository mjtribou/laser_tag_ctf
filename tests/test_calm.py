"""Giving new orders costs something, so commanders need a reason to."""
import numpy as np
import pytest

from game.commander.plans import LAYOUT
from game.commander.spot_features import SPOTS
from game.commander.point_features import POINTS
from tests.test_spots import SETUP, _loud
from training.rollout import Game, Player, Trace, pack, play

torch = pytest.importorskip("torch")
from training.net import judge, network  # noqa: E402


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    from game.commander.policy import save

    file = tmp_path_factory.mktemp("nets") / "V.npz"
    save(file, _loud(), {"name": "V"}, SPOTS)
    return play(Game(SETUP, Player("V", str(file)), Player("Comet"), keep=(0, 1)))


def test_new_orders_are_counted(played):
    for trace in played.traces.values():
        assert len(trace.sent) == len(trace.rewards) == len(trace.times)
        assert sum(trace.sent) > 0
        for sent, may_keep, action in zip(trace.sent, trace.may_keep, trace.actions):
            assert 0 <= sent <= int(((action[:, 0] == 0) & may_keep).sum())  # keeping an order is free, and so is the first


def test_every_new_order_costs_the_same(played):
    traces = [played.traces[0]]
    free, dear = pack(traces), pack(traces, effort=0.1)
    # without what was expected, the return of a decision is what follows, less with every order to come in the round
    bare = Trace(**{**vars(traces[0]), "values": [], "likely": []})
    a, b = pack([bare], gamma=1.0)["returns"], pack([bare], gamma=1.0, effort=0.1)["returns"]
    first = [i for i, r in enumerate(bare.rounds) if i == 0 or bare.rounds[i - 1] != r]
    for start, end in zip(first, [*first[1:], len(a)]):
        assert a[start] - b[start] == pytest.approx(0.1 * sum(bare.sent[start:end]), abs=1e-4)
    assert not np.array_equal(free["gain"], dear["gain"])


@pytest.mark.parametrize("layout", [POINTS, SPOTS, LAYOUT], ids=["points", "spots", "plans"])
def test_curiosity_does_not_pay_for_changing_orders(layout):
    outputs = torch.zeros(4, 5, layout.outputs, requires_grad=True)
    actions, may_keep = torch.zeros(4, 5, len(layout.heads) + 4, dtype=torch.long), torch.ones(4, 5, dtype=torch.bool)
    _, choice = judge(outputs, actions, may_keep, layout)
    choice.sum().backward()
    # Evenly split between keeping and not is as open as that can be, so nothing pulls either way
    assert outputs.grad[..., layout.slices["keep"]].abs().max() < 1e-6 and choice.min() > 1.0
    assert network(layout) is not None
