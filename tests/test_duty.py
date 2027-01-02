"""What it costs attackers to leave the flag lying with nobody sent for it."""
import numpy as np
import pytest

from game.commander.orders import Job
from game.commander.policy import FOLDER, load
from game.commander.situation import FlagState
from training.match import Setup
from training.rollout import Game, Player, pack, play

torch = pytest.importorskip("torch")

from training.learn import Pupil, Recipe, _batches, _look, improve_all  # noqa: E402
from training.net import network  # noqa: E402
from training.taste import neglect  # noqa: E402


@pytest.fixture(scope="module")
def raid():
    """Return what the learned attackers in the game did in some matches, and their weights. The flag lies about in only half of all matches, so it takes a few."""
    file = FOLDER / "attack" / "Raider.npz"
    traces, lying = [], 0
    for seed in range(4, 24):
        traces.append(play(Game(Setup("quayside", seed=seed, seconds=150.0, per_team=5, to_win=9, pauses=False), Player("Raider", str(file)), Player("Warden"), keep=(0,))).traces[0])
        lying += (pack(traces[-1:])["whole"][:, int(FlagState.LOOSE)] > 0.5).sum()
        if len(traces) >= 3 and lying >= 15:
            break
    return load(file)[0], traces


def _net(weights):
    from game.commander.plans import LAYOUT

    net = network(LAYOUT)
    net.set_weights(weights)
    return net


def _left_lying(net, data):
    total = count = 0.0
    with torch.no_grad():
        for b in _batches(data, 10**6):
            left, loose = neglect(_look(net, b)[3], b["is_bot"], b["mates"], b["whole"], b["may_keep"], net.layout)
            total, count = total + float((left * loose).sum()), count + float(loose.sum())
    return total / count, count


def test_it_knows_when_the_flag_lies_about_and_who_is_on_the_way(raid):
    weights, traces = raid
    data, net = pack(traces), _net(weights)
    b = next(_batches(data, 10**6))
    with torch.no_grad():
        outputs = _look(net, b)[3]
        ask = lambda **other: neglect(outputs, b["is_bot"], other.get("mates", b["mates"]), b["whole"], other.get("may_keep", b["may_keep"]), net.layout)
        left, loose = ask()
        assert ((0 <= left) & (left <= 1)).all() and 5 < loose.sum() < len(loose) / 2
        assert torch.equal(loose > 0, (b["whole"][:, int(FlagState.LOOSE)] > 0.5) & b["is_bot"].any(1))
        # Nobody is left without an order, so only new ones count; and then with everyone on the way already
        sure = outputs.clone()
        keep, job = net.layout.slices["keep"], net.layout.slices["job"]
        sure[..., keep], sure[..., keep.start + 1] = 0.0, 50.0  # however sure the network is itself
        told = b["mates"].clone()
        told[..., 17 : 17 + len(Job)] = 0.0
        told[..., 17 + int(Job.TAKE)] = 1.0
        everyone = torch.ones_like(b["may_keep"])
        some = b["is_bot"].any(1)
        assert neglect(sure, b["is_bot"], told, b["whole"], everyone, net.layout)[0][some].max() < 1e-4
        told[..., 17 : 17 + len(Job)] = 0.0
        assert neglect(sure, b["is_bot"], told, b["whole"], everyone, net.layout)[0].min() > 0.999
        # The closest robot counts in full, and one far behind it next to nothing
        sure[..., keep.start + 1] = -50.0
        sure[..., job] = -50.0
        two = b["is_bot"].sum(1) >= 2
        for who, expected in ((0, 0.0), (1, 1.0)):
            one, mates = sure.clone(), told.clone()
            mates[..., 5] = 1.5
            mates[:, 0, 5] = 0.1
            one[..., job.start + int(Job.GO)] = 50.0
            one[:, who, job] = -50.0
            one[:, who, job.start + int(Job.TAKE)] = 50.0
            assert (neglect(one, b["is_bot"], mates, b["whole"], everyone, net.layout)[0][two] - expected).abs().max() < 0.01


def test_attackers_learn_to_send_someone_and_defenders_are_left_alone(raid):
    weights, traces = raid
    data = pack(traces)
    data["gain"] = np.zeros_like(data["gain"])  # winning says nothing

    def after(duty, attacks=True):
        torch.manual_seed(1)
        net = _net(weights)
        log = improve_all([Pupil(net, data, attacks=attacks)], torch.optim.Adam(net.parameters(), 3e-4), Recipe(rounds=40, size=128, enough=9.0, duty=duty, staffing=0.0, effort=0.0))[0]
        return _left_lying(net, data)[0], log

    (with_it, log), (without, _), (defending, nothing) = after(0.02), after(0.0), after(0.02, attacks=False)
    assert with_it < without - 0.1
    assert 0.0 < log["neglect"] < 1.0 and "neglect" not in nothing and defending > with_it + 0.1
