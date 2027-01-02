"""Commanders that share a network and differ in their biases."""
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from game.commander.plans import LAYOUT  # noqa: E402
from game.commander.policy import load  # noqa: E402
from training.crew import Crew  # noqa: E402
from training.league import TOGETHER, League, Plan  # noqa: E402
from training.learn import Pupil, Recipe, _look, _look_together, improve_all  # noqa: E402
from training.net import all_parameters, choir, network, share, shared  # noqa: E402
from training.plan import KINDS, setup  # noqa: E402
from training.rollout import Game, Player, join, pack, play  # noqa: E402
from training.unite import unite  # noqa: E402


def _different(seed):
    """A network that gives orders of its own."""
    torch.manual_seed(seed)
    net = network(LAYOUT)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.03 * torch.randn_like(p))
    return net


@pytest.fixture(scope="module")
def matches(tmp_path_factory):
    """Two commanders, and three matches that they played with each other."""
    from game.commander.policy import save

    folder, nets = tmp_path_factory.mktemp("two"), [_different(1), _different(2)]
    files = [str(folder / f"{i}.npz") for i in (0, 1)]
    for net, file in zip(nets, files):
        save(file, net.weights(), {"name": file}, LAYOUT)
    dice = random.Random(3)
    played = [play(Game(setup(dice, 25.0, kind="plans"), Player("one", files[0]), Player("two", files[1]), keep=(0, 1))) for _ in range(3)]
    return nets, [[p.traces[t] for p in played] for t in (0, 1)]


def test_networks_share_weights_and_not_biases():
    nets = [_different(i) for i in range(3)]
    biases = [net.orders.bias.detach().clone() for net in nets]
    assert not shared([n.weights() for n in nets])
    share(nets)
    assert shared([n.weights() for n in nets]) and all(torch.equal(n.orders.bias, b) for n, b in zip(nets, biases))
    one = sum(p.numel() for p in nets[0].parameters())
    own = sum(p.numel() for name, p in nets[0].named_parameters() if name.endswith(".bias"))
    assert sum(p.numel() for p in all_parameters(nets)) == one + 2 * own and own < 0.03 * one


def test_they_learn_from_each_others_matches(matches):
    _, traces = matches
    nets = [_different(5), _different(6)]
    share(nets)
    before = [n.weights() for n in nets]
    logs = improve_all([Pupil(n, pack(t)) for n, t in zip(nets, traces)], torch.optim.Adam(all_parameters(nets), 1e-3), Recipe(rounds=1, size=64))
    after = [n.weights() for n in nets]
    assert len(logs) == 2 and all(log["rounds"] == 1 for log in logs)
    assert shared(after) and not np.array_equal(after[0]["trunk1.weight"], before[0]["trunk1.weight"])
    assert not np.array_equal(after[0]["orders.bias"] - before[0]["orders.bias"], after[1]["orders.bias"] - before[1]["orders.bias"])


def test_matches_can_be_packed_one_at_a_time(matches):
    traces = matches[1][0] + matches[1][1]
    at_once, later = pack(traces), join([pack([t]) for t in traces])
    assert set(at_once) == set(later)
    for name in set(at_once) - {"maps", "which"}:
        assert at_once[name].dtype == later[name].dtype and np.array_equal(at_once[name], later[name]), name
    assert len(at_once["maps"]["facts"]) == len(later["maps"]["facts"])
    for name, tables in at_once["maps"].items():
        assert np.array_equal(tables[at_once["which"]], later["maps"][name][later["which"]]), name


def test_a_choir_sings_what_each_would_alone(matches):
    nets, traces = [_different(5), _different(6)], matches[1]
    assert choir(nets) is None and choir(nets[:1]) is None
    share(nets)
    packs = [pack(t) for t in traces]
    n = min(len(p["whole"]) for p in packs)
    both = join([{k: v if k == "maps" else v[:n] for k, v in p.items()} for p in packs])
    maps = {k: torch.as_tensor(v) for k, v in both.pop("maps").items()}
    b = {k: torch.as_tensor(v) for k, v in both.items()}
    sung = _look_together(choir(nets), b, maps)
    for i, net in enumerate(nets):
        for one, other in zip(_look(net, {**{k: v[i * n:(i + 1) * n] for k, v in b.items()}, **maps}), sung[i]):
            assert torch.allclose(one, other, atol=1e-4)
    sum(s[2].sum() for s in sung).backward()
    assert not torch.allclose(nets[0].value1.bias.grad, nets[1].value1.bias.grad) and nets[0].trunk1.weight.grad is not None


def test_a_shared_network_learns_to_play_like_each_of_them(matches):
    nets, traces = matches
    torch.manual_seed(1)
    np.random.seed(1)
    weights, logs = unite([n.weights() for n in nets], traces, LAYOUT, steps=120, size=64)
    assert shared(weights) and all(set(w) == set(n.weights()) for w, n in zip(weights, nets))
    assert all(log["after"] < 0.6 * log["before"] for log in logs), logs


@pytest.mark.timeout(240)  # it takes long, and longer on a busy computer
def test_a_league_whose_commanders_share(tmp_path, monkeypatch):
    monkeypatch.setitem(KINDS, "plans", replace(KINDS["plans"], seconds=40.0))  # these matches only have to be played
    old = League(tmp_path / "old", Plan(), Recipe(), kind="plans")
    old.begin(None)
    old.graduate()  # all four from the same one, so they have the same weights still
    elsewhere = tmp_path / "older" / "weights" / "Viper-0099.npz"  # it had met one from yet another league
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_bytes(Path(old.state.learners[0].file).read_bytes())
    old.state.past.append({"name": "Viper-9", "file": str(elsewhere), "of": "Viper"})
    old.state.past.append({"name": "Viper-10", "file": old.state.learners[0].file, "of": "Viper"})
    old.save()
    league = League(tmp_path / "new", Plan(matches=4), Recipe(rounds=1), kind="plans")
    league.take_over(tmp_path / "old", together=True)
    assert "Viper-9-old" in {p["name"] for p in league.state.past}
    with Crew(2, kind=None) as crew:
        league.round(crew)
        league.round(crew)
        league.learn()
    learned = [load(x.file)[0] for x in league.state.learners]
    assert shared(learned) and not np.array_equal(learned[0]["orders.bias"], learned[1]["orders.bias"])
    assert {x.updates for x in league.state.learners} == {2}
    assert {json.loads(line)["learner"] for line in (tmp_path / "new" / "updates.jsonl").read_text().splitlines()} == {"Viper", "Mantis", "Phalanx", "Mirage"}

    again = League(tmp_path / "new", Plan(matches=4), Recipe(rounds=1))
    assert again.state.shared and len(all_parameters(list(again.nets.values()))) == len(all_parameters(list(league.nets.values())))
    steps = [o.optimisers[TOGETHER].state_dict()["state"][0]["step"] for o in (league, again)]
    assert steps[0] == steps[1] > 0

    with torch.no_grad():
        old.nets["Viper"].trunk1.weight.add_(0.1)
    old._write(old.state.learners[0])
    old.save()
    with pytest.raises(ValueError, match="do not share"):
        League(tmp_path / "third", Plan(), Recipe(), kind="plans").take_over(tmp_path / "old", together=True)
