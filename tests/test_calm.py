"""Giving new orders costs something, so commanders need a reason to."""
import numpy as np
import pytest

from game.commander.plans import LAYOUT
from game.commander.spot_features import SPOTS
from game.commander.point_features import POINTS
from tests.test_spots import SETUP, _loud
from training.rollout import Game, Player, pack, play

torch = pytest.importorskip("torch")
from training.net import judge, network  # noqa: E402


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    from game.commander.policy import save

    file = tmp_path_factory.mktemp("nets") / "V.npz"
    save(file, _loud(), {"name": "V"}, SPOTS)
    return play(Game(SETUP, Player("V", str(file)), Player("V2", str(file)), keep=(0, 1)))


def test_new_orders_are_counted(played):
    for trace in played.traces.values():
        assert len(trace.sent) == len(trace.rewards) == len(trace.times)
        assert sum(trace.sent) > 0
        for sent, may_keep, action in zip(trace.sent, trace.may_keep, trace.actions):
            assert 0 <= sent <= int(((action[:, 0] == 0) & may_keep).sum())  # keeping an order is free, and so is the first


def test_new_orders_have_to_be_worth_their_price(played):
    """When nothing makes a difference, commanders keep to their orders, the more so the higher the price."""
    from training.learn import Recipe, improve

    data = pack(list(played.traces.values()))
    keep = SPOTS.slices["keep"]

    def kept(effort, gain):
        torch.manual_seed(1)
        net = network(SPOTS)
        net.set_weights(_loud())
        some = {**data, "gain": gain.astype(np.float32)}
        improve(net, torch.optim.Adam(net.parameters(), 1e-3), some, Recipe(rounds=6, size=64, effort=effort, enough=9.0, staffing=0.0))
        bias = net.weights()["orders.bias"][keep]
        return bias[1] - bias[0]

    luck = np.random.default_rng(1).normal(size=len(data["gain"])) * 0.1
    assert kept(0.0, luck) < kept(0.05, luck) < kept(0.2, luck)
    # and worth it they can be: here it pays to change orders
    new = np.array([a[:, 0].mean() for t in played.traces.values() for a in t.actions])
    pays = (new.mean() - new) * 0.5
    assert kept(0.001, pays) < kept(0.2, pays)


@pytest.mark.parametrize("layout", [POINTS, SPOTS, LAYOUT], ids=["points", "spots", "plans"])
def test_curiosity_does_not_pay_for_changing_orders(layout):
    outputs = torch.zeros(4, 5, layout.outputs, requires_grad=True)
    actions, may_keep = torch.zeros(4, 5, len(layout.heads) + 4, dtype=torch.long), torch.ones(4, 5, dtype=torch.bool)
    _, choice = judge(outputs, actions, may_keep, layout)
    choice.sum().backward()
    # Evenly split between keeping and not is as open as that can be, so nothing pulls either way
    assert outputs.grad[..., layout.slices["keep"]].abs().max() < 1e-6 and choice.min() > 1.0
    assert network(layout) is not None


def test_commanders_decide_soon_after_an_elimination():
    from game.commander.desk import SOONEST, make_commander
    from training.match import Match, Setup

    match, told, outs = Match(Setup("crossroads", "Comet", make_commander("Viper", 5, rounds=True), 3, 60.0, 5)), {0: [], 1: []}, []
    desk, players = match.server.commander_desk, match.server.gs.players
    desk.watchers.append(lambda s, c, o: told[s.team].append((match.elapsed, s.round)))
    were = {pid for pid, p in players.items() if p.alive}
    with match.world():
        while not match.over:
            match.tick()
            alive = {pid for pid, p in players.items() if p.alive}
            if were - alive and match.server.game_mode.phase == "live":
                outs.append(match.elapsed)
            were = alive
    outs = [t for t in outs if t < match.elapsed - 1.5]
    assert len(outs) >= 3
    for team in told:
        waits = [min((d - t for d, _ in told[team] if d >= t - 0.02), default=9.0) for t in outs]
        assert max(waits) <= SOONEST + 0.1  # however recently they had decided
        gaps = [b - a for (a, one), (b, other) in zip(told[team], told[team][1:]) if one == other]
        assert min(gaps) >= SOONEST - 0.02


def test_finding_an_enemy_again_is_news_but_seeing_one_all_the_time_is_not():
    from types import SimpleNamespace

    from game.bot_ai import forget_all_enemies, report_enemy
    from game.commander.desk import LOST, SOONEST
    from training.match import Match, Setup

    match = Match(Setup("crossroads", "Comet", "Warden", 3, 30.0, 5))
    desk = match.server.commander_desk
    foe = SimpleNamespace(pid=9, x=0.0, y=0.0, z=1.0, vx=0.0, vy=0.0)

    def soon(when, seen=True):
        """Whether red's commander will decide soon, when it was not going to for long."""
        if seen:
            report_enemy(0, foe, when)
        for team in (0, 1):
            desk._last[team], desk._next[team] = when - 1.0, when + 100.0
        desk._notice_enemies(0, when)
        desk._notice_enemies(1, when)
        assert desk._next[1] == when + 100.0  # the other team knows nothing of it
        return desk._next[0] <= when + SOONEST

    forget_all_enemies()
    try:
        assert soon(100.0) and not soon(100.1) and not soon(102.0) and not soon(103.0, seen=False)
        assert desk._news == {0: ["enemy"], 1: []}
        assert not soon(102.0 + LOST - 0.1) and not soon(110.0, seen=False)
        assert soon(110.0 + LOST)
        desk.new_round()
        assert soon(116.0)  # everyone is new again
    finally:
        forget_all_enemies()
