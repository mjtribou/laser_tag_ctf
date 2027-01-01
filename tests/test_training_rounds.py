"""Views, networks and rewards for rounds with two flags and two capture points."""
from dataclasses import replace

import numpy as np
import pytest

from game.commander.desk import make_commander
from game.commander.orders import Job, Lane, Order, Stance
from game.commander.point_features import ENEMY, HEADS, MATE, POINTS, WHOLE, see, to_action, to_order
from game.commander.point_ground import End, Place, at, flag_job, other_end
from game.commander.policy import PolicyCommander, layers, save
from game.constants import TEAM_BLUE, TEAM_RED
from training import rollout
from training.match import CommanderEnv, Setup
from training.rewards import HABITS, ROUND_STYLES, standing
from training.rollout import Game, Player

SCRIPTED = Game(Setup("carousel", seed=4, seconds=60, per_team=4, pauses=False, to_win=5), Player("Gambit"), Player("Comet"), keep=(TEAM_RED, TEAM_BLUE))


def _weights(seed=0, size=0.3):
    dice, out = np.random.default_rng(seed), {}
    for name, (into, to) in layers(POINTS).items():
        out[f"{name}.weight"] = (dice.normal(size=(to, into)) * size).astype(np.float32)
        out[f"{name}.bias"] = np.zeros(to, np.float32)
    return out


@pytest.fixture(scope="module")
def played():
    return rollout.play(SCRIPTED)


@pytest.fixture(scope="module")
def situation():
    return CommanderEnv(TEAM_RED).reset(SCRIPTED.setup)


def test_both_teams_get_the_same_numbers_for_the_same_situation(situation):
    blue = CommanderEnv(TEAM_BLUE).reset(SCRIPTED.setup)
    one, two = see(situation), see(blue)
    assert one.mates.shape == (4, MATE) and one.enemies.shape == (4, ENEMY) and one.whole.shape == (WHOLE,)
    assert np.allclose(one.whole, two.whole, atol=1e-4)
    assert max(np.abs(x).max() for x in (one.mates, one.enemies, one.whole)) < 4.0


def test_a_mirrored_view_swaps_the_ends(situation):
    where = int(at(End.A, "OUR_WAY"))
    order = Order(Job.GO, where, Lane.LEFT, Stance.AMBUSH)
    s = replace(situation, mates=tuple(replace(m, order=order) for m in situation.mates))
    plain, mirrored = see(s), see(s, mirror=True)
    assert np.allclose(plain.mates[:, 3], -mirrored.mates[:, 3])
    for a in (29, 31, 33):  # which end the order is for, and how far off the flags and points are: A, then B
        assert np.allclose(plain.mates[:, [a, a + 1]], mirrored.mates[:, [a + 1, a]], atol=1e-5)
    assert plain.mates[0, 29:31].tolist() == [1.0, 0.0]
    assert to_order((0, int(Job.GO), int(other_end(where)), int(Lane.LEFT), int(Stance.AMBUSH), 0, 0, 0), None, mirror=True) == order


@pytest.mark.parametrize("mirror", [False, True])
def test_every_order_can_be_given(mirror):
    orders = [Order(Job.GO, int(p), lane, Stance.RUSH) for p in Place for lane in Lane]
    orders += [replace(orders[0], grenade=True), replace(orders[1], together=True), replace(flag_job(Job.TAKE, End.B), grenade=True, together=True)]
    orders += [flag_job(job, end) for job in (Job.TAKE, Job.ESCORT, Job.HUNT) for end in End]
    for order in orders:
        again = to_order(to_action(order, None, mirror), None, mirror)
        assert again == order
    assert to_order(to_action(order, order), order) is order


def test_only_those_alive_are_ordered(situation):
    mates = tuple(replace(m, alive=i != 1) for i, m in enumerate(situation.mates))
    view = see(replace(situation, mates=mates))
    assert view.pids == tuple(m.pid for m in mates if m.alive)
    assert not view.mates[-1].any() and view.mates[: len(view.pids), 0].all()


def test_training_and_the_game_run_the_same_network(played):
    torch = pytest.importorskip("torch")
    from game.commander.policy import run
    from training.net import Batch, Net, judge

    net = Net(POINTS)
    net.set_weights(_weights())
    trace = played.traces[TEAM_RED]
    data = rollout.pack([trace])
    b = {k: torch.from_numpy(v) for k, v in data.items()}
    with torch.no_grad():
        outputs, values = net(Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]))
    for i, view in enumerate(trace.views[:20]):
        ours, value = run(_weights(), view)
        assert np.allclose(outputs[i, : len(ours)], ours, atol=1e-3) and values[i].item() == pytest.approx(float(value), abs=1e-3)
    likely, choice = judge(outputs, b["actions"], b["may_keep"], POINTS)
    assert likely.shape == b["is_bot"].shape and sum(HEADS.values()) == outputs.shape[-1]


def test_what_was_likely_when_playing_is_likely_when_learning(tmp_path):
    """Or learning would go the wrong way: the end counts only for jobs with a flag, and the place only without."""
    torch = pytest.importorskip("torch")
    from training.net import Batch, Net, judge

    save(tmp_path / "Me.npz", _weights(size=0.1), {}, POINTS)
    trace = rollout.play(replace(SCRIPTED, red=Player("Me", str(tmp_path / "Me.npz")), keep=(TEAM_RED,))).traces[TEAM_RED]
    net = Net(POINTS)
    net.set_weights(_weights(size=0.1))
    b = {k: torch.from_numpy(v) for k, v in rollout.pack([trace]).items()}
    with torch.no_grad():
        outputs, _ = net(Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]))
        likely, _ = judge(outputs, b["actions"], b["may_keep"], POINTS)
    assert torch.allclose(likely[b["is_bot"]], b["likely"][b["is_bot"]], atol=1e-3)


def test_only_winning_rounds_pays(played):
    r = played.result
    expected = r.captures[0] - r.captures[1]
    assert sum(r.tags) > 3 and sum(r.captures) > 0
    for team, sign in ((TEAM_RED, 1), (TEAM_BLUE, -1)):
        assert played.traces[team].rewards.sum() == pytest.approx(sign * expected, abs=1e-3)


def test_a_flag_near_either_point_is_worth_more():
    env = CommanderEnv(TEAM_RED)
    env.reset(SCRIPTED.setup)
    match, flags = env.match, list(env.match.server.gs.flags.values())
    pid = next(p.pid for p in match.server.gs.players.values() if p.team == TEAM_RED)
    for flag, point in zip(flags, match.server.mapdata.capture_points):
        worth = []
        flag.carried_by, flag.at_base = pid, False
        for part in (0.2, 0.6, 1.0):
            flag.x, flag.y = part * point[0], part * point[1]
            worth.append(standing(match, TEAM_RED))
        flag.carried_by = None
        assert 0 < worth[0] < worth[1] < worth[2] <= 0.6


def test_learned_commanders_for_rounds_are_kept_apart(tmp_path, monkeypatch):
    monkeypatch.setattr("game.commander.policy.FOLDER", tmp_path)
    save(tmp_path / "rounds" / "Test.npz", _weights(), {}, POINTS)
    commander = make_commander("test", rounds=True)
    assert isinstance(commander, PolicyCommander) and commander.layout is POINTS
    with pytest.raises(ValueError):
        make_commander("test")


@pytest.mark.parametrize("name", list(ROUND_STYLES))
def test_a_head_start_leans_towards_the_style(played, name):
    torch = pytest.importorskip("torch")
    from training.net import Batch, Net
    from training.taste import head_start, taste

    assert set(ROUND_STYLES[name].likes) <= set(HABITS)
    b = {k: torch.from_numpy(v) for k, v in rollout.pack(list(played.traces.values())).items()}
    net, likes = Net(POINTS), ROUND_STYLES[name].likes
    liking = []
    for push in (0.0, 1.5):
        net.set_weights(head_start(net.weights(), likes, push, POINTS))
        with torch.no_grad():
            outputs, _ = net(Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]))
            liking.append(taste(outputs, b["is_bot"], likes, POINTS).item())
    assert liking[1] > liking[0] + 0.03


def test_a_match_is_the_same_where_someone_has_played_before(played):
    """What is kept of an arena for the next match must not change it."""
    again = rollout.play(SCRIPTED)
    assert again.result == played.result and again.habits == played.habits
    for team, trace in played.traces.items():
        assert trace.times == again.traces[team].times
        assert all((a == b).all() for a, b in zip(trace.actions, again.traces[team].actions))


def test_a_round_gets_no_credit_for_the_next(played):
    """The return of the first order in a round is about what that round brought, whatever followed."""
    for trace in played.traces.values():
        returns, rounds = rollout.pack([trace], gamma=1.0)["returns"], trace.rounds
        firsts = [i for i in range(len(rounds)) if i == 0 or rounds[i] != rounds[i - 1]]
        assert len(firsts) >= 3
        for a, b in zip(firsts, firsts[1:]):
            assert returns[a] == pytest.approx(trace.rewards[a:b].sum(), abs=1e-3) and abs(returns[a]) < 1.8
        assert returns[firsts].sum() == pytest.approx(trace.rewards.sum(), abs=1e-3)


def test_losing_late_is_no_better_than_losing_now():
    from training.rollout import Trace, pack

    def gains(rewards, values, cut=False, rounds=True):
        import types
        n = len(rewards)
        view = types.SimpleNamespace(mates=np.zeros((1, 2), np.float32), enemies=np.zeros((1, 2), np.float32), whole=np.zeros(2, np.float32), pids=[1])
        t = Trace([view] * n, [np.zeros((1, 2), np.int64)] * n, [np.zeros(1, bool)] * n, values=values, rounds=[1 if rounds else 0] * n, cut=cut)
        t.rewards, t.style = np.array(rewards, np.float32), np.zeros(n, np.float32)
        return pack([t])

    lost = gains([0.0] * 30 + [-1.0], [0.0] * 31)
    assert lost["returns"][-1] == pytest.approx(-1.0)
    sure = gains([0.0] * 30 + [-1.0], [-1.0] * 31)  # as good as lost for a long time: nothing is gained by drawing it out
    assert np.allclose(sure["gain"], 0.0, atol=1e-6)
    cut = gains([0.0] * 5, [-0.9] * 5, cut=True)
    assert np.allclose(cut["gain"], 0.0) and np.allclose(cut["returns"], -0.9)  # and nobody gets away because the match is over
    assert gains([0.0] * 5, [-0.9] * 5)["gain"][-1] == pytest.approx(0.9)
