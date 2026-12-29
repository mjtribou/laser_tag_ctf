"""The view, the network and the learning behind trained commanders."""
import math
from dataclasses import replace

import numpy as np
import pytest

from game.commander.desk import make_commander
from game.commander.features import CLASSIC, ENEMY, HEADS, MATE, OUTPUTS, SKILL, WHOLE, see, to_action, to_order
from game.commander.orders import PLACES, Job, Lane, Order, Stance, place
from game.commander.policy import PolicyCommander, choose, layers, load, run, save
from game.constants import TEAM_BLUE, TEAM_RED
from training import rollout
from training.match import CommanderEnv, Setup
from training.rewards import HABITS, STYLES, standing
from training.rollout import Game, Player

SCRIPTED = Game(Setup("trench", seed=4, seconds=30, per_team=3), Player("Hammer"), Player("Blitz"), keep=(TEAM_RED, TEAM_BLUE))


def _weights(seed=0, size=0.3, layout=CLASSIC):
    dice = np.random.default_rng(seed)
    out = {}
    for name, (into, to) in layers(layout).items():
        out[f"{name}.weight"] = (dice.normal(size=(to, into)) * size).astype(np.float32)
        out[f"{name}.bias"] = np.zeros(to, np.float32)
    return out


@pytest.fixture(scope="module")
def played():
    return rollout.play(SCRIPTED)


# ---------- The view ----------
def test_both_teams_get_the_same_numbers_for_the_same_situation():
    views = []
    for team in (TEAM_RED, TEAM_BLUE):
        s = CommanderEnv(team).reset(replace(SCRIPTED.setup, skill={}, red="none", blue="none"))
        views.append(see(s))
    red, blue = views
    assert red.mates.shape == (3, MATE) and red.enemies.shape == (3, ENEMY) and red.whole.shape == (WHOLE,)
    assert np.allclose(red.whole, blue.whole, atol=1e-5)
    assert np.allclose(red.mates[:, 2].mean(), blue.mates[:, 2].mean(), atol=0.2)  # they start a few metres apart


def test_a_mirrored_view_swaps_left_and_right_and_so_do_its_orders():
    order = Order(Job.GO, place(3, Lane.LEFT), Lane.LEFT, Stance.AMBUSH)
    s = CommanderEnv(TEAM_RED).reset(SCRIPTED.setup)
    s = replace(s, mates=tuple(replace(m, order=order) for m in s.mates))
    plain, mirrored = see(s), see(s, mirror=True)
    assert np.allclose(plain.mates[:, 3], -mirrored.mates[:, 3])
    assert np.allclose(plain.mates[:, 22:24], -mirrored.mates[:, 22:24]) and plain.mates[0, 22] == -1
    assert to_order((0, 3, place(3, Lane.RIGHT), 2, 2), None, mirror=True) == order


@pytest.mark.parametrize("mirror", [False, True])
def test_every_order_can_be_given(mirror):
    for job in Job:
        for where in range(PLACES) if job is Job.GO else [Order.place]:
            for lane in Lane:
                for stance in Stance:
                    order = Order(job, where, lane, stance)
                    action = to_action(order, None, mirror)
                    assert action[0] == 0 and to_order(action, None, mirror) == order
    assert to_order(to_action(order, order), order) is order


# ---------- The network ----------
def test_training_and_the_game_run_the_same_network(played):
    torch = pytest.importorskip("torch")
    from training.net import Batch, Net, judge

    net, data = Net(), rollout.pack(list(played.traces.values()))
    net.set_weights(_weights())
    views = [v for t in played.traces.values() for v in t.views]
    with torch.no_grad():
        outputs, values = net(Batch(*(torch.from_numpy(data[k]) for k in ("mates", "is_mate", "enemies", "is_enemy", "whole"))))
        dice = np.random.default_rng(1)
        for i, view in enumerate(views):
            mine, value = run(net.weights(), view)
            assert np.allclose(mine, outputs[i, :len(view.pids)], atol=1e-3) and value == pytest.approx(float(values[i]), abs=1e-3)
            may_keep = np.array([True, False, True])
            actions, likely = choose(mine, may_keep, dice)
            assert not actions[1, 0]
            again, _ = judge(outputs[i, :3], torch.from_numpy(actions), torch.from_numpy(may_keep))
            assert np.allclose(likely, again, atol=1e-3)


def test_choices_follow_the_outputs():
    outputs = np.zeros((4000, OUTPUTS))
    outputs[:, 1] = 1.0  # keep
    outputs[:, 2] = 2.0  # take
    actions, _ = choose(outputs, np.ones(4000, bool), np.random.default_rng(0))
    e = math.e
    assert actions[:, 0].mean() == pytest.approx(e / (e + 1), abs=0.03)
    assert (actions[:, 1] == 0).mean() == pytest.approx(e * e / (e * e + 3), abs=0.03)
    cold, _ = choose(outputs, np.ones(4000, bool), np.random.default_rng(0), warmth=0.05)
    assert cold[:, 0].all() and not cold[:, 1].any()


def test_networks_are_saved_and_checked(tmp_path, monkeypatch):
    file = tmp_path / "Test.npz"
    save(file, _weights(), {"about": "A test", "warmth": 0.5})
    monkeypatch.setattr("game.commander.policy.FOLDER", tmp_path)
    commander = make_commander("test")
    assert isinstance(commander, PolicyCommander) and commander.name == "Test" and commander.about == "A test" and commander.warmth == 0.5
    assert make_commander("learned").name == "Test" and make_commander("scripted").name != "Test"
    monkeypatch.setattr("game.commander.policy.LAYOUTS", {99: CLASSIC})
    with pytest.raises(ValueError, match="version"):
        load(file)


# ---------- Rewards ----------
def test_rewards_add_up_to_how_the_match_ended(played):
    totals = {t: float(trace.rewards.sum()) for t, trace in played.traces.items()}
    r = played.result
    expected = (r.captures[0] - r.captures[1]) + 0.02 * (r.tags[0] - r.tags[1]) - 0.03 * (r.falls[0] - r.falls[1])
    expected += {None: 0, TEAM_RED: 1, TEAM_BLUE: -1}[r.winner]
    assert totals[TEAM_RED] == pytest.approx(expected, abs=1e-3) and totals[TEAM_BLUE] == pytest.approx(-expected, abs=1e-3)


def test_carrying_the_flag_home_is_worth_more_and_more():
    env = CommanderEnv(TEAM_RED)
    env.reset(SCRIPTED.setup)
    match, worth = env.match, []
    server = match.server
    pid = next(p.pid for p in server.gs.players.values() if p.team == TEAM_RED)
    flag = next(iter(server.gs.flags.values()))
    for x in (0.0, -15.0, -30.0):
        flag.carried_by, flag.at_base, flag.x = pid, False, x
        worth.append(standing(match, TEAM_RED))
        assert standing(match, TEAM_BLUE) == -worth[-1]
    assert 0 < worth[0] < worth[1] < worth[2] <= 0.5


def test_style_is_small_and_kept_apart(played):
    assert set(HABITS) >= {h for s in STYLES.values() for h in s.likes}
    for team, means in played.habits.items():
        assert set(means) == set(HABITS) and all(0.0 <= v <= 1.0 for v in means.values())
    styled = rollout.play(replace(SCRIPTED, blue=Player("Blitz", style="Viper")))
    blue = styled.traces[TEAM_BLUE]
    assert np.allclose(blue.rewards, played.traces[TEAM_BLUE].rewards)
    assert not played.traces[TEAM_BLUE].style.any() and 0.1 < blue.style.sum() <= STYLES["Viper"].most


# ---------- Learning ----------
def test_imitation_learns_and_practice_changes_the_network(tmp_path, played):
    torch = pytest.importorskip("torch")
    from training.learn import Recipe, imitate, improve
    from training.net import Net

    torch.manual_seed(0)
    net = Net()
    optimiser = torch.optim.Adam(net.parameters(), 2e-3)
    data = rollout.pack(list(played.traces.values()))
    first = imitate(net, optimiser, data, size=64)["surprise"]
    for _ in range(25):
        last = imitate(net, optimiser, data, size=64)["surprise"]
    assert last < 0.6 * first

    file = tmp_path / "a.npz"
    save(file, net.weights(), {})
    me = Player("Me", str(file), style="Phalanx")
    game = Game(replace(SCRIPTED.setup, seconds=20), me, Player("Blitz"), keep=(TEAM_RED,))
    one, two = rollout.play(game), rollout.play(game)
    assert one.result == two.result  # even networks play the same match again
    data = rollout.pack([one.traces[TEAM_RED]])
    before = net.weights()
    log = improve(net, optimiser, data, Recipe(rounds=1, size=64))
    assert log["change"] < 0.05 and any(not np.allclose(before[k], v) for k, v in net.weights().items())


def test_practice_finds_what_pays():
    """A made-up game in which hunting pays and nothing else does."""
    torch = pytest.importorskip("torch")
    from game.commander.features import View
    from training.learn import Recipe, improve
    from training.net import Net

    torch.manual_seed(1)
    net, dice = Net(), np.random.default_rng(1)
    optimiser = torch.optim.Adam(net.parameters(), 1e-3)
    hunting = []
    for _ in range(25):
        weights, trace = net.weights(), rollout.Trace()
        for _ in range(256):
            view = View((1, 2), dice.random((2, MATE), np.float32), dice.random((2, ENEMY), np.float32), np.ones(WHOLE, np.float32))
            outputs, value = run(weights, view)
            may_keep = np.zeros(2, bool)
            actions, likely = choose(outputs, may_keep, dice)
            for kept, new in ((trace.views, view), (trace.actions, actions), (trace.may_keep, may_keep), (trace.likely, likely), (trace.values, value)):
                kept.append(new)
        share = np.array([(a[:, 1] == Job.HUNT).mean() for a in trace.actions], np.float32)
        trace.rewards, trace.style = share, np.zeros_like(share)
        hunting.append(share.mean())
        improve(net, optimiser, rollout.pack([trace], gamma=0.0), Recipe(size=128))
    assert hunting[0] < 0.4 and hunting[-1] > 0.8


def test_all_heads_have_a_place_in_the_outputs():
    assert sum(HEADS.values()) == OUTPUTS == layers(CLASSIC)["orders"][1] == 27


# ---------- Style ----------
def test_inclinations_match_the_habits_of_the_orders_given(played):
    import torch

    from training.net import Batch, Net
    from training.taste import inclinations

    data = rollout.pack(list(played.traces.values()))
    b = {k: torch.from_numpy(v) for k, v in data.items()}
    net = Net()
    outputs, _ = net(Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]))
    leaning = inclinations(outputs, b["is_bot"])
    assert set(leaning) == set(HABITS)
    # An untrained network orders everything equally often
    for habit, chance in {"rush": 1 / 3, "ambush": 1 / 3, "sides": 2 / 3, "guard": 0.1, "forward": 0.1, "escort": 0.25, "together": 1 / 3}.items():
        assert leaning[habit].mean().item() == pytest.approx(chance, abs=0.03), habit


@pytest.mark.parametrize("name", list(STYLES))
def test_every_style_pulls_a_commander_towards_what_it_likes(played, name):
    import torch

    from training.learn import Recipe, improve
    from training.net import Batch, Net
    from training.taste import head_start, taste

    torch.manual_seed(1)
    data = rollout.pack(list(played.traces.values()))
    data["likely"] = np.full(data["is_bot"].shape, -3.0, np.float32)
    data["gain"] = np.zeros_like(data["returns"])
    b = {k: torch.from_numpy(v) for k, v in data.items()}
    views = Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"])

    def enjoys(indulge, push=0.0):
        torch.manual_seed(2)
        net = Net()
        net.set_weights(head_start(net.weights(), STYLES[name].likes, push))
        if push:
            return taste(net(views)[0], b["is_bot"], STYLES[name].likes).item()
        optimiser = torch.optim.Adam(net.parameters(), 3e-3)
        for _ in range(12):
            improve(net, optimiser, data, Recipe(rounds=2, size=64, enough=1e9), STYLES[name], indulge)
        return taste(net(views)[0], b["is_bot"], STYLES[name].likes).item()

    assert enjoys(1.0) > enjoys(0.0) + 0.05  # Mirage has the least room, as three lanes are never quite apart
    assert enjoys(1.0, push=1.5) > enjoys(1.0, push=1e-9) + 0.05


# ---------- Knowing the bots ----------
def test_the_skill_columns_are_where_the_tools_look(played):
    s = CommanderEnv(TEAM_RED).reset(replace(SCRIPTED.setup, skill={"level": 0.5, "spread": 0.3}))
    view, skills = see(s), {m.pid: m.skill for m in s.bots}
    for row, pid in zip(view.mates, view.pids):
        assert row[SKILL] == pytest.approx([skills[pid].wits, skills[pid].aim, skills[pid].eyes])
    blind = rollout.Blind("Test", _weights(), mirror=False).look(s)
    assert np.ptp(blind.mates[:, SKILL], axis=0).max() < 1e-6 and np.allclose(blind.mates[:, :10], view.mates[:, :10])
    assert np.allclose(blind.mates[:, SKILL].mean(axis=0), view.mates[:, SKILL].mean(axis=0))


def test_skill_use_shows_what_depends_on_skill(played):
    from training.skill_use import WHAT, compare

    weights = {k: np.zeros_like(v) for k, v in _weights().items()}
    # One path through the network, from aim to hunting
    for name, into, to in (("mate1", SKILL.start + 1, 0), ("mate2", 0, 0), ("bot1", 0, 0), ("orders", 0, HEADS["keep"] + Job.HUNT)):
        weights[f"{name}.weight"][to, into] = 1.5
    views = played.traces[TEAM_RED].views
    aim, eyes = compare(weights, views, WHAT["aim"]), compare(weights, views, WHAT["eyes"])
    assert aim["hunt"][1] > aim["hunt"][0] + 0.2 and aim["flag"][1] < aim["flag"][0]
    assert eyes["hunt"][0] == pytest.approx(eyes["hunt"][1])


def test_the_log_remembers_everything_unusual_about_a_player(played):
    from training import journal

    game = Game(SCRIPTED.setup, Player("A", "a.npz", "Viper", 0.5, blind=True), Player("Blitz"))
    entry = journal.match_entry(replace(played, game=game))
    assert entry["blue"] == {"name": "Blitz"}
    assert (journal.game_of(entry).red, journal.game_of(entry).blue) == (game.red, game.blue)


def test_better_bots_learn_to_rush_and_take_the_flag():
    import torch

    from training.learn import Recipe, improve
    from training.net import Net
    from training.skill_use import compare
    from training.taste import WELL_STAFFED
    from game.commander.features import View

    torch.manual_seed(3)
    dice, trace = np.random.default_rng(3), rollout.Trace()
    for _ in range(256):
        trace.views.append(View((1, 2, 3), dice.random((3, MATE), np.float32), dice.random((3, ENEMY), np.float32), np.ones(WHOLE, np.float32)))
        trace.actions.append(np.zeros((3, len(HEADS)), np.int64))
        trace.may_keep.append(np.ones(3, bool))
        trace.likely.append(np.full(3, np.log(0.5), np.float32))
        trace.values.append(0.0)
    trace.rewards = trace.style = np.zeros(256, np.float32)
    net = Net()
    optimiser = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(12):
        log = improve(net, optimiser, rollout.pack([trace]), Recipe(size=128, enough=1e9, effort=0.0))
    assert WELL_STAFFED - 0.05 < log["staffing"] < WELL_STAFFED + 0.1  # a habit, and not a rule
    now = compare(net.weights(), trace.views)
    assert now["rush"][1] > now["rush"][0] + 0.1 and now["flag"][1] > now["flag"][0] + 0.05
    assert now["go ahead"][1] < now["go ahead"][0]
