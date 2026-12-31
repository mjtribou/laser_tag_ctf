"""Commanders that know the arena spot by spot, and bots that carry out their finer orders."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from game.commander.orders import Fire, Job, Lane, Order, Stance
from game.commander.point_features import POINTS
from game.commander.policy import layers, run, save
from game.commander.spot_features import HEADS, SPOTS, WAITS, moving, to_order
from game.commander.spot_policy import learn_map, read
from training.maps import pack_maps, spot_map
from training.match import CommanderEnv, Match, Setup
from training.rollout import Game, Player, pack, play
from training.upgrade import upgrade

SETUP = Setup("bearpit", seed=2, seconds=20.0, per_team=4, to_win=5, pauses=False)


def _plain(seed=0):
    dice, out = np.random.default_rng(seed), {}
    for name, (into, to) in layers(POINTS).items():
        out[f"{name}.weight"], out[f"{name}.bias"] = (dice.normal(size=(to, into)) * 0.2).astype(np.float32), np.zeros(to, np.float32)
    return out


def _loud(seed=0):
    """A network with a map whose new parts all have something to say."""
    dice, w = np.random.default_rng(seed), upgrade(_plain(seed))
    for name in ("told", "goto", "eye", "from"):
        w[f"{name}.weight"] = (dice.normal(size=w[f"{name}.weight"].shape) * 0.2).astype(np.float32)
    w["orders.weight"] *= 0.02  # so that all orders come up
    w["orders.bias"] *= 0.0
    w["pull.weight"][0] = (-1.5, -0.7, 0.6)
    return w


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    file = tmp_path_factory.mktemp("nets") / "Loud.npz"
    save(file, _loud(), {"name": "Loud"}, SPOTS)
    return play(Game(SETUP, Player("Loud", str(file)), Player("Loud2", str(file)), keep=(0, 1)))


# ---------- The map ----------
def test_the_map_covers_the_arena_and_knows_what_sees_what():
    m = spot_map("bearpit")
    cells = np.array([m.nav.point(c) for c in m.nav.reachable])
    assert max(np.linalg.norm(m.places - c, axis=1).min() for c in cells[::20]) < 8.0
    assert (m.walk < 2.5 * m.length).all() and np.allclose(np.diag(m.walk), 0.0)
    straight = np.linalg.norm(m.places[:, None, :2] - m.places[None, :, :2], axis=2)
    assert (m.walk >= straight - 1.5).all()  # there are no portals here
    assert 0.02 < m.see.mean() < 0.2 and (m.see_low.sum() <= m.see.sum())
    seen = m.see > 0
    assert (seen == seen.T).mean() > 0.98  # nearly: eyes and bodies are not at the same height
    assert not m.outlook.diagonal().any() and (m.own.sum(axis=1) > 0).all() and (m.pull <= 0).all()


def test_swapping_the_ends_swaps_what_is_known_about_them():
    m = spot_map("bearpit")
    plain, mirrored = m.told(False), m.told(True)
    assert np.allclose(plain[:, 1], -mirrored[:, 1]) and np.allclose(plain[:, 6], mirrored[:, 7]) and np.allclose(plain[:, 8], mirrored[:, 9])
    assert np.array_equal(m.told(False), plain)


def test_both_teams_find_the_same_spots():
    m = spot_map("bearpit")
    for spot in (0, 40, 159):
        (rx, ry, rz), (bx, by, bz) = m.stand(0, spot), m.stand(1, spot)
        assert (rx, ry, rz) == (-bx, by, bz)
    assert len({m.stand(0, 7, turn) for turn in range(4)}) == 4


# ---------- The network ----------
def test_an_upgraded_commander_thinks_as_before():
    s = CommanderEnv(0).reset(replace(SETUP, red="none", blue="none"))
    old, spots = _plain(), s.ground.spots
    before, value = run(old, POINTS.see(s))
    view, new = SPOTS.see(s), upgrade(old)
    after = read(new, view, spots, learn_map(new, spots, False))
    n = POINTS.outputs
    assert np.allclose(after.outputs[:, :n], before, atol=1e-5) and after.value == pytest.approx(value, abs=1e-5)
    assert (np.argmax(after.outputs[:, n:n + len(WAITS)], axis=1) == 0).all()


def test_learning_and_the_game_run_the_same_network_with_a_map(played):
    torch = pytest.importorskip("torch")
    from training.learn import Recipe, _batches, _look, improve
    from training.net import MapNet

    data = pack(list(played.traces.values()))
    net = MapNet()
    net.set_weights(_loud())
    for b in _batches(data, 10**6):
        with torch.no_grad():
            likely, _, values, _ = _look(net, b)
        assert torch.allclose(likely * b["is_bot"], b["likely"] * b["is_bot"], atol=1e-4)
    before = net.weights()
    improve(net, torch.optim.Adam(net.parameters(), 1e-3), data, Recipe(rounds=1))
    after = net.weights()
    assert [k for k in before if np.array_equal(before[k], after[k])] == ["pull.bias"]


def test_what_changes_is_the_same_one_by_one_and_together(played):
    views = [v for t in played.traces.values() for v in t.views]
    packed = pack_maps(views)
    for i in (0, len(views) // 2, len(views) - 1):
        v = views[i]
        assert np.allclose(packed["moving"][i], moving(spot_map(v.arena), v.at, v.bound, v.foes, v.fresh, v.flags))


# ---------- Orders ----------
def test_choices_become_finer_orders():
    column = {name: i for i, name in enumerate(HEADS)}
    action = [0] * (len(HEADS) + 2)
    action[column["job"]], action[column["when"]], action[column["eyes"]], action[column["fire"]] = int(Job.GO), 2, 1, int(Fire.HOLD)
    action[-2:] = 17, 44
    order = to_order(action, None, now=100.0)
    assert (order.job, order.spot, order.watch, order.at, order.fire) == (Job.GO, 17, 44, 108.0, Fire.HOLD)
    action[column["job"]] = int(Job.HUNT)
    order = to_order(action, None, now=100.0)
    assert (order.spot, order.watch, order.at) == (-1, -1, 0.0)
    action[0] = 1
    assert to_order(action, order, now=105.0) is order


def test_commanders_use_what_they_were_given(played):
    for trace in played.traces.values():
        given = np.concatenate(trace.actions)
        assert given.shape[1] == len(HEADS) + 2 and len(set(given[:, -2])) > 5
        outlook = spot_map("bearpit").outlook
        assert all(w < 0 or outlook[s, w] for s, w in given[:, -2:])


class Precise:
    """Sends everyone to a spot of their own, to be there at a certain time and watch another."""

    name, plan = "Precise", ""

    def __init__(self, fire=Fire.FREE):
        self.fire, self.sent = fire, {}

    def reset(self):
        pass

    def decide(self, s):
        if self.sent:
            return {}
        spots, dice = s.ground.spots, np.random.default_rng(1)
        home = spots.nearest(s.bots[0].spot)
        near = [i for i in range(len(spots.places)) if 12.0 < spots.walk[home, i] < 35.0 and spots.outlook[i].any()]
        for m, spot in zip(s.bots, dice.permutation(near)):
            watch = int(dice.choice(np.flatnonzero(spots.outlook[spot])))
            place = s.ground.nearest_place(*(float(v) for v in spots.places[spot][:2]))
            self.sent[m.pid] = Order(Job.GO, place, Lane.CENTRE, Stance.STEADY, spot=int(spot), watch=watch, at=s.now + 9.0, fire=self.fire)
        return dict(self.sent)


class AtHome(Precise):
    def decide(self, s):
        return {m.pid: Order(Job.GO, 0) for m in s.bots if m.order is None}


def test_bots_arrive_on_time_where_they_were_sent_and_watch_what_they_were_told():
    precise = Precise()
    match = Match(replace(SETUP, red=precise, blue=AtHome(), seconds=13.0))
    server, came = match.server, {}
    with match.world():
        while not match.over:
            match.tick()
            for pid, order in precise.sent.items():
                p = server.gs.players[pid]
                if pid not in came and math.dist((p.x, p.y), server.commander_desk.ground.stand(p.team, order, 0)[:2]) < 1.5:
                    came[pid] = match.clock - order.at
    assert len(came) == 4 and all(abs(late) < 1.2 for late in came.values()), came
    for pid, order in precise.sent.items():
        p = server.gs.players[pid]
        x, y, _ = server.commander_desk.ground.spots.stand(p.team, order.watch)
        off = (math.atan2(-(x - p.x), y - p.y) - p.yaw_rad + math.pi) % (2 * math.pi) - math.pi
        assert abs(math.degrees(off)) < 15.0


@pytest.mark.parametrize("fire, shoots", [(Fire.FREE, False), (Fire.COVER, True)])
def test_covering_fire_does_not_wait_for_an_enemy_and_keeps_some_shots(fire, shoots):
    match = Match(replace(SETUP, red=Precise(fire), blue=AtHome(), seconds=14.0))
    left = []
    with match.world():
        while not match.over:
            match.tick()
            left.append(min(p.shots_remaining for p in match.server.gs.players.values() if p.team == 0))
    assert (min(left) < 20) == shoots and min(left) >= 6


def test_holding_fire_until_it_is_time_or_they_are_found_out():
    from types import SimpleNamespace

    from game.bot_ai import AStarBotBrain

    brain = AStarBotBrain(0, (-40, 0, 0), (40, 0, 0))
    me = SimpleNamespace(x=0.0, y=0.0, z=1.0, yaw_rad=0.0)
    away = SimpleNamespace(x=0.0, y=20.0, z=1.0, yaw_rad=0.0, carrying_flag=None)  # looks the other way
    for order, held in ((Order(fire=Fire.FREE), False), (Order(fire=Fire.CLOSE), True), (Order(fire=Fire.HOLD), True),
                        (Order(fire=Fire.HOLD, at=9.0), False), (Order(fire=Fire.HOLD, at=11.0), True)):
        brain.order = order
        assert brain._holds_fire(me, away, 20.0, 10.0) == held, order
        assert not brain._holds_fire(me, SimpleNamespace(**{**vars(away), "yaw_rad": math.pi}), 20.0, 10.0)  # looks at me


# ---------- The league ----------
@pytest.mark.timeout(240)  # it takes long, and longer on a busy computer
def test_a_league_goes_on_with_the_commanders_of_another(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from training.crew import Crew
    from training.league import League, Plan
    from training.learn import Recipe
    from training.plan import KINDS

    for kind in ("spots", "plans"):
        monkeypatch.setitem(KINDS, kind, replace(KINDS[kind], seconds=40.0))  # these matches only have to be played
    old = League(tmp_path / "old", Plan(), Recipe(), kind="rounds")
    old.begin(None)
    old.graduate()
    old.save()
    new = League(tmp_path / "new", Plan(matches=4), Recipe(rounds=1), kind="spots")
    new.take_over(tmp_path / "old")
    assert [x.name for x in new.state.learners] == ["Viper", "Mantis", "Phalanx", "Mirage"] and "Viper-old" in {p["name"] for p in new.state.past}
    with Crew(2, kind=None) as crew:
        new.round(crew)
        new.learn()
    log = [json.loads(line) for line in (tmp_path / "new" / "updates.jsonl").read_text().splitlines()]
    assert log and {"timed", "watching", "fire_hold"} <= set(log[0]["finer"])
    again = League(tmp_path / "new", Plan(), Recipe(), kind="spots")
    assert again.state.round == 1 and len(again.nets) == 4
    third = League(tmp_path / "third", Plan(), Recipe(), kind="spots")  # these have a map already
    third.take_over(tmp_path / "new")
    assert all((third.nets[n].weights()[k] == v).all() for n, net in again.nets.items() for k, v in net.weights().items())
    planners = League(tmp_path / "planners", Plan(matches=4), Recipe(rounds=1), kind="plans")  # and these make plans as well
    planners.take_over(tmp_path / "new")
    with Crew(2, kind=None) as crew:
        planners.round(crew)
        planners.learn()
    assert planners.state.round == 1 and "Viper-old" in {p["name"] for p in planners.state.past}
    calm = League(tmp_path / "calm", Plan(), Recipe(), kind="spots")
    calm.take_over(tmp_path / "new", steady=6.0)
    more = calm.nets["Viper"].weights()["orders.bias"] - third.nets["Viper"].weights()["orders.bias"]
    assert np.flatnonzero(more).tolist() == [1] and more[1] == pytest.approx(6.0, abs=1e-4)
    assert {"Viper-old", "Viper-old-old"} <= {p["name"] for p in third.state.past} | {f"{p['name']}-old" for p in new.state.past}
    assert all((tmp_path / "third" / "olds" / p["file"].split("/")[-1]).exists() for p in third.state.past)
