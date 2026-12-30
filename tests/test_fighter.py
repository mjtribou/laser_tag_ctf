"""Robots that have learned where to look, and when to walk."""
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from game import fighter as F
from game.constants import TEAM_BLUE, TEAM_RED
from game.fighter import Look, Pace, Scene, Surroundings


def _weights(**changes):
    """Return a network that has nothing against anything, but for what it is told to like."""
    w = {f"{n}.{part}": np.zeros((out, into) if part == "weight" else (out,), np.float32) for n, (into, out) in F.LAYERS.items() for part in ("weight", "bias")}
    return {**w, "lean": np.zeros(len(Look), np.float32), **changes}


def _likes(look, pace=Pace.USUAL):
    lean, bias = np.zeros(len(Look), np.float32), np.zeros(len(Pace), np.float32)
    lean[look], bias[pace] = 50.0, 50.0
    return _weights(lean=lean, **{"pace.bias": bias})


def _nav(*walls):
    return SimpleNamespace(cube=1.0, solid={(x, y, 0) for x in range(-20, 21) for y in range(-20, 21)} | set(walls))


def test_corners_are_where_someone_may_step_out():
    wall = [(x, 5, z) for x in range(-20, 3) for z in (1, 2)]  # ahead, and open to the right of x = 3
    far, corners = Surroundings(_nav(*wall)).at((0.5, 0.5, 2.4))
    assert far[0] == pytest.approx(4.5, abs=0.2) and far[F.RAYS // 2] == F.FAR
    assert corners[0][:2] == pytest.approx((3.3, 5.3), abs=0.8)


def test_a_long_wall_has_no_corners():
    wall = [(x, 2, z) for x in range(-20, 21) for z in (1, 2)]
    corners = Surroundings(_nav(*wall)).at((0.5, 0.5, 2.4))[1]
    assert all(math.hypot(x - 0.5, y - 0.5) > 12.0 for x, y, _ in corners)


def _scene(seed=1, options=9):
    dice = np.random.default_rng(seed)
    rows = [dice.normal(size=s).astype(np.float32) for s in ((F.ME,), (4, F.MATE), (3, F.FOE), (options, F.OPTION))]
    rows[1][:, -1] = rows[2][:, -1] = 1.0
    rows[3][:, :8] = np.eye(8, dtype=np.float32)[dice.integers(0, 8, options)]
    return Scene(*rows)


def test_a_mirror_image_of_a_mirror_image_is_the_scene():
    for name, rows in zip(Scene._fields, _scene()):
        assert np.array_equal(F.mirrored(name, F.mirrored(name, rows)), rows) and not np.array_equal(F.mirrored(name, rows), rows)


def test_the_network_for_training_is_the_same_and_takes_no_side():
    torch = pytest.importorskip("torch")
    from training.fighter_net import FighterNet

    torch.manual_seed(3)
    net, scene = FighterNet(), _scene()
    torch.nn.init.normal_(net.score.weight)
    torch.nn.init.normal_(net.pace.weight)
    scores, paces, value = F.run(net.weights(), scene)
    padded = Scene(*(torch.from_numpy(np.concatenate([r, np.zeros((2, r.shape[1]), np.float32)]) if r.ndim == 2 else r)[None] for r in scene))
    real = Scene(None, *(torch.arange(len(r) + 2)[None] < len(r) for r in scene[1:]))
    theirs = net(padded, real)
    assert np.allclose(theirs[0][0, :-2].detach(), scores, atol=1e-5) and np.allclose(theirs[1][0].detach(), paces, atol=1e-5)
    assert theirs[2][0].item() == pytest.approx(value, abs=1e-5)
    mirror = Scene(*(F.mirrored(name, rows) for name, rows in zip(Scene._fields, scene)))
    assert np.allclose(F.run(net.weights(), mirror)[0], scores, atol=1e-5)


def test_networks_come_back_as_they_were_saved(tmp_path):
    F.save(tmp_path / "a.npz", _likes(Look.BEHIND), {})
    assert np.array_equal(F.load(tmp_path / "a.npz")["lean"], _likes(Look.BEHIND)["lean"])
    bad = {**_weights(), "score.weight": np.zeros((2, 2))}
    F.save(tmp_path / "b.npz", bad, {})
    with pytest.raises(ValueError, match="score"):
        F.load(tmp_path / "b.npz")


def _play(fighters, seconds=12.0, look=None):
    from training.match import Match, Setup

    match = Match(Setup("crossroads", "Comet", "Viper", 4, seconds, 4, fighters=fighters, pauses=False))
    result = match.run(None if look is None else lambda: look(match))
    return match, result


def _paths(fighters):
    spots = []
    _play(fighters, 8.0, lambda m: spots.append([(round(p.x, 4), round(p.yaw_rad, 4)) for p in m.server.gs.players.values()]))
    return spots


def test_whoever_always_does_as_usual_plays_as_without_it():
    usual = _likes(Look.USUAL)
    seen = []
    _play({"red": usual, "blue": usual}, 6.0, lambda m: seen.append([b.last_decision.name for b in m.server.bot_brains.values() if b.last_decision]))
    assert any(seen)
    match, _ = _play({"red": usual, "blue": usual, "warmth": 0.0}, 1.0)
    fighter = match.server.fighters[TEAM_RED]
    look, spot = Look.USUAL, (1.0, 2.0, 3.0)
    brain = next(b for b in match.server.bot_brains.values() if b.team == TEAM_RED)
    me = next(p for p in match.server.gs.players.values() if match.server.bot_brains[p.pid] is brain)
    assert F.Judgement(fighter)(brain, me, match.server.gs, spot, True, match.clock) == (look, spot, True)


def _facing(fighters, seconds=5.0):
    """Return how robots that are on their way faced: the cosine of the angle to where they went, for each moment and robot."""
    out = []

    def look(match):
        if match.server.game_mode.phase == "live":
            for pid, brain in match.server.bot_brains.items():
                p = match.server.gs.players[pid]
                speed = math.hypot(p.vx, p.vy)
                if p.alive and not brain.last_visible and speed > 1.0 and brain._micro_state == "":
                    out.append(((-math.sin(p.yaw_rad) * p.vx + math.cos(p.yaw_rad) * p.vy) / speed, speed))

    _play(fighters, seconds, look)
    return np.array(out)


def test_robots_look_where_it_says():
    ahead, behind = (_facing({"red": w, "blue": w}) for w in (_likes(Look.AHEAD), _likes(Look.BEHIND)))
    assert np.median(ahead[:, 0]) > 0.9 and np.median(behind[:, 0]) < -0.8


def test_robots_walk_when_it_says():
    slow, fast = (_facing({"red": w, "blue": w}) for w in (_likes(Look.USUAL, Pace.WALK), _likes(Look.USUAL, Pace.RUN)))
    assert np.quantile(slow[:, 1], 0.8) < 2.8 and np.median(fast[:, 1]) > 6.0


def test_without_it_nothing_is_different():
    assert all(b.judgement is None for b in _play(None, 0.5)[0].server.bot_brains.values())
    assert F.make_fighters(None, None, random) == {TEAM_RED: None, TEAM_BLUE: None}


def test_what_one_team_is_rewarded_for_the_other_loses():
    from training.fights import Record
    from training.match import Match, Setup

    w = _likes(Look.USUAL)
    match = Match(Setup("crossroads", "Comet", "Comet", 4, 30.0, 4, fighters={"red": w, "blue": w}, pauses=False))
    record = Record(match, (TEAM_RED, TEAM_BLUE))
    result = match.run(record.look)
    record._end_round()
    assert sum(result.tags) > 0 and abs(sum(record._own.values())) < 1e-9 and max(record._own.values()) > 0
    first = {t: next(life for life in record._lives.values() if life.team == t) for t in (TEAM_RED, TEAM_BLUE)}
    assert all(len(life.stood) == len(life.rows) + 1 for life in record._lives.values()) and len(first) == 2
    lesson = record.pack(TEAM_RED, np.random.default_rng(1))
    assert len(lesson["gain"]) > 50 and np.isfinite(lesson["gain"]).all() and set(lesson["look"]) == {0}


def test_it_learns_what_pays():
    torch = pytest.importorskip("torch")
    from training.fighter_net import FighterNet, FighterRecipe, improve_fighter
    from training.fights import arrays

    torch.manual_seed(1)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # quicker for so little, and much quicker on a busy computer
    net, dice = FighterNet(), np.random.default_rng(1)
    optimiser = torch.optim.Adam(net.parameters(), 6e-3)

    def share(look):
        w = net.weights()
        out = []
        for i in range(60):
            scores = F.run(w, scenes[i])[0]
            shares = np.exp(scores - scores.max())
            out.append((shares / shares.sum())[scenes[i].options[:, look] > 0].sum())
        return float(np.mean(out))

    scenes = [_scene(i) for i in range(400)]
    for s in scenes:
        s.options[0, :8], s.options[1, :8] = np.eye(8)[Look.USUAL], np.eye(8)[Look.CORNER]
    before = share(Look.CORNER)
    for _ in range(8):
        rows, w = [], net.weights()
        for s in scenes:
            fighter = SimpleNamespace(weights=w)
            n, likely = F._pick(F.run(fighter.weights, s)[0], 1.0, dice)
            good = float(s.options[n, Look.CORNER])
            rows.append((s, n, 0, False, likely, 0.0, good, good))
        log = improve_fighter(net, optimiser, arrays(rows), FighterRecipe(size=128, enough=1.0))
    torch.set_num_threads(threads)
    assert share(Look.CORNER) > before + 0.2 and log["choices"] == 400
