"""Robots that have learned what to do in a fight."""
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from game import duel as D
from game.constants import TEAM_BLUE, TEAM_RED
from game.duel import Fight, Move, Trigger


def _weights(move=Move.USUAL, trigger=Trigger.USUAL, whom=50.0):
    """Return a network that always likes the same."""
    w = {f"{n}.{part}": np.zeros((out, into) if part == "weight" else (out,), np.float32) for n, (into, out) in D.LAYERS.items() for part in ("weight", "bias")}
    lean = np.zeros(D.SAME + 1, np.float32)
    lean[move], w["trigger.bias"][trigger] = 50.0, 50.0
    return {**w, "lean": lean, "whom": np.array([whom], np.float32)}


def _fight(seed=1, moves=6, foes=3):
    dice = np.random.default_rng(seed)
    f = Fight(*(dice.normal(size=s).astype(np.float32) for s in ((D.ME,), (4, D.MATE), (foes, D.FOE), (moves, D.MOVE))))
    for rows in f[1:]:
        rows[:, -1] = 1.0
    f.foes[:, D.IN_VIEW], f.foes[:, D.WHOM] = 1.0, np.arange(foes) == 0
    f.foes[-1, D.IN_VIEW] = 0.0
    f.moves[:, :len(Move)] = np.eye(len(Move), dtype=np.float32)[np.arange(moves) % len(Move)]
    f.moves[:, D.SAME] = 0.0
    return f


def test_a_mirror_image_of_a_mirror_image_is_the_fight():
    for name, rows in zip(Fight._fields, _fight()):
        assert np.array_equal(D.mirrored(name, D.mirrored(name, rows)), rows) and not np.array_equal(D.mirrored(name, rows), rows)


def test_the_network_for_training_is_the_same_and_takes_no_side():
    torch = pytest.importorskip("torch")
    from training.duel_net import DuelNet
    from training.fights import duel_arrays

    torch.manual_seed(3)
    net, fight = DuelNet(), _fight()
    for name in ("score", "target", "trigger"):
        torch.nn.init.normal_(getattr(net, name).weight)
    w = net.weights()
    scores, targets, triggers, value = D.run(w, fight)
    mirror = Fight(*(D.mirrored(name, rows) for name, rows in zip(Fight._fields, fight)))
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(D.run(w, mirror), (scores, targets, triggers, value)))
    logs = lambda x: x - np.log(np.exp(x - x.max()).sum()) - x.max()  # noqa: E731
    rows = [(fight, (2, 1, 1), 0.0, 0.0, 0.0, 0.0), (_fight(2, 4, 1), (3, -1, 0), 0.0, 0.0, 0.0, 0.0)]
    likely, _, values = net.judged({k: torch.from_numpy(v) for k, v in duel_arrays(rows).items()})
    assert likely[0].item() == pytest.approx(logs(scores)[2] + logs(targets[:2])[1] + logs(triggers[1])[1], abs=1e-2)  # half precision
    assert values[0].item() == pytest.approx(value, abs=1e-2)
    assert likely[1].item() == pytest.approx(logs(D.run(w, rows[1][0])[0])[3], abs=1e-2)


def test_what_it_says_was_likely_is_what_the_network_says():
    team = D.Duellists(_weights(), SimpleNamespace(surroundings=object()), seed=1)
    team.weights["lean"][:] = 0.0
    told = []
    team.note = lambda *a: told.append(a)
    move, whom, trigger = team.choose(4, _fight())
    assert told[0][2] == (move, whom, int(trigger)) and whom == 0 and told[0][3] == pytest.approx(math.log(1 / 6), abs=1e-3)


def test_networks_come_back_as_they_were_saved(tmp_path):
    from game import fighter

    D.save(tmp_path / "a.npz", _weights(Move.HIDE), {})
    assert np.array_equal(D.load(tmp_path / "a.npz")["lean"], _weights(Move.HIDE)["lean"])
    with pytest.raises(ValueError, match="duels"):
        fighter.load(tmp_path / "a.npz")


def _play(duels, seconds=12.0, look=None, arena="crossroads"):
    from game.commander.desk import make_commander
    from training.match import Match, Setup

    match = Match(Setup(arena, make_commander("Comet", 1, True), make_commander("Viper", 2, True), 4, seconds, 4, duels=duels, pauses=False))
    result = match.run(None if look is None else lambda: look(match))
    return match, result


def test_whoever_always_does_as_usual_plays_exactly_as_without_it(monkeypatch):
    import server

    monkeypatch.setattr(server, "make_duellists", lambda chosen, nav, dice: D.make_duellists(chosen, nav, random.Random(1)))  # or the match's own dice fall differently

    def paths(duels):
        spots = []
        _play(duels, 20.0, lambda m: spots.append([(p.x, p.y, p.yaw_rad, p.health) for p in m.server.gs.players.values()]))
        return spots

    usual = _weights()
    assert paths({"red": usual, "blue": usual, "warmth": 0.0}) == paths(None)


def _ways(move, arena="crossroads"):
    """Return how robots with someone in view went, as the cosine of the angle to the nearest of them, and how fast."""
    out = []

    def look(match):
        for pid, brain in match.server.bot_brains.items():
            p, seen = match.server.gs.players[pid], brain.last_visible
            if match.server.game_mode.phase != "live" or not p.alive or not seen or brain.duel.move is not move or not p.on_ground:
                continue
            e = min(seen, key=lambda e: math.dist((e.x, e.y), (p.x, p.y)))
            speed, away = math.hypot(p.vx, p.vy), math.dist((e.x, e.y), (p.x, p.y))
            out.append((((e.x - p.x) * p.vx + (e.y - p.y) * p.vy) / max(1e-6, speed * away), speed))

    w = _weights(move)
    _play({"red": w, "blue": w, "warmth": 0.0}, 25.0, look, arena)
    return np.array(out)


def test_robots_move_as_it_says():
    still, push, back, side = (_ways(m) for m in (Move.STOP, Move.PUSH, Move.BACK, Move.SIDE))
    assert np.median(still[:, 1]) < 0.5
    assert np.median(push[:, 0]) > 0.9 and np.median(back[:, 0]) < -0.9 and np.median(np.abs(side[:, 0])) < 0.4


def test_robots_find_a_place_to_hide():
    from game.bot_vision import open_between

    found, wrong = 0, 0

    def look(match):
        nonlocal found, wrong
        nav = match.server.nav
        for pid, brain in match.server.bot_brains.items():
            duel = brain.duel
            if duel.move is Move.HIDE and brain.last_visible and duel._thought == duel._last_seen:
                found += 1
                spot = (*duel._spot, match.server.gs.players[pid].z)
                wrong += any(open_between(nav.solid, nav.cube, (e.x, e.y, e.z + 0.6), spot) for e in brain.last_visible) and duel._until - duel._thought > 0.19

    w = _weights(Move.HIDE)
    _play({"red": w, "blue": w, "warmth": 0.0}, 25.0, look)
    assert found > 20 and wrong < 0.1 * found


def test_it_has_only_so_long_to_itself(monkeypatch):
    monkeypatch.setattr(D, "PATIENCE", 0.3)  # fights are short
    longest, since = 0.0, {}

    def look(match):
        nonlocal longest
        for pid, brain in match.server.bot_brains.items():
            if brain.duel.move is Move.STOP:
                longest = max(longest, match.elapsed - since.setdefault(pid, match.elapsed))
            else:
                since.pop(pid, None)

    w = _weights(Move.STOP)
    _play({"red": w, "blue": w, "warmth": 0.0}, 40.0, look)
    assert 0.2 < longest < 0.3 + D.HOLD + 0.1


def test_robots_hold_fire_when_it_says():
    def shots(trigger):
        w, fired = _weights(trigger=trigger), []
        _play({"red": w, "blue": w, "warmth": 0.0}, 20.0, lambda m: fired.append(sum(p.shots_per_mag - p.shots_remaining for p in m.server.gs.players.values())))
        return max(fired)

    assert shots(Trigger.USUAL) > 5 and shots(Trigger.HOLD) <= 1  # an order may have one shoot at a place


def test_without_it_nothing_is_different():
    assert all(b.duel is None for b in _play(None, 0.5)[0].server.bot_brains.values())
    assert D.make_duellists(None, None, random) == {TEAM_RED: None, TEAM_BLUE: None}


def test_what_one_team_is_rewarded_for_the_other_loses():
    from training.fights import DuelRecord
    from training.match import Match, Setup

    w = _weights()
    match = Match(Setup("crossroads", "Comet", "Comet", 4, 30.0, 4, duels={"red": w, "blue": w}, pauses=False))
    record = DuelRecord(match, (TEAM_RED, TEAM_BLUE))
    result = match.run(record.look)
    record._end_round()
    assert sum(result.tags) > 0 and abs(sum(record._own.values())) < 1e-9 and max(record._own.values()) > 0
    assert all(len(life.stood) == len(life.rows) + 1 for life in record._lives.values())
    lesson = record.pack(TEAM_RED, np.random.default_rng(1))
    assert len(lesson["gain"]) > 20 and np.isfinite(lesson["gain"]).all() and set(lesson["trigger"]) == {0}


def test_it_learns_what_pays():
    torch = pytest.importorskip("torch")
    from training.duel_net import DuelNet
    from training.fighter_net import FighterRecipe, improve_fighter
    from training.fights import duel_arrays

    torch.manual_seed(1)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    net, fights = DuelNet(), [_fight(i) for i in range(400)]
    optimiser = torch.optim.Adam(net.parameters(), 6e-3)
    log = {}
    for _ in range(8):
        rows, team = [], D.Duellists(net.weights(), SimpleNamespace(surroundings=object()), seed=1)
        team.note = lambda pid, fight, chosen, likely, value: rows.append((fight, chosen, likely, value))
        for f in fights:
            team.choose(0, f)
        good = [float(f.moves[c[0], Move.HIDE]) + float(c[1] == 1) for f, c, _, _ in rows]  # hide, and shoot at the other one
        log = improve_fighter(net, optimiser, duel_arrays([(*r, g, g) for r, g in zip(rows, good)]), FighterRecipe(size=128, enough=1.0))
    torch.set_num_threads(threads)
    assert log["moves"]["hide"] > 0.2 and log["others"] > 0.2 and log["choices"] == 400


def test_robots_that_are_out_see_nobody_and_choose_nothing():
    chosen, saw, since = [], [], {}

    def look(match):
        players = match.server.gs.players
        for team in match.server.duellists.values():
            team.note = lambda pid, *rest: chosen.append(players[pid].alive)
        for pid, brain in match.server.bot_brains.items():
            if players[pid].alive:
                since.pop(pid, None)
            elif match.elapsed - since.setdefault(pid, match.elapsed) > 0.2:
                saw.append(bool(brain.last_visible))

    w = _weights()
    match, result = _play({"red": w, "blue": w}, 40.0, look)
    assert sum(result.tags) > 0 and len(saw) > 20 and not any(saw)
    assert len(chosen) > 50 and all(chosen)


def test_the_page_shows_what_an_agent_is_worth(tmp_path):
    from training import report, situations
    from training.fights import DUEL_SIZES

    fights = [_fight(i) for i in range(30)]
    np.savez(tmp_path / situations.FILE, me=np.stack([f.me for f in fights]),
             **{name: np.stack([np.pad(getattr(f, name), ((0, most - len(getattr(f, name))), (0, 0))) for f in fights]) for name, most in DUEL_SIZES.items()})
    D.save(tmp_path / "weights" / "duel-0003.npz", _weights(Move.HIDE), {})
    (tmp_path / "duel.jsonl").write_text('{"round":1,"hours":0.1,"update":3,"choices":9,"moves":{"hide":0.2},"others":0.1,"held":0.0}\n')
    match = {"round": 1, "arena": "bearpit", "red": {"name": "Comet"}, "blue": {"name": "Viper", "file": "v"}, "tags": [6, 2]}
    has, nobody = ["a", "a"], {}
    matches = [{**match, "duels": ["a", ""], "captures": [3, 1]}, {**match, "duels": ["", "a"], "captures": [1, 3], "tags": [2, 6]},
               {**match, "duels": has, "captures": [4, 1]}, {**match, **nobody, "captures": [1, 3]}]
    got = report._agent(tmp_path, "duel", matches, {1: 0.1})
    assert got["now"]["won"] == [0.75, 0.0, 2] and got["now"]["out"][0] == 0.75 and got["active"]
    assert got["rush"]["with"][0] == 0.8 and got["rush"]["without"][0] == 0.25
    now, first, n = got["situations"]["Any fight"]["hide"]
    assert now > 0.99 > 0.5 > first and n == 30
    assert report._agent(tmp_path, "fighter", matches, {1: 0.1}) is None
