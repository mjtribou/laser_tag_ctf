"""What robots have learned to do by themselves: where to look, when to walk, and what to do in a fight."""
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from game import reflexes as R
from game.bot_ai import AStarBotBrain
from game.constants import TEAM_BLUE, TEAM_RED
from game.reflexes import LISTS, PARTS, Look, Move, Pace, Scene, Surroundings, Trigger

SHUT = SimpleNamespace(surroundings=object())  # an arena that is not looked at


def _likes(look=Look.USUAL, pace=Pace.USUAL, move=Move.USUAL, trigger=Trigger.USUAL):
    """Return a network that always likes the same."""
    w = R.blank()
    for name, kind in (("look_lean", look), ("move_lean", move), ("pace.bias", pace), ("trigger.bias", trigger)):
        w[name] = np.zeros_like(w[name])
        w[name][kind] = 50.0
    return {**w, "target_lean": np.array([50.0], np.float32)}


def _both(warmth=0.0, parts=R.IN_USE, **likes):
    w = _likes(**likes)
    return {"red": w, "blue": w, "warmth": warmth, "parts": parts}


# ---------- The arena ----------
def _nav(*walls):
    return SimpleNamespace(cube=1.0, solid={(x, y, 0) for x in range(-20, 21) for y in range(-20, 21)} | set(walls))


def test_corners_are_where_someone_may_step_out():
    wall = [(x, 5, z) for x in range(-20, 3) for z in (1, 2)]  # ahead, and open to the right of x = 3
    far, corners = Surroundings(_nav(*wall)).at((0.5, 0.5, 2.4))
    assert far[0] == pytest.approx(4.5, abs=0.2) and far[R.RAYS // 2] == R.FAR
    assert corners[0][:2] == pytest.approx((3.3, 5.3), abs=0.8)


def test_a_long_wall_has_no_corners():
    wall = [(x, 2, z) for x in range(-20, 21) for z in (1, 2)]
    corners = Surroundings(_nav(*wall)).at((0.5, 0.5, 2.4))[1]
    assert all(math.hypot(x - 0.5, y - 0.5) > 12.0 for x, y, _ in corners)


# ---------- The network ----------
def _scene(seed=1, looks=9, moves=6, foes=3, throws=0):
    dice = np.random.default_rng(seed)
    s = Scene(*(dice.normal(size=size).astype(np.float32) for size in ((R.WIDTH["me"],), *((n, R.WIDTH[name]) for name, n in (("mates", 4), ("foes", foes), ("looks", looks), ("moves", moves), ("throws", throws))))))
    for rows in s[1:]:
        rows[:, -1] = 1.0
    for rows, kinds, name in ((s.looks, 8, "look"), (s.moves, 6, "move"), (s.throws, 6, "throw")):
        rows[:, :LISTS[name]] = np.eye(LISTS[name], dtype=np.float32)[np.arange(len(rows)) % kinds]
    s.moves[:, R.SAME] = 0.0
    s.foes[:, R.IN_VIEW], s.foes[:, R.WHOM] = np.arange(foes) < foes - 1, np.arange(foes) == 0
    return s


def test_a_mirror_image_of_a_mirror_image_is_the_scene():
    for name, rows in zip(Scene._fields, _scene(throws=3)):
        assert np.array_equal(R.mirrored(name, R.mirrored(name, rows)), rows) and not np.array_equal(R.mirrored(name, rows), rows)


def _logs(x):
    return x - x.max() - np.log(np.exp(x - x.max()).sum())


def test_the_network_for_training_is_the_same_and_takes_no_side(monkeypatch):
    torch = pytest.importorskip("torch")
    from training import fights
    from training.reflex_net import ReflexNet

    monkeypatch.setitem(fights.SIZES, "throws", 5)  # as it will be
    torch.manual_seed(3)
    net, scene = ReflexNet(), _scene(throws=4)
    for name in R.LAYERS:
        if name in R.PLAIN or name.endswith("_score") or name == "trigger":
            torch.nn.init.normal_(getattr(net, name).weight)
    w = net.weights()
    assert {k: v.shape for k, v in w.items()} == {k: v.shape for k, v in R.blank().items()}
    here, there = R.run(w, scene), R.run(w, Scene(*(R.mirrored(name, rows) for name, rows in zip(Scene._fields, scene))))
    assert all(np.allclose(here.lists[k], there.lists[k], atol=1e-5) for k in here.lists) and set(here.lists) == {"look", "move", "throw", "target"}
    assert all(np.allclose(here.plain[k], there.plain[k], atol=1e-5) for k in here.plain) and np.allclose(here.triggers, there.triggers, atol=1e-5)

    # Every output there is, and then only some
    picks = {"look": 3, "pace": 2, "move": 2, "target": 1, "trigger": 1, "throw": 3, "posture": 2, "reload": 1, "stay": 3}
    quiet = _scene(2, moves=0, foes=0)
    rows = [(scene, tuple(picks[p] for p in PARTS), 0.0, 0.0, 0.0, 0.0), (quiet, tuple(4 if p == "look" else -1 for p in PARTS), 0.0, 0.0, 0.0, 0.0)]
    likely, _, values = net.judged({k: torch.from_numpy(v) for k, v in fights.arrays(rows).items()})
    theirs = sum(_logs(here.lists[p])[picks[p]] for p in LISTS) + sum(_logs(here.plain[p])[picks[p]] for p in R.PLAIN) + _logs(here.lists["target"][:2])[1] + _logs(here.triggers[1])[1]
    assert likely[0].item() == pytest.approx(theirs, abs=0.02) and values[0].item() == pytest.approx(here.value, abs=0.02)  # half precision
    assert likely[1].item() == pytest.approx(_logs(R.run(w, quiet).lists["look"])[4], abs=0.02)


def test_what_it_says_was_likely_is_what_the_network_says():
    team, told = R.Reflexes(R.blank(), SHUT, seed=1), []
    team.weights["move_lean"][:] = team.weights["target_lean"][:] = 0.0
    team.note = lambda *a: told.append(a)
    chosen = team.choose(4, _scene(), ["move", "target"])
    assert told[0][2] == tuple(chosen.get(p, -1) for p in PARTS) and set(chosen) == {"move", "target"}
    assert told[0][3] == pytest.approx(math.log(1 / 6) + math.log(1 / 2), abs=1e-3)


def test_it_decides_on_nothing_but_the_parts_in_use():
    team, told = R.Reflexes(R.blank(), SHUT, seed=1, parts=("look", "pace")), []
    team.note = lambda *a: told.append(a)
    assert set(team.choose(4, _scene(), PARTS)) == {"look", "pace"} and team.choose(4, _scene(), ["move", "target", "trigger"]) == {}
    assert len(told) == 1 and set(R.Reflexes(R.blank(), SHUT, seed=1).choose(4, _scene(), PARTS)) == set(R.IN_USE)


def test_networks_come_back_as_they_were_saved(tmp_path):
    R.save(tmp_path / "a.npz", _likes(look=Look.BEHIND), {})
    assert np.array_equal(R.load(tmp_path / "a.npz")["look_lean"], _likes(look=Look.BEHIND)["look_lean"])
    R.save(tmp_path / "b.npz", {**R.blank(), "move_score.weight": np.zeros((2, 2))}, {})
    with pytest.raises(ValueError, match="move_score"):
        R.load(tmp_path / "b.npz")


def test_an_output_that_is_added_later_begins_as_usual_and_changes_nothing_else(tmp_path):
    torch = pytest.importorskip("torch")
    from training.reflex_net import ReflexNet

    torch.manual_seed(1)
    w = ReflexNet().weights()
    R.save(tmp_path / "a.npz", {k: v for k, v in w.items() if not k.startswith("posture")}, {})
    got, scene = R.load(tmp_path / "a.npz"), _scene()
    assert np.argmax(R.run(got, scene).plain["posture"]) == R.USUAL and np.array_equal(R.run(got, scene).lists["look"], R.run(w, scene).lists["look"])


# ---------- In a match ----------
def _play(reflexes, seconds=12.0, look=None):
    from game.commander.desk import make_commander
    from training.match import Match, Setup

    match = Match(Setup("crossroads", make_commander("Comet", 1, True), make_commander("Viper", 2, True), 4, seconds, 4, reflexes=reflexes, pauses=False))
    result = match.run(None if look is None else lambda: look(match))
    return match, result


def test_whoever_always_does_as_usual_plays_exactly_as_without_it(monkeypatch):
    import server

    monkeypatch.setattr(server, "make_reflexes", lambda chosen, nav, dice: R.make_reflexes(chosen, nav, random.Random(1)))  # or the match's own dice fall differently

    def paths(reflexes):
        spots = []
        _play(reflexes, 20.0, lambda m: spots.append([(p.x, p.y, p.yaw_rad, p.health) for p in m.server.gs.players.values()]))
        return spots

    assert paths(_both()) == paths(None)


def _facing(reflexes, seconds=5.0):
    """Return how robots that are on their way faced: the cosine of the angle to where they went, for each moment and robot, and how fast they went."""
    out = []

    def look(match):
        if match.server.game_mode.phase == "live":
            for pid, brain in match.server.bot_brains.items():
                p = match.server.gs.players[pid]
                speed = math.hypot(p.vx, p.vy)
                if p.alive and not brain.last_visible and speed > 1.0 and brain._micro_state == "":
                    out.append(((-math.sin(p.yaw_rad) * p.vx + math.cos(p.yaw_rad) * p.vy) / speed, speed))

    _play(reflexes, seconds, look)
    return np.array(out)


def test_robots_look_where_it_says():
    ahead, behind = (_facing(_both(look=look)) for look in (Look.AHEAD, Look.BEHIND))
    assert np.median(ahead[:, 0]) > 0.9 and np.median(behind[:, 0]) < -0.8


def test_robots_walk_when_it_says():
    slow, fast = (_facing(_both(pace=pace)) for pace in (Pace.WALK, Pace.RUN))
    assert np.quantile(slow[:, 1], 0.8) < 2.8 and np.median(fast[:, 1]) > 6.0


def _ways(move):
    """Return how robots with someone in view went, as the cosine of the angle to the nearest of them, and how fast."""
    out = []

    def look(match):
        for pid, brain in match.server.bot_brains.items():
            p, seen = match.server.gs.players[pid], brain.last_visible
            if match.server.game_mode.phase != "live" or not p.alive or not seen or brain.reflex.move is not move or not p.on_ground:
                continue
            e = min(seen, key=lambda e: math.dist((e.x, e.y), (p.x, p.y)))
            speed, away = math.hypot(p.vx, p.vy), math.dist((e.x, e.y), (p.x, p.y))
            out.append((((e.x - p.x) * p.vx + (e.y - p.y) * p.vy) / max(1e-6, speed * away), speed))

    _play(_both(move=move), 70.0, look)  # in less there may be next to nobody to see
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
            reflex = brain.reflex
            if reflex.move is Move.HIDE and brain.last_visible and reflex._thought == reflex._last_seen:
                found += 1
                spot = (*reflex._hideout, match.server.gs.players[pid].z)
                wrong += any(open_between(nav.solid, nav.cube, (e.x, e.y, e.z + 0.6), spot) for e in brain.last_visible) and reflex._until - reflex._thought > 0.19

    _play(_both(move=Move.HIDE), 25.0, look)
    assert found > 20 and wrong < 0.1 * found


def test_it_has_only_so_long_to_itself(monkeypatch):
    monkeypatch.setattr(R, "PATIENCE", 0.3)  # fights are short
    longest, since = 0.0, {}

    def look(match):
        nonlocal longest
        for pid, brain in match.server.bot_brains.items():
            if brain.reflex.move is Move.STOP:
                longest = max(longest, match.elapsed - since.setdefault(pid, match.elapsed))
            else:
                since.pop(pid, None)

    _play(_both(move=Move.STOP), 40.0, look)
    assert 0.2 < longest < 0.3 + R.BUSY + 0.1


def test_robots_hold_fire_when_it_says(monkeypatch):
    monkeypatch.setattr(AStarBotBrain, "_covers", lambda *_: False)  # nor shoot at a place because they were told to

    def shots(trigger, parts=R.IN_USE):
        fired = []
        _play(_both(trigger=trigger, parts=parts), 20.0, lambda m: fired.append(sum(p.shots_per_mag - p.shots_remaining for p in m.server.gs.players.values())))
        return max(fired)

    assert shots(Trigger.USUAL) > 5 and shots(Trigger.HOLD) == 0
    assert shots(Trigger.HOLD, parts=("look", "pace")) > 5


def test_without_it_nothing_is_different():
    assert all(b.reflex is None for b in _play(None, 0.5)[0].server.bot_brains.values())
    assert R.make_reflexes(None, None, random) == {TEAM_RED: None, TEAM_BLUE: None}


def test_robots_that_are_out_see_nobody_and_choose_nothing():
    chosen, saw, since = [], [], {}

    def look(match):
        players = match.server.gs.players
        for team in match.server.reflexes.values():
            team.note = lambda pid, *rest: chosen.append(players[pid].alive)
        for pid, brain in match.server.bot_brains.items():
            if players[pid].alive:
                since.pop(pid, None)
            elif match.elapsed - since.setdefault(pid, match.elapsed) > 0.2:
                saw.append(bool(brain.last_visible))

    match, result = _play(_both(1.0), 40.0, look)
    assert sum(result.tags) > 0 and len(saw) > 20 and not any(saw)
    assert len(chosen) > 50 and all(chosen)


# ---------- Learning ----------
def test_what_one_team_is_rewarded_for_the_other_loses():
    from training.fights import KEEP, Record
    from training.match import Match, Setup

    match = Match(Setup("crossroads", "Comet", "Comet", 4, 30.0, 4, reflexes=_both(1.0), pauses=False))
    record = Record(match, (TEAM_RED, TEAM_BLUE))
    result = match.run(record.look)
    record._end_round()
    assert sum(result.tags) > 0 and abs(sum(record._own.values())) < 1e-9 and max(record._own.values()) > 0
    assert all(len(life.stood) == len(life.rows) + 1 for life in record._lives.values())
    lesson = record.pack(TEAM_RED, np.random.default_rng(1))
    look, move, target = (lesson["picks"][:, PARTS.index(p)] for p in ("look", "move", "target"))
    assert np.isfinite(lesson["gain"]).all() and 0 < lesson["busy"].sum() <= KEEP[True] and (lesson["busy"] == 0).sum() == KEEP[False]
    assert set(look) == {-1, 0} and set(move[lesson["busy"] == 0]) == {-1} and (target >= 0).any()


def test_it_learns_what_pays():
    torch = pytest.importorskip("torch")
    from training.fights import arrays
    from training.reflex_net import ReflexNet, ReflexRecipe, improve

    torch.manual_seed(1)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # quicker for so little, and much quicker on a busy computer
    net = ReflexNet()
    scenes = [_scene(i, looks=0) if i % 2 else _scene(i, moves=0, foes=0) for i in range(500)]
    optimiser = torch.optim.Adam(net.parameters(), 6e-3)
    log, look, move, target = {}, *(PARTS.index(p) for p in ("look", "move", "target"))
    for _ in range(8):
        rows, team = [], R.Reflexes(net.weights(), SHUT, seed=1)
        team.note = lambda pid, *row: rows.append(row)
        for s in scenes:
            team.choose(0, s, ["move", "target", "trigger"] if len(s.moves) else ["look"])
        good = [float(s.moves[p[move], Move.HIDE]) + float(p[target] == 1) if len(s.moves) else float(s.looks[p[look], Look.CORNER]) for s, p, _, _ in rows]
        log = improve(net, optimiser, arrays([(*r, g, g) for r, g in zip(rows, good)]), ReflexRecipe(size=128, enough=1.0))
    torch.set_num_threads(threads)
    assert log["looks"]["corner"] > 0.2 and log["moves"]["hide"] > 0.2 and log["others"] > 0.2 and log["choices"] == 500 and log["in_fights"] == 250


def test_the_page_shows_what_an_agent_is_worth(tmp_path):
    from training import report, situations

    situations.write(tmp_path / situations.FILE, [_scene(i, looks=0) for i in range(30)] + [_scene(i, moves=0, foes=0) for i in range(25)])
    R.save(tmp_path / "weights" / "reflex-0003.npz", _likes(move=Move.HIDE, look=Look.BEHIND), {})
    (tmp_path / "reflex.jsonl").write_text('{"round":1,"hours":0.1,"update":3,"choices":9,"moves":{"usual":0.7,"hide":0.2},"looks":{"usual":0.9},"paces":{"walk":0.1},"others":0.1,"held":0.0}\n')
    match = {"round": 1, "arena": "bearpit", "red": {"name": "Comet"}, "blue": {"name": "Viper", "file": "v"}, "tags": [6, 2]}
    matches = [{**match, "reflexes": ["a", ""], "captures": [3, 1]}, {**match, "reflexes": ["", "a"], "captures": [1, 3], "tags": [2, 6]},
               {**match, "reflexes": ["a", "a"], "captures": [4, 1]}, {**match, "captures": [1, 3]}]
    got = report._agent(tmp_path, "reflex", matches, {1: 0.1})
    assert got["now"]["won"] == [0.75, 0.0, 2] and got["now"]["out"][0] == 0.75 and got["active"]
    assert got["rush"]["with"][0] == 0.8 and got["rush"]["without"][0] == 0.25
    assert got["picks"]["usual"][0][1] == 0.7 and got["picks"]["as usual"][0][1] == 0.9 and got["picks"]["walk"][0][1] == 0.1
    for sort, name, what, n in (("fights", "Any fight", "hide", 30), ("quiet", "Nobody in view", "behind", 25)):
        now, first, many = got["situations"][sort][name][what]
        assert now > 0.99 > 0.5 > first and many == n
    assert report._agent(tmp_path, "duel", matches, {1: 0.1}) is None
