"""Robots that fade away once they are out, and marks for enemies whom teammates see."""
import json

import pytest

from game.bot_ai import _ENEMY_MEMORY
from game.constants import TEAM_BLUE, TEAM_RED
from render.spotted import FAINTEST, GONE, WHOLE, Fading, Spotted, SpottedView, spotted
from server import BODY_SECONDS

WALL = {(5, y, z) for y in range(-5, 5) for z in range(5)}


def test_whoever_is_out_is_gone_after_a_second_and_a_half():
    fading = Fading()
    assert fading.share(1, True, 10.0) == 1.0
    left = [fading.share(1, False, 10.0 + t) for t in (0.0, WHOLE, 1.1, GONE, 9.0)]
    assert left == pytest.approx([1.0, 1.0, 0.5, 0.0, 0.0]) and GONE == 1.5 == BODY_SECONDS
    assert fading.share(1, True, 30.0) == 1.0 and fading.share(1, False, 31.0) == 1.0, "and again the next time"
    assert fading.share(2, False, 31.0) == 0.0, "out before we came"
    fading.forget(1)
    assert fading.share(1, False, 31.1) == 0.0, "another robot with that number"


def test_nothing_bounces_off_what_is_gone(make_server, run_ticks):
    server = make_server(server={"respawn_seconds": 30})
    pid = server.add_player("A")
    run_ticks(server, 0.3)
    server._handle_player_death(pid, shot_dir=(-1.0, 0.0, 0.2), hit_point=tuple(getattr(server.gs.players[pid], c) for c in "xyz"))
    run_ticks(server, 1.3)
    there = server.world.getNumRigidBodies()
    run_ticks(server, 0.4)
    assert server.world.getNumRigidBodies() == there - 1

    def shown():
        p = next(q for q in server.build_snapshot()["players"] if q["pid"] == pid)
        return [p[k] for k in ("x", "y", "z", "yaw", "pitch", "roll")]
    before = shown()
    run_ticks(server, 1.0)
    assert shown() == before, "it stays where it lay, for older clients"
    server.respawn_player(pid)
    assert pid not in server._corpse_until and server.gs.players[pid].alive


def test_the_server_says_how_high_they_are(make_server, run_ticks, clock):
    server = make_server()
    blue = server.add_player("B", team=TEAM_BLUE)
    _ENEMY_MEMORY[TEAM_RED] = {blue: ((3.0, 4.0, 5.04), clock.t - 1.0), 99: ((0.0, 0.0, 0.0), clock.t - 9.0)}
    assert server._seen_by(TEAM_RED, clock.t) == [[blue, 3.0, 4.0, 1.0]] and server._seen_at(TEAM_RED, clock.t) == [5.0]


def _snapshot(*seen, smoke=(), phase="live"):
    return {"players": [{"pid": p, "team": int(p > 4), "alive": p != 9} for p in range(1, 11)], "rounds": {"phase": phase},
            "seen": [list(s[:4]) for s in seen], "seen_z": [s[4] for s in seen], "smoke": list(smoke)}


def test_only_those_whom_you_cannot_see_are_marked():
    eye, at = (0.5, 0.5, 1.5), {5: (10.0, 0.5, 1.0), 6: (3.0, 0.5, 1.0)}
    both = _snapshot((5, 9.0, 0.5, 0.0, 1.0), (6, 3.0, 0.5, 0.1, 1.0))
    assert spotted(both, TEAM_RED, at, eye, WALL, 1.0) == [Spotted(5, (10.0, 0.5, 1.0), 1.0)], "where it is on the screen. The other one is in plain view"
    assert len(spotted(both, TEAM_RED, at, eye, set(), 1.0)) == 0
    cloud = {"x": 1.8, "y": 0.5, "z": 1.0, "r": 1.0}
    assert [m.pid for m in spotted({**both, "smoke": [cloud]}, TEAM_RED, at, eye, set(), 1.0)] == [5, 6], "smoke hides them too"
    old = spotted(_snapshot((6, 2.0, 0.5, 1.5, 1.0), (5, 9.0, 0.5, 2.9, 1.0)), TEAM_RED, at, eye, set(), 1.0)
    assert old == [Spotted(6, (2.0, 0.5, 1.0), pytest.approx(0.5)), Spotted(5, (9.0, 0.5, 1.0), FAINTEST)], "where they were seen last, not where they are"


def test_nobody_is_marked_who_is_out_or_forgotten_or_outside_a_round():
    eye = (0.5, 0.5, 1.5)
    seen = ((9, 9.0, 0.5, 0.5, 1.0), (7, 9.0, 0.5, 3.0, 1.0), (2, 9.0, 0.5, 0.5, 1.0))
    assert spotted(_snapshot(*seen), TEAM_RED, {}, eye, WALL, 1.0) == []
    one = (5, 9.0, 0.5, 0.5, 1.0)
    assert len(spotted(_snapshot(one), TEAM_RED, {}, eye, WALL, 1.0)) == 1
    assert spotted(_snapshot(one, phase="ready"), TEAM_RED, {}, eye, WALL, 1.0) == [] == spotted(_snapshot(one), None, {}, eye, WALL, 1.0)
    older = _snapshot(one)
    del older["seen_z"]
    assert spotted(json.loads(json.dumps(older)), TEAM_RED, {}, eye, WALL, 1.0) == [], "a server that does not say how high"


def test_the_marks_come_up_and_go():
    from panda3d.core import Camera, NodePath, PerspectiveLens

    class App:
        render, camLens = NodePath("world"), PerspectiveLens()
        cam = render.attachNewNode(Camera("cam", camLens))

        def getAspectRatio(self):
            return 16 / 9

    view = SpottedView(App(), NodePath("screen"), lambda team: {TEAM_BLUE: (0.4, 0.6, 1.0, 1.0)}[team])
    marks = [Spotted(5, (1.0, 12.0, 0.0), 1.0), Spotted(6, (0.0, -12.0, 0.0), 1.0)]
    for _ in range(30):
        view.update(marks, TEAM_RED, 0.03)
    assert view.shown == 1, "the other one is behind you"
    for _ in range(30):
        view.update([], TEAM_RED, 0.03)
    assert view.shown == 0 and not view._seen
