"""Shots drawn as fast pulses: they leave the barrel, fly, spark where they land, and are cleared away."""
import json
from collections import deque
from types import SimpleNamespace

import pytest
from panda3d.core import GeomVertexReader, NodePath, Point3

from render.tracers import Tracers, vivid

FRAME = 1 / 60
LOOK = {"projectile_speed_mps": 200.0, "streak_length_m": 3.5, "trail_length_m": 9.0, "fadeout_s": 0.1}


@pytest.fixture
def tracers():
    render = NodePath("render")
    camera = render.attachNewNode("camera")
    camera.setPos(0, 0, 2)
    return Tracers(render, camera, {0: (0.9, 0.2, 0.1), 1: (0.1, 0.3, 0.9)}, LOOK)


def _span(tracers, node):
    """Return where along Y a strip begins and ends."""
    return node.getMat().xformPoint(Point3(0, 0, 0)).y, node.getMat().xformPoint(Point3(0, 1, 0)).y


def test_a_pulse_starts_at_the_muzzle_and_flies_away(tracers):
    tracers.fire(0, (0, 0, 1), (0, 100, 1), hit=True)
    shot = tracers.shots[0]
    assert _span(tracers, shot.bolt)[0] == pytest.approx(0.0)  # on screen in the frame it was fired
    heads = []
    for _ in range(20):
        tracers.update(FRAME)
        tail, head = _span(tracers, shot.bolt)
        heads.append(head)
        assert 3.0 < head - tail < 4.0 and _span(tracers, shot.trail)[0] < tail
    assert tail > 50.0 and heads == sorted(heads)
    assert heads[-1] == pytest.approx(200.0 * 21 * FRAME, abs=0.1)


def test_it_sparks_on_arrival_and_never_goes_past(tracers):
    tracers.fire(0, (0, 0, 1), (0, 20, 1), hit=True)
    shot, sparked = tracers.shots[0], []
    while tracers.shots:
        assert _span(tracers, shot.bolt)[1] <= 20.0 + 1e-3
        sparked.append(not shot.spark.isHidden())
        tracers.update(FRAME)
        assert len(sparked) < 60
    assert not sparked[2] and any(sparked)  # after 10 m, then on landing
    assert tracers.root.getNumChildren() == 0


def test_the_line_stays_and_fades_after_landing(tracers):
    tracers.fire(0, (0, 0, 1), (0, 20, 1), hit=True)
    shot, glow = tracers.shots[0], []
    while tracers.shots:
        if shot.clock[0] > 0.1 and not shot.trail.isHidden():
            assert _span(tracers, shot.trail) == pytest.approx((11.0, 20.0))
            glow.append(shot.trail.getColorScale()[0])
        tracers.update(FRAME)
    assert len(glow) >= 4 and glow == sorted(glow, reverse=True) and glow[-1] < 0.4


def test_shipped_settings_look_instant(tracers):
    with open("configs/defaults.json") as f:
        look = json.load(f)["laser_visual"]
    quick = Tracers(tracers.root.getTop(), tracers._camera, {0: (0.9, 0.2, 0.1)}, look)
    quick.fire(0, (0, 0, 1), (0, 100, 1), hit=True)
    for _ in range(5):
        quick.update(FRAME)
    assert _span(quick, quick.shots[0].trail)[1] == pytest.approx(100.0)


def test_no_spark_in_empty_air(tracers):
    tracers.fire(1, (0, 0, 1), (0, 200, 1), hit=False)
    assert tracers.shots[0].spark is None


def test_slow_frames_leave_no_gaps(tracers):
    tracers.fire(0, (0, 0, 1), (0, 150, 1), hit=True)
    reached = _span(tracers, tracers.shots[0].bolt)[1]
    for _ in range(4):
        tracers.update(0.1)
        tail, head = _span(tracers, tracers.shots[0].bolt)
        assert tail <= reached + 1e-3
        reached = head


@pytest.mark.parametrize("end", [(0, 0, 50), (0, 0, 1), (0, 30, 2)])
def test_awkward_directions_are_harmless(tracers, end):
    """Straight up, no distance at all, and directly along the line of sight."""
    tracers.fire(0, (0, 0, 1) if end[1] == 0 else (0, 0, 2), end, hit=True)
    for _ in range(40):
        tracers.update(FRAME)
        assert all(not shot.bolt.getMat().isNan() for shot in tracers.shots)
    assert not tracers.shots


def test_colours_are_strengthened_not_changed():
    red = vivid((0.9, 0.2, 0.1))
    assert red[0] == 1.0 and red[1] < 0.2 / 0.9 and red[2] < red[1]


def _flashes(tracers):
    return tracers.root.getTop().findAllMatches("**/robot_flash")


def test_a_robots_flash_moves_with_its_arm_and_is_brief(tracers):
    arm = tracers.root.getTop().attachNewNode("arm")
    arm.setPos(0, 10, 1)
    arm.setScale(0.5)
    tracers.flash(1, arm)
    flash = _flashes(tracers)[0]
    size = flash.getScale(tracers.root)[0]
    assert 0.3 < size < 0.6  # whatever the arm's own scale
    arm.setPos(3, 10, 1)
    tracers.update(FRAME)
    assert flash.getPos(tracers.root).x == pytest.approx(3.0) and flash.getScale(tracers.root)[0] < size
    for _ in range(8):
        tracers.update(FRAME)
    assert _flashes(tracers).getNumPaths() == 0


def test_a_robot_leaving_mid_flash_is_harmless(tracers):
    arm = tracers.root.getTop().attachNewNode("arm")
    tracers.flash(0, arm)
    arm.removeNode()
    tracers.update(FRAME)
    assert _flashes(tracers).getNumPaths() == 0 and not tracers._flashes


def test_every_shot_is_shown_once_even_if_frames_are_slow():
    """A shot is in only a few updates, all of which may pass between two frames."""
    from client import GameApp

    drawn = []
    muzzle = NodePath("blaster")
    app = SimpleNamespace(
        snapshots=[], snap_times=[], latest_server_time=0.0, _newest_beam=0.0, _beams_waiting=deque(), render_time=0.0,
        client=SimpleNamespace(pid=1), predictor=object(), robot_parts={2: {"muzzle": muzzle}}, render=muzzle,
        tracers=SimpleNamespace(update=lambda dt: None, flash=lambda team, at: drawn.append("flash"),
                                fire=lambda team, start, end, hit, age, blaster: drawn.append(round(end[0]))), match_sounds=None,
    )

    def beam(t, owner, x):
        return {"t": t, "owner": owner, "team": 0, "sx": 0, "sy": 0, "sz": 0, "ex": x, "ey": 0, "ez": 0, "hit": True}

    shots = [beam(10.01, 2, 11), beam(10.05, 1, 12), beam(10.05, 3, 13), beam(10.21, 2, 14)]
    for i in range(12):
        now = 10.0 + i / 30
        GameApp._insert_snapshot(app, {"time": now, "beams": [b for b in shots if 0.0 <= now - b["t"] < 0.07]})
    app.render_time = 10.2  # the first frame since they all arrived
    GameApp._render_beams(app, 0.2)
    assert drawn == ["flash", 11, 13]  # not your own, which was drawn as you fired
    GameApp._render_beams(app, 0.01)
    app.render_time = 10.3
    GameApp._render_beams(app, 0.1)
    assert drawn == ["flash", 11, 13, "flash", 14]


def test_a_shot_from_beside_the_eye_is_a_line_and_not_a_cone(tracers):
    """Both ends look about equally wide, rather than the near one filling the view."""
    eye = tracers._camera.getPos(tracers.root)
    tracers.fire(0, (0.3, 0.8, 1.8), (0.3, 60, 1.8), hit=True)
    shot = tracers.shots[0]
    for _ in range(22):
        tracers.update(FRAME)
    tracers._trail_length = 100.0
    tracers.update(0.0)
    mat, looks = shot.trail.getMat(), {}
    reader = GeomVertexReader(shot.trail.node().getGeom(0).getVertexData(), "vertex")
    while not reader.isAtEnd():
        point = reader.getData3()
        centre = mat.xformPoint(Point3(0, point.y, 0))
        looks.setdefault(point.y, []).append((mat.xformPoint(point) - centre).length() / (centre - eye).length())
    assert max(looks[0.0]) < 0.05 and 0.01 < max(looks[1.0]) < 0.05
