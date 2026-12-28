"""Shots drawn as fast pulses: they leave the barrel, fly, spark where they land, and are cleared away."""
import pytest
from panda3d.core import NodePath, Point3

from render.tracers import Tracers, vivid

FRAME = 1 / 60
LOOK = {"projectile_speed_mps": 200.0, "streak_length_m": 3.5, "trail_length_m": 9.0}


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
