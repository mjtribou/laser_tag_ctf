"""The arm blaster seen in first person."""
import pytest
from panda3d.core import ColorBlendAttrib, NodePath, loadPrcFileData

from conftest import ROOT

RED, BLUE = (0.9, 0.15, 0.1), (0.1, 0.3, 0.9)
STILL = (0.0, 0.0, 0.0)
FRAME = 1 / 60


@pytest.fixture(scope="module")
def robot():
    from gltf import load_model
    from panda3d.core import Filename

    loadPrcFileData("", "window-type none")
    return NodePath(load_model(Filename.fromOsSpecific(str(ROOT / "models" / "robot_textured.glb"))))


@pytest.fixture
def view(robot, monkeypatch):
    monkeypatch.chdir(ROOT)
    from render.robot_skin import RobotSkin
    from render.view_model import BlasterView

    view = BlasterView(NodePath("camera"), robot, RobotSkin())
    view.paint(RED)
    view.update(FRAME, 0.0, 0.0, STILL)
    return view


def _still(view, seconds):
    for _ in range(round(seconds / FRAME)):
        view.update(FRAME, 0.0, 0.0, STILL)


def _flash(view):
    return view.root.find("**/muzzle_flash")


def test_the_muzzle_is_in_view_right_of_and_below_the_crosshair(view):
    at = view._muzzle.getPos(view.root.getParent())
    assert 0.4 < at.y < 1.0  # in front
    assert 0.05 < at.x / at.y < 0.6 and -0.45 < at.z / at.y < -0.1


def test_firing_pushes_the_arm_back_with_a_slight_lift_then_settles(view):
    rest, level = view.root.getPos(), view.root.getP()
    view.fire()
    view.update(FRAME, 0.0, 0.0, STILL)
    assert view.root.getY() < rest.y - 0.07 and 0.4 < view.root.getP() - level < 2.0
    _still(view, 0.6)
    assert (view.root.getPos() - rest).length() < 0.001 and view.root.getP() == pytest.approx(level, abs=0.05)


def test_holding_the_trigger_does_not_push_the_arm_out_of_view(view):
    rest = view.root.getY()
    for _ in range(50):
        view.fire()
        _still(view, 0.1)
        assert rest - 0.18 < view.root.getY() <= rest + 1e-6
        assert view._muzzle.getPos(view.root.getParent()).y > 0.4


def test_the_flash_is_brief_bright_and_at_the_muzzle(view):
    assert _flash(view).isHidden()
    view.fire()
    view.update(FRAME, 0.0, 0.0, STILL)
    flash = _flash(view)
    assert not flash.isHidden()
    assert (flash.getPos(view.root) - view._muzzle.getPos(view.root)).length() < 1e-5
    assert flash.getAttrib(ColorBlendAttrib).getMode() == ColorBlendAttrib.MAdd
    _still(view, 0.1)
    assert flash.isHidden()


def test_going_out_clears_the_kick_and_flash(view):
    view.fire()
    view.hide()
    assert not view.visible
    view.update(FRAME, 0.0, 0.0, STILL)
    assert view.visible and _flash(view).isHidden()


def test_turning_only_nudges_it(view):
    heading = view.root.getH()
    view.update(FRAME, 170.0, 0.0, STILL)
    view.update(FRAME, -170.0, 0.0, STILL)  # 20 degrees on
    assert 0.1 < abs(view.root.getH() - heading) < 4.0


def _drive(view, seconds, velocity, yaw=0.0):
    """Hold a velocity and return how far the arm was from its place, frame by frame."""
    from render.view_model import SHOULDER

    shifts = []
    for _ in range(round(seconds / FRAME)):
        view.update(FRAME, yaw, 0.0, velocity)
        shifts.append(view.root.getPos() - SHOULDER)
    return shifts


def test_it_is_perfectly_still_at_a_constant_velocity(view):
    _drive(view, 1.5, (0.0, 7.0, 0.0))
    settled = _drive(view, 2.0, (0.0, 7.0, 0.0))
    assert max(shift.length() for shift in settled) < 1e-4
    assert view.root.getR() == pytest.approx(0.0, abs=0.01)


def test_it_lags_when_speeding_up_and_swings_forward_when_braking(view):
    assert min(s.y for s in _drive(view, 1.0, (0.0, 7.0, 0.0))) < -0.02
    assert max(s.y for s in _drive(view, 1.0, STILL)) > 0.02


def test_it_leans_against_sideways_starts_whichever_way_you_face(view):
    starts = _drive(view, 0.3, (7.0, 0.0, 0.0))  # to the right, facing along y
    assert min(s.x for s in starts) < -0.02 and max(abs(s.y) for s in starts) < 1e-6
    _drive(view, 1.0, STILL)
    starts = _drive(view, 0.3, (7.0, 0.0, 0.0), yaw=-90.0)  # the same, but now straight ahead
    assert min(s.y for s in starts) < -0.02 and max(abs(s.x) for s in starts) < 1e-4


def test_it_dips_on_landing_and_never_shifts_far(view):
    _drive(view, 1.0, (0.0, 0.0, -9.0))
    landing = _drive(view, 1.0, STILL)
    assert min(s.z for s in landing) < -0.02 and abs(landing[-1].z) < 1e-3
    assert max(s.length() for s in _drive(view, 0.5, (40.0, 40.0, 40.0))) < 0.046


def test_it_comes_back_in_without_a_jolt(view):
    view.hide()
    assert max(s.length() for s in _drive(view, 0.3, (0.0, 7.0, 0.0))) < 1e-6


def test_changing_team_repaints_it_once(view):
    view.paint(BLUE)
    assert view.root.findAllMatches("**/muzzle_flash").getNumPaths() == 1
    before = _flash(view).node()
    view.paint(BLUE)
    assert _flash(view).node() == before


def test_it_casts_no_shadow_but_is_drawn(view):
    from render.arena_theme import SHADOW_CAMERAS

    draw = view.root.node().getDrawControlMask()
    assert draw.hasBitsInCommon(SHADOW_CAMERAS) and not view.root.node().getDrawShowMask().hasBitsInCommon(SHADOW_CAMERAS)
    assert view.visible


def _brightness(view):
    return sum(view.root.find("**/muzzle_light").node().getColor().getXyz())


def test_the_flash_lights_the_arm_for_a_moment(view):
    assert _brightness(view) == 0.0
    view.fire()
    view.update(FRAME, 0.0, 0.0, STILL)
    light = view.root.find("**/muzzle_light")
    first, color = _brightness(view), light.node().getColor()
    assert first > 3.0 and color[0] > color[2]  # red for the red team
    assert (light.getPos(view.root) - view._muzzle.getPos(view.root)).length() < 0.15
    view.update(FRAME, 0.0, 0.0, STILL)
    assert 0.0 < _brightness(view) < first
    _still(view, 0.15)
    assert _brightness(view) == 0.0


def test_the_flash_lights_nothing_but_the_arm(view):
    light = view.root.find("**/muzzle_light")
    assert view._arm.hasLight(light)
    assert not view.root.hasLight(light) and not view.root.getParent().hasLight(light)


def test_going_out_puts_the_light_out(view):
    view.fire()
    view.hide()
    view.update(FRAME, 0.0, 0.0, STILL)
    assert _brightness(view) == 0.0
