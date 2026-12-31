"""How grenades look: the model, and light that beats faster as the fuse runs out."""
import pytest
from panda3d.core import ColorBlendAttrib, Filename, MaterialAttrib, NodePath, loadPrcFileData

from conftest import ROOT

RED, BLUE = (0.9, 0.15, 0.1), (0.1, 0.3, 0.9)
FUSE, FRAME = 3.0, 1 / 60


@pytest.fixture(scope="module")
def model():
    from gltf import load_model

    loadPrcFileData("", "window-type none")
    return NodePath(load_model(Filename.fromOsSpecific(str(ROOT / "models" / "grenade.glb"))))


@pytest.fixture
def world(model, monkeypatch):
    monkeypatch.chdir(ROOT)
    from render.grenades import Grenades
    from render.robot_skin import RobotSkin

    render = NodePath("render")
    camera = render.attachNewNode("camera")
    camera.setPos(0, -10, 2)
    return Grenades(render, camera, model, RobotSkin("models/textures/grenade"), {0: RED, 1: BLUE})


def _at(*places, team=0):
    return {"grenades": [{"id": i, "team": team, "x": x, "y": y, "z": z} for i, (x, y, z) in enumerate(places)]}


def test_it_is_as_big_as_the_ball_the_server_bounces(model):
    low, high = model.getTightBounds()
    for a, b in zip(low, high):
        assert -0.215 < a < -0.18 and 0.18 < b < 0.215


def test_the_light_beats_faster_and_faster():
    from render.grenades import FAINT, beat

    light = [beat(i / 1000, FUSE) for i in range(3001)]
    assert light[0] == 1.0 and FAINT <= min(light) < FAINT + 0.01 and max(light) <= 1.0
    peaks = [i / 1000 for i in range(1, 3000) if light[i - 1] < light[i] >= light[i + 1]]
    gaps = [b - a for a, b in zip(peaks, peaks[1:])]
    assert len(peaks) > 10
    assert all(b < a + 0.003 for a, b in zip(gaps, gaps[1:])) and gaps[0] > 2.5 * gaps[-1]


def test_it_goes_from_update_to_update_and_leaves_with_them(world):
    world.update(0.0, FRAME, _at((0, 0, 1)), _at((1, 0, 1)), 0.25, lambda kind: FUSE)
    assert world.flying[0].model.getX() == pytest.approx(0.25)
    world.update(0.1, FRAME, _at((1, 0, 1)), _at((30, 0, 1)), 0.25, lambda kind: FUSE)  # through a portal
    assert world.flying[0].model.getX() == pytest.approx(30)
    root = world.flying[0].model.getParent()
    world.update(0.2, FRAME, _at((30, 0, 1)), {"grenades": []}, 0.5, lambda kind: FUSE)
    assert not world.flying and [n.getName() for n in root.getChildren()] == ["camera"]


def test_each_shines_in_its_own_time(world):
    from render.grenades import beat

    def lit(gid):
        return world.flying[gid].material.getEmission()[0]

    here = _at((0, 0, 1))
    world.update(0.0, FRAME, here, here, 1.0, lambda kind: FUSE)
    first = lit(0)
    dark = min(range(1, 60), key=lambda i: beat(i / 60, FUSE)) / 60
    both = _at((0, 0, 1), (2, 0, 1))
    world.update(dark, FRAME, both, both, 1.0, lambda kind: FUSE)
    assert lit(0) < 0.5 * first and lit(1) == pytest.approx(first)
    state = world.flying[0].model.find("**/+GeomNode").getNetState()
    assert state.getAttrib(MaterialAttrib).getMaterial().getName() == "grenade"


def test_its_light_falls_on_the_floor_below_it(world):
    low, high = _at((0, 0, 0.2)), _at((0, 0, 9.0))
    world.update(0.0, FRAME, low, low, 1.0, lambda kind: FUSE, lambda at: at[2])
    one = world.flying[0]
    assert not one.pool.isHidden() and 0.0 < one.pool.getZ() < 0.1
    assert one.pool.getAttrib(ColorBlendAttrib).getMode() == ColorBlendAttrib.MAdd
    world.update(0.1, FRAME, high, high, 1.0, lambda kind: FUSE, lambda at: at[2])
    assert one.pool.isHidden()


def test_it_leaves_a_trail_only_while_it_moves(world):
    for i in range(20):
        s = _at((0.2 * i, 0, 1))
        world.update(i * FRAME, FRAME, s, s, 1.0, lambda kind: FUSE)
    one = world.flying[0]
    low, high = one.ribbon.getTightBounds()
    assert high.x - low.x > 1.5
    assert one.turn.getAngle() > 5  # and it rolls
    for i in range(20, 60):
        world.update(i * FRAME, FRAME, s, s, 1.0, lambda kind: FUSE)
    assert one.ribbon is None


def test_without_the_model_there_is_still_light(world):
    from render.grenades import Grenades

    plain = Grenades(NodePath("render"), NodePath("camera"), None, None, {0: RED, 1: BLUE})
    s = _at((0, 0, 1), team=1)
    plain.update(0.0, FRAME, s, s, 1.0, lambda kind: FUSE)
    color = plain.flying[0].halo.getColorScale()
    assert color[2] > 3 * color[0]


def test_the_images_and_model_are_what_the_tool_makes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import make_grenade
    from make_robot_textures import pack_glb

    scene = {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Grenade", "mesh": 0}]}
    made = pack_glb("tools/make_grenade.py", "Grenade", scene, [("Grenade", make_grenade.build())])
    assert len(made) == len((ROOT / "models" / "grenade.glb").read_bytes())
