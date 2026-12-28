import json

import numpy as np
import pytest
from panda3d.core import GeomVertexReader, MaterialAttrib, NodePath, TextureAttrib, TextureStage

from render.robot_skin import RobotSkin

RED, BLUE = (0.85, 0.2, 0.1, 1), (0.15, 0.45, 0.95, 1)


@pytest.fixture(scope="module")
def skin():
    return RobotSkin()


def _load(path):
    from gltf import load_model

    return NodePath(load_model(path))


@pytest.fixture(scope="module")
def robots():
    return _load("models/robot.glb"), _load("models/robot_textured.glb")


def test_textured_robot_keeps_the_shape_and_part_names(robots):
    plain, textured = robots
    names = [[n.getName() for n in model.findAllMatches("**")] for model in robots]
    assert names[0] == names[1]
    for part in ("Base", "Body", "Head", "Hat", "Shoulder.R", "Blaster"):
        old, new = (model.find(f"**/{part}") for model in robots)
        assert old.getMat(plain).almostEqual(new.getMat(textured), 1e-4)
    for a, b in zip(plain.getTightBounds(), textured.getTightBounds()):
        assert a.almostEqual(b, 1e-4)


def test_every_part_has_usable_texture_coordinates(robots):
    for path in robots[1].findAllMatches("**/+GeomNode"):
        for geom in path.node().getGeoms():
            data = geom.getVertexData()
            uv, tangent = GeomVertexReader(data, "texcoord.0"), GeomVertexReader(data, "tangent")
            while not uv.isAtEnd():
                u, v = uv.getData2()
                assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
                assert tangent.getData4().getXyz().length() == pytest.approx(1.0, abs=1e-3)


def test_team_colour_changes_armour_but_not_metal(skin):
    red, blue = (skin.colored_base(c).astype(int) for c in (RED, BLUE))
    team = skin._team[..., 0]
    armour, metal = team > 0.98, team < 0.02
    assert armour.mean() > 0.15 and metal.mean() > 0.15
    assert red[armour][:, 0].mean() > 1.5 * red[armour][:, 2].mean()
    assert blue[armour][:, 2].mean() > 1.5 * blue[armour][:, 0].mean()
    assert np.abs(red - blue)[metal].max() <= 4


def test_apply_paints_all_parts_and_shares_the_textures(skin, robots):
    first, second, other = (robots[1].copyTo(NodePath("root")) for _ in range(3))
    skin.apply(first, RED)
    skin.apply(second, RED)
    skin.apply(other, BLUE)

    def states(model):
        return {g.getGeomState(i) for p in model.findAllMatches("**/+GeomNode") for g in [p.node()]
                for i in range(g.getNumGeoms())}

    assert states(first) == states(second) == {skin.state_for(RED)}
    assert states(other) == {skin.state_for(BLUE)}
    textures = skin.state_for(RED).getAttrib(TextureAttrib)
    modes = {textures.getOnStage(i).getMode() for i in range(textures.getNumOnStages())}
    assert modes == {TextureStage.M_modulate, TextureStage.M_selector, TextureStage.M_normal, TextureStage.M_emission}
    assert skin.state_for(RED).getAttrib(MaterialAttrib).getMaterial().getEmission()[0] > 0


def test_configured_team_colours_give_different_paint(skin):
    with open("configs/defaults.json") as f:
        colors = json.load(f)["colors"]
    assert skin.state_for(colors["team_red"]) != skin.state_for(colors["team_blue"])
