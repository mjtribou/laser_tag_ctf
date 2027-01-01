import json

import numpy as np
import pytest
from panda3d.core import GeomVertexReader, MaterialAttrib, NodePath, TextureAttrib, TextureStage

from game.hats import BLASTER_SKINS, PALETTES, blaster_areas
from render.robot_skin import MOST_SPECIAL, RobotSkin, colours_along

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
    armour, metal = skin._team > 250, skin._team < 5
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


@pytest.fixture(scope="module")
def blasters():
    return RobotSkin("models/textures/blasters", areas=blaster_areas)


def _painted(skin, look):
    """Return the images with a player's own colours, and how much each pixel changed."""
    before, glow = skin.colored_base(BLUE), skin.colored_glow(BLUE)
    base, light = before.copy(), glow.copy()
    skin.own_colours(base, light, BLUE, skin._choices(look))
    return base, np.abs(base.astype(int) - before).max(axis=-1) > 24, np.abs(light.astype(int) - glow).max(axis=-1) > 24


@pytest.mark.parametrize("part", ["stripes", "wheels"])
def test_a_players_colours_cover_only_small_areas(skin, part):
    base, changed, _ = _painted(skin, {part: "pink"})
    armour = skin._team > 250
    assert 0.002 < changed.mean() < 0.1
    assert changed[armour].mean() < 0.15  # the team must stay plain to see
    r, g, b = base[changed].astype(int).mean(axis=0)
    assert r > 1.3 * g and r > b


def test_the_blasters_lights_keep_the_teams_colour(blasters):
    for name in BLASTER_SKINS:
        _, changed, lights = _painted(blasters, {"blaster": "gold", "blaster_skin": name})
        assert changed.mean() > 0.03 and not lights.any()
        assert not changed[blasters._glow > 250].any()


def test_blaster_patterns_leave_some_of_the_teams_colour(blasters):
    share = {name: _painted(blasters, {"blaster": "gold", "blaster_skin": name})[1].mean() for name in BLASTER_SKINS}
    for name in BLASTER_SKINS[1:]:
        assert 0.15 * share["solid"] < share[name] < 0.85 * share["solid"]


def test_palettes_go_all_the_way_round():
    turn = np.array([0.0, 1 / 12, 1 / 6, 0.9999, 1.0])
    for name, (bands, six) in PALETTES.items():
        seen = colours_along(name, turn)
        assert np.allclose(seen[0], six[0]) and np.allclose(seen[2], six[1], atol=1e-6) and np.allclose(seen[3], six[0], atol=0.01) and np.allclose(seen[4], six[0])
        assert np.allclose(seen[1], six[0] if bands else (np.array(six[0]) + six[1]) / 2)


def test_looks_are_shared_but_not_kept_forever(skin):
    first = skin.state_for(RED, {"stripes": "pink", "type": "crown"})
    assert first is skin.state_for(RED, {"stripes": "pink", "type": "helmet"}) and first is not skin.state_for(RED)
    assert skin.state_for(RED, {"stripes": "red"}) is skin.state_for(RED, {}) is skin.state_for(RED)
    for name in list(PALETTES)[:MOST_SPECIAL]:
        skin.state_for(BLUE, {"wheels": name})
    assert len(skin._special) == MOST_SPECIAL and skin.state_for(RED, {"stripes": "pink"}) is not first
