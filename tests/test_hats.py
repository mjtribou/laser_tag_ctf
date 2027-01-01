import json
from types import SimpleNamespace

import numpy as np
import pytest
from panda3d.core import GeomVertexReader, NodePath

from game.hats import BLASTER_SKINS, HATS, PALETTES, SKINS, SOLID, blaster_areas, choose_hat, clean_choice, robot_areas
from render.hats import HatRack

RED, BLUE = (0.85, 0.2, 0.1, 1), (0.15, 0.45, 0.95, 1)
ALL = [(hat, skin) for hat in HATS for skin in SKINS]


@pytest.fixture(scope="module")
def rack():
    from gltf import load_model

    return HatRack(SimpleNamespace(loadModel=lambda path: NodePath(load_model(path))), [RED, BLUE])


def _pixels(rack, hat, skin, image):
    """Return the image values at the middle of each of a hat's triangles."""
    node = rack.attach(NodePath("head"), hat, skin, RED).find("**/+GeomNode").node()
    reader = GeomVertexReader(node.getGeom(0).getVertexData(), "texcoord.0")
    uv = []
    while not reader.isAtEnd():
        uv.append(tuple(reader.getData2()))
    centre = np.array(uv).reshape(-1, 3, 2).mean(axis=1)
    assert centre.min() >= 0 and centre.max() <= 1
    size = image.shape[0]
    return image[((1 - centre[:, 1]) * size).astype(int), (centre[:, 0] * size).astype(int)].astype(int)


@pytest.mark.parametrize("hat,skin", ALL)
def test_every_hat_exists_fits_and_glows(rack, hat, skin):
    head = NodePath("head")
    low, high = rack.attach(head, hat, skin, RED).getTightBounds(head)
    assert -0.6 < low.z < 0.1 < high.z + 0.2 < 0.9
    assert max(abs(low.x), high.x, -low.y) < 0.7
    assert (_pixels(rack, hat, skin, rack._paint._glow) > 200).any()


@pytest.mark.parametrize("hat,skin", ALL)
def test_hats_only_use_team_colours_and_neutrals(rack, hat, skin):
    for color, strong, weak in ((RED, 0, 2), (BLUE, 2, 0)):
        seen = _pixels(rack, hat, skin, rack._paint.colored_base(color))
        assert (seen[:, strong] >= seen[:, weak] - 12).all() or strong == 0
        if strong == 0:  # white, black and steel lean very slightly blue
            assert (seen[:, weak] - seen[:, strong]).max() <= 25
        assert (seen[:, strong] > 1.3 * seen[:, weak]).any()


def test_hat_choice_is_steady_and_varied():
    names = [f"Bot{side}{i}" for side in "RB" for i in range(1, 21)]
    picks = [choose_hat(n, {}) for n in names]
    assert picks == [choose_hat(n, {}) for n in names]
    assert {hat for hat, _ in picks} == set(HATS) and {skin for _, skin in picks} == set(SKINS)


def test_hat_choice_follows_settings_and_ignores_unknown_values():
    cfg = {"default": {"type": "crown", "skin": "any"}, "assignments": {"Mike": {"type": "helmet", "skin": "camo"}}}
    assert choose_hat("Mike", cfg) == ("helmet", "camo")
    assert choose_hat("Ann", cfg)[0] == "crown"
    hat, skin = choose_hat("Ann", {"default": {"type": "sombrero", "color": "purple"}})
    assert hat in HATS and skin in SKINS


def test_a_players_own_choice_is_shown_unless_overridden_here():
    choice = {"type": "crown", "skin": "camo"}
    assert choose_hat("Ann", {}, choice) == ("crown", "camo")
    assert choose_hat("Ann", {"default": {"type": "helmet", "skin": "any"}}, choice) == ("crown", "camo")
    assert choose_hat("Ann", {"assignments": {"Ann": {"type": "helmet", "skin": "stripes"}}}, choice) == ("helmet", "stripes")
    # Half a choice leaves the other half to the name.
    assert choose_hat("Ann", {}, {"type": "crown", "skin": "any"}) == ("crown", choose_hat("Ann", {})[1])


@pytest.mark.parametrize("bad", [None, "crown", 7, [], {}, {"type": ["crown"]}, {"type": {"a": 1}, "skin": 3}, {"type": "sombrero"}])
def test_unknown_choices_from_clients_are_dropped(bad):
    assert clean_choice(bad) is None
    assert choose_hat("Ann", {}, bad) == choose_hat("Ann", {})


def test_nothing_but_the_choice_is_passed_on():
    assert clean_choice({"type": "crown", "skin": "x" * 9000, "extra": "y" * 9000}) == {"type": "crown"}


def test_configured_hats_are_valid():
    with open("configs/defaults.json") as f:
        headgear = json.load(f)["cosmetics"]["headgear"]
    with open("configs/client_settings.json") as f:
        profile = json.load(f)["profile"]["headgear"]
    for spec in [headgear["default"], profile, *headgear["assignments"].values()]:
        assert set(spec) == {"type", "skin"}
        assert spec["type"] in (*HATS, "any") and spec["skin"] in (*SKINS, "any")


def test_a_look_keeps_only_what_is_known():
    look = {"stripes": "bee", "wheels": "red", "blaster": ["pink"], "blaster_skin": "camo", "junk": {}}
    assert clean_choice(look) == {"stripes": "bee", "blaster_skin": "camo"}
    for odd in (None, 3, [], "bee", {"stripes": {}}, {"wheels": 1}):
        assert clean_choice(odd) is None and robot_areas(odd) == blaster_areas(odd) == ()


def test_every_palette_has_six_colours():
    for bands, six in PALETTES.values():
        assert len(six) == 6 and isinstance(bands, bool)
        assert all(len(c) == 3 and 0.0 <= min(c) and max(c) <= 1.0 for c in six)


def test_which_areas_a_look_paints():
    assert robot_areas({"wheels": "pink", "stripes": "bee"}) == ((0, "bee"), (1, "pink"))
    assert blaster_areas({"blaster": "pink"}) == ((SOLID, "pink"),)
    assert blaster_areas({"blaster_skin": "stripes"}) == ((0, "white"),)
    assert [blaster_areas({"blaster": "bee", "blaster_skin": s})[0][0] for s in BLASTER_SKINS] == [SOLID, 0, 1, 2]
