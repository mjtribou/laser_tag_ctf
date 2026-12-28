import json

import pytest
from panda3d.core import DirectionalLight, NodePath

from render.arena_theme import apply_lighting, find_top_edges, ground_height, load_theme, make_sky, make_trim

THEMES = json.load(open("configs/themes.json"))


def _box(x0, x1, y0, y1, z0, z1):
    return {(x, y, z) for x in range(x0, x1) for y in range(y0, y1) for z in range(z0, z1)}


def _length(edge):
    a, b = edge[0], edge[1]
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("shadows", [True, False])
def test_every_theme_builds(name, shadows):
    theme = load_theme(name)
    render, camera = NodePath("render"), NodePath("camera")
    apply_lighting(render, theme, (160, 48), shadows=shadows)
    lights = [np.node() for np in render.findAllMatches("**/+DirectionalLight")]
    assert len(lights) == len(theme["lights"])
    assert any(isinstance(l, DirectionalLight) and l.isShadowCaster() for l in lights) is shadows
    make_sky(camera, render, theme, 50.0)
    trim = make_trim(render, _box(0, 2, 0, 2, 0, 1), 1.0, theme, rings=[((1, 1, 0), 2.0, "red")])
    assert trim.node().getNumGeoms() == 1


def test_unknown_theme_falls_back_to_night(capsys):
    assert load_theme("nope") == THEMES["night"]
    assert "unknown theme" in capsys.readouterr().out


def test_trim_follows_a_block_in_unbroken_strips():
    edges = [e for e in find_top_edges(_box(20, 28, -3, 3, 0, 4), 1.0)]
    assert len(edges) == 4
    assert sorted(_length(e) for e in edges) == [6, 6, 8, 8]
    assert all(e[0][2] == e[1][2] == 4.0 and e[3] == "blue" for e in edges)


def test_trim_marks_drops_but_not_where_blocks_meet():
    floor = _box(-40, 40, -10, 10, 0, 1)
    block = _box(-30, -20, -4, 4, 1, 3)
    tops = {e[0][2] for e in find_top_edges(floor | block, 1.0)}
    assert tops == {1.0, 3.0}
    around_block = [e for e in find_top_edges(floor | block, 1.0) if e[0][2] == 3.0]
    assert len(around_block) == 4 and {e[3] for e in around_block} == {"red"}


def test_trim_colour_changes_across_the_middle():
    edges = find_top_edges(_box(-20, 20, 0, 1, 0, 1), 1.0)
    assert {e[3] for e in edges} == {"red", "neutral", "blue"}


def test_trim_respects_cube_size():
    edges = find_top_edges(_box(0, 4, 0, 4, 0, 2), 0.5)
    assert all(_length(e) == 2.0 and e[0][2] == 1.0 for e in edges)


def test_rings_sit_on_the_floor():
    solid = _box(-5, 5, -5, 5, 0, 1)
    assert ground_height(solid, 1.0, 0.0, 0.0, 0.0) == 1.0
    assert ground_height(_box(-5, 5, -5, 5, -1, 0), 1.0, 0.0, 0.0, 0.0) == 0.0
    assert ground_height(set(), 1.0, 0.0, 0.0, 2.5) == 2.5
