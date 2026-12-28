import json

import pytest
from panda3d.core import GeomVertexReader, LVector3, Texture, TextureAttrib

from render.block_textures import load_block_textures
from render.chunk_mesher import ChunkMesher
from world.map_adapter import BlockDef, load_map_to_voxels

CFG = {
    "colors": {"team_red": [1, 0, 0, 1], "team_blue": [0, 0, 1, 1]},
    "cube_atlas": {
        "types": {"0": {"all": 0}, "1": {"sides": 1, "top": 3, "bottom": 5}},
        "team_tint": {"enabled": True, "intensity": 0.5, "blend_width_m": 8.0},
    },
}
REGISTRY = {1: BlockDef("stone", "stone", box_type=0), 2: BlockDef("stone", "stone", box_type=1)}


@pytest.fixture(scope="module")
def textures():
    loaded = load_block_textures(CFG)
    assert loaded is not None
    return loaded


def _rows(geom, *columns):
    vdata = geom.getVertexData()
    readers = [GeomVertexReader(vdata, c) for c in columns]
    return [tuple(tuple(r.getData4()) for r in readers) for _ in range(vdata.getNumRows())]


def test_map_keeps_box_types():
    _, registry, _ = load_map_to_voxels("configs/maps/ai_test.json")
    assert sorted(b.box_type for b in registry.values()) == [0, 1, 2, 3]


def test_default_config_only_uses_tiles_that_exist():
    with open("configs/defaults.json") as f:
        atlas = json.load(f)["cube_atlas"]
    assert set(atlas["types"]) == {"0", "1", "2", "3"}

    def flat(value):
        return [t for v in value for t in flat(v)] if isinstance(value, list) else [value]

    used = {t for spec in atlas["types"].values() for value in spec.values() for t in flat(value)}
    assert used == set(range(16))  # and none of the drawn tiles go to waste


def test_tile_lookup_uses_face_overrides(textures):
    cell = (3, 4, 5)
    assert textures.tile_for(0, (0, 0, 1), cell) == 0
    assert textures.tile_for(1, (1, 0, 0), cell) == 1
    assert textures.tile_for(1, (0, 0, 1), cell) == 3
    assert textures.tile_for(1, (0, 0, -1), cell) == 5


def _textures_with_top(top):
    return load_block_textures({"cube_atlas": {"types": {"0": {"top": top}}}})


def test_tile_mix_is_repeatable_and_follows_the_weights():
    cells = [(x, y, 0) for x in range(-40, 40) for y in range(-40, 40)]
    first, second = _textures_with_top([4, 4, 4, 5]), _textures_with_top([4, 4, 4, 5])
    tiles = [first.tile_for(0, (0, 0, 1), c) for c in cells]
    assert tiles == [second.tile_for(0, (0, 0, 1), c) for c in cells]
    assert set(tiles) == {4, 5}
    assert tiles.count(5) / len(tiles) == pytest.approx(0.25, abs=0.03)


def test_tile_groups_stay_together_within_a_patch():
    mixed = _textures_with_top([[1, 2], [3]])
    groups = set()
    for px in range(-5, 5):
        patch = {mixed.tile_for(0, (0, 0, 1), (px * 4 + i, j, 0)) for i in range(4) for j in range(4)}
        assert patch <= {1, 2} or patch == {3}
        groups.add(min(patch))
    assert 3 in groups and len(groups) > 1


def test_every_tile_has_all_maps(textures):
    assert len(textures.states) == 16
    for state in textures.states:
        attrib = state.getAttrib(TextureAttrib)
        formats = {}
        for i in range(attrib.getNumOnStages()):
            stage = attrib.getOnStage(i)
            assert str(stage.getTexcoordName()) == "texcoord"
            texture = attrib.getOnTexture(stage)
            assert texture.getXSize() == texture.getYSize() == 512
            formats[stage.getName()] = texture.getFormat()
        assert formats == {
            "block_base": Texture.F_srgb,
            "block_glow": Texture.F_srgb,
            "block_normal": Texture.F_rgb,
            "block_rough": Texture.F_rgb,
        }


def test_tint_blends_from_neutral_to_team_colour(textures):
    assert textures.tint_at(0.0) == (1.0, 1.0, 1.0, 1.0)
    assert textures.tint_at(-20.0) == (1.0, 0.5, 0.5, 1.0)
    assert textures.tint_at(20.0) == (0.5, 0.5, 1.0, 1.0)


@pytest.mark.parametrize("greedy", [True, False])
def test_each_tile_gets_its_own_geom(textures, greedy):
    mesher = ChunkMesher(REGISTRY, use_atlas=False, greedy=greedy, textures=textures)
    node = mesher.build_geomnode([(20, 0, 0, 1), (22, 0, 0, 2)], (0, 0, 0), (32, 32, 32))
    states = {node.node().getGeomState(i) for i in range(node.node().getNumGeoms())}
    assert states == {textures.states[i] for i in (0, 1, 3, 5)}


def test_merged_face_repeats_the_tile_per_block(textures):
    mesher = ChunkMesher(REGISTRY, use_atlas=False, greedy=True, textures=textures)
    blocks = [(x, y, 0, 1) for x in range(20, 25) for y in range(3)]
    geom = mesher.build_geomnode(blocks, (0, 0, 0), (32, 32, 32)).node().getGeom(0)
    assert geom.getVertexData().getNumRows() == 24
    top = [uv for normal, uv in _rows(geom, "normal", "texcoord") if normal[2] == 1.0]
    assert {uv[0] for uv in top} == {0.0, 5.0}
    assert {uv[1] for uv in top} == {0.0, 3.0}


@pytest.mark.parametrize("greedy", [True, False])
def test_side_faces_are_upright_with_valid_tangents(greedy):
    mesher = ChunkMesher(REGISTRY, use_atlas=False, greedy=greedy)
    geom = mesher.build_geomnode([(0, 0, 0, 1)], (0, 0, 0), (1, 1, 1)).node().getGeom(0)
    for pos, normal, tangent, uv in _rows(geom, "vertex", "normal", "tangent", "texcoord"):
        n, t, p = (LVector3(*v[:3]) for v in (normal, tangent, pos))
        assert abs(n.dot(t)) < 1e-6 and abs(t.length() - 1.0) < 1e-6 and tangent[3] == 1.0
        up = n.cross(t)
        offset = p - LVector3(0.5)
        assert uv[0] == pytest.approx(0.5 + offset.dot(t))
        assert uv[1] == pytest.approx(0.5 + offset.dot(up))
        if normal[2] == 0.0:
            assert up == LVector3(0, 0, 1)
