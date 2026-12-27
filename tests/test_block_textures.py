import json

import pytest
from panda3d.core import GeomVertexReader, LVector3, TextureAttrib

from render.block_textures import load_block_textures
from render.chunk_mesher import ChunkMesher
from world.map_adapter import BlockDef, load_map_to_voxels

CFG = {
    "colors": {"team_red": [1, 0, 0, 1], "team_blue": [0, 0, 1, 1]},
    "cube_atlas": {
        "grid": [2, 2],
        "types": {"0": {"all": 0}, "1": {"all": 1, "top": 3}},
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


def test_default_config_has_a_tile_for_every_standard_type():
    with open("configs/defaults.json") as f:
        assert set(json.load(f)["cube_atlas"]["types"]) == {"0", "1", "2", "3"}


def test_tile_lookup_uses_face_overrides(textures):
    assert textures.tile_for(0, (0, 0, 1)) == 0
    assert textures.tile_for(1, (1, 0, 0)) == 1
    assert textures.tile_for(1, (0, 0, 1)) == 3


def test_tiles_keep_all_maps_and_use_mesh_texcoords(textures):
    assert len(textures.states) == 4
    for state in textures.states:
        attrib = state.getAttrib(TextureAttrib)
        assert attrib.getNumOnStages() == 3  # colour, roughness, normal
        for i in range(3):
            stage = attrib.getOnStage(i)
            assert str(stage.getTexcoordName()) == "texcoord"
            assert attrib.getOnTexture(stage).getXSize() == 512


def test_tint_blends_from_neutral_to_team_colour(textures):
    assert textures.tint_at(0.0) == (1.0, 1.0, 1.0, 1.0)
    assert textures.tint_at(-20.0) == (1.0, 0.5, 0.5, 1.0)
    assert textures.tint_at(20.0) == (0.5, 0.5, 1.0, 1.0)


@pytest.mark.parametrize("greedy", [True, False])
def test_each_tile_gets_its_own_geom(textures, greedy):
    mesher = ChunkMesher(REGISTRY, use_atlas=False, greedy=greedy, textures=textures)
    node = mesher.build_geomnode([(20, 0, 0, 1), (22, 0, 0, 2)], (0, 0, 0), (32, 32, 32))
    states = {node.node().getGeomState(i) for i in range(node.node().getNumGeoms())}
    assert states == {textures.states[0], textures.states[1], textures.states[3]}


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
