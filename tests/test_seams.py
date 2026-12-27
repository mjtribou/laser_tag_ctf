import math

import pytest

from world.box_merge import merge_voxels


def _cells(box):
    (x0, y0, z0), (x1, y1, z1) = box
    return [(x, y, z) for x in range(x0, x1) for y in range(y0, y1) for z in range(z0, z1)]


def test_merge_covers_every_voxel_exactly_once():
    voxels = {(x, y, 0) for x in range(-5, 6) for y in range(-3, 4)}
    voxels |= {(x, 0, z) for x in range(-2, 3) for z in range(1, 4)}
    voxels -= {(3, 3, 0), (0, 0, 2)}
    cells = [c for box in merge_voxels(voxels) for c in _cells(box)]
    assert len(cells) == len(set(cells))
    assert set(cells) == voxels


def test_solid_block_merges_to_one_box():
    voxels = {(x, y, z) for x in range(20) for y in range(10) for z in range(3)}
    assert merge_voxels(voxels) == [((0, 0, 0), (20, 10, 3))]


@pytest.mark.parametrize("push_deg", [62, 66, 70, 74])
@pytest.mark.parametrize("start_x", [18.0, 18.6, 19.2])
def test_player_slides_along_wall_across_chunk_boundary(make_server, run_ticks, push_deg, start_x):
    # ai_test has a block with its south face at y=-6 spanning x=16..24;
    # map chunks meet at x=20.
    server = make_server()
    pid = server.add_player("A")
    player = server.gs.players[pid]
    server._char_np[pid].setPos(start_x, -6.42, 1.95)
    player.x, player.y, player.z = start_x, -6.42, 1.95
    yaw = -90.0 + push_deg  # -90 faces +x along the wall
    server.inputs[pid] = {"yaw": yaw}
    run_ticks(server, 0.2)
    server.inputs[pid] = {"yaw": yaw, "mz": 1.0}
    run_ticks(server, 1.0)
    expected = 7.0 * math.cos(math.radians(push_deg))
    assert player.x - start_x > 0.7 * expected
