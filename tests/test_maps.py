"""Every shipped map must be playable."""
from pathlib import Path

import pytest

MAPS = sorted((Path(__file__).resolve().parents[1] / "configs" / "maps").glob("*.json"))


@pytest.mark.parametrize("path", MAPS, ids=lambda p: p.stem)
def test_players_spawn_on_solid_ground(make_server, run_ticks, path):
    server = make_server(map_file=str(path))
    pids = [server.add_player(f"P{i}") for i in range(6)]
    run_ticks(server, 2.0)
    for pid in pids:
        player = server.gs.players[pid]
        assert player.on_ground, f"{player.name} is falling at z={player.z:.1f}"
        assert not server._point_inside_any_block(player.x, player.y, player.z, margin=0.05)
