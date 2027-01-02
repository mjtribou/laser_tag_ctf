"""Throws a gadget in the real game, and says where it went off."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Tuple

from game.throwing import Point, Throw


def throw_it(match: Any, feet: Point, throw: Throw, gadget: str) -> Tuple[float, float, float]:
    """Have someone who stands still throw."""
    server = match.server
    with match.world():
        someone = next(iter(server.gs.players.values()))
        thrower = SimpleNamespace(pid=someone.pid, team=someone.team, x=feet[0], y=feet[1], z=feet[2] + 0.9, vx=0.0, vy=0.0, vz=0.0, yaw_rad=throw.yaw, pitch_rad=throw.pitch)
        gid = server._next_gid
        server._spawn_grenade(thrower, throw.power, gadget)
        ball = server._grenades[gid]["ball"]
        while gid in server._grenades:
            server._update_grenades(1.0 / match.setup.hz)
        server.field.clear()
    return ball.at
