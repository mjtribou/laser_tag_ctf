"""Throws a gadget in the real game, and says where it went off."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Tuple

from game.throwing import Point, Throw


def throw_it(match: Any, feet: Point, throw: Throw, gadget: str) -> Tuple[float, float, float]:
    """Have someone who stands still throw, with everyone else out of the way."""
    server, dt = match.server, 1.0 / match.setup.hz
    with match.world():
        someone = next(iter(server.gs.players.values()))
        thrower = SimpleNamespace(pid=someone.pid, x=feet[0], y=feet[1], z=feet[2] + 0.9, vx=0.0, vy=0.0, vz=0.0, yaw_rad=throw.yaw, pitch_rad=throw.pitch)
        for np in server._char_np.values():
            np.setPos(0.0, 0.0, 500.0)
        gid = server._next_gid
        server._spawn_grenade(thrower, throw.power, gadget)
        node, fuse = server._grenades[gid]["np"], server._grenades[gid]["explode_at"]
        begun = match.clock
        for _ in range(int(round((fuse - begun) / dt))):
            server.world.doPhysics(dt, 4, dt / 4)  # as the server does
        at = node.getPos()
        server.world.removeRigidBody(server._grenades[gid]["node"])
        node.removeNode()
        server.ecs.remove_entity(server._grenades[gid]["entity"])
        del server._grenades[gid]
    return float(at.x), float(at.y), float(at.z)
