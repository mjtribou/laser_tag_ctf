"""Glowing pads and portals, and how the client treats teleports."""
from types import SimpleNamespace

from panda3d.core import NodePath

from game.rewind import teleported
from render.arena_props import FLASH_SECONDS, ArenaProps


def _at(x, z=0.9):
    return {"x": x, "y": 0.0, "z": z}


def test_only_teleports_skip_smoothing():
    assert teleported(_at(-20.0), _at(20.0))
    assert not teleported(_at(0.0), _at(0.7))  # running, with two snapshots lost
    assert not teleported(_at(0.0, 9.0), _at(0.0, 7.0))  # falling fast


def test_each_use_flashes_once_and_fades():
    root = NodePath("root")
    mapdata = SimpleNamespace(
        pads=[SimpleNamespace(pos=(0.5, 0.5, 0.0), speed=10.0)],
        portals=[SimpleNamespace(a=(5.5, 0.5, 0.0), b=(9.5, 0.5, 4.0))],
    )
    props = ArenaProps(root, mapdata)
    before = len(root.findAllMatches("**/prop"))
    assert before == 3
    snapshot = {"time": 1.0, "effects": [{"kind": "launch", "x": 0.5, "y": 0.5, "z": 0.0}]}
    props.update(10.0, snapshot)
    props.update(10.01, snapshot)  # the same snapshot is drawn for several frames
    assert len(root.findAllMatches("**/prop")) == before + 1
    props.update(10.0 + FLASH_SECONDS + 0.1, {"time": 2.0, "effects": []})
    assert len(root.findAllMatches("**/prop")) == before
