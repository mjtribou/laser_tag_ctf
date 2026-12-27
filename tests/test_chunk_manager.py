from panda3d.core import NodePath

from world.chunk_manager import WorldChunkManager
from world.chunks import ChunkKey


def _manager(distance=1):
    root = NodePath("root")
    manager = WorldChunkManager(root, (16, 16, 16), 1.0, (-32, 0, 0), distance, tick_hz=10.0)
    for x in range(6):
        manager.register_chunk(ChunkKey(x, 0, 0), NodePath(f"c{x}"))
    return root, manager


def _shown(root):
    return sorted(np.getName() for np in root.getChildren())


def test_only_chunks_near_the_focus_are_attached():
    root, manager = _manager()
    assert _shown(root) == []
    manager.update((0.0, 5.0, 5.0), now=1.0, force=True)  # chunk 2
    assert _shown(root) == ["c1", "c2", "c3"]
    manager.update((40.0, 5.0, 5.0), now=2.0)  # chunk 4
    assert _shown(root) == ["c3", "c4", "c5"]


def test_updates_are_rate_limited_unless_forced():
    root, manager = _manager()
    manager.update((0.0, 5.0, 5.0), now=1.0, force=True)
    manager.update((40.0, 5.0, 5.0), now=1.05)
    assert "c1" in _shown(root)
    manager.update((40.0, 5.0, 5.0), now=1.05, force=True)
    assert "c1" not in _shown(root)
