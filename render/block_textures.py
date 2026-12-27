"""Block textures and team tint for chunk meshes."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from panda3d.core import (
    ColorAttrib,
    GeomNode,
    InternalName,
    NodePath,
    PNMImage,
    RenderState,
    SamplerState,
    Texture,
    TextureAttrib,
    TextureStage,
)

Color = Tuple[float, float, float, float]

# Outward face normal -> names accepted in the ``cube_atlas.types`` config.
FACE_NAMES = {
    (1, 0, 0): ("+x", "right"),
    (-1, 0, 0): ("-x", "left"),
    (0, 1, 0): ("+y", "front"),
    (0, -1, 0): ("-y", "back"),
    (0, 0, 1): ("+z", "top"),
    (0, 0, -1): ("-z", "bottom"),
}


class BlockTextures:
    """Splits a textured cube model's atlas into one render state per tile.

    Separate repeating textures, rather than atlas coordinates, let a merged
    face spanning many blocks repeat its tile once per block. Tiles count from
    the bottom-left of the atlas, left to right.
    """

    def __init__(self, cube: NodePath, atlas_cfg: Dict[str, Any], team_colors: Tuple[Sequence[float], Sequence[float]]) -> None:
        self.grid = tuple(int(v) for v in atlas_cfg.get("grid", (2, 2)))
        self._types = {str(k): dict(v) for k, v in atlas_cfg.get("types", {}).items()} or {"0": {"all": 0}}
        tint = atlas_cfg.get("team_tint", {})
        self._tint = float(tint.get("intensity", 0.0)) if tint.get("enabled", True) else 0.0
        self._blend = 0.5 * float(tint.get("blend_width_m", 0.0))
        self._red, self._blue = team_colors
        base = self._cube_state(cube)
        self.states = [self._tile_state(base, tile) for tile in range(self.grid[0] * self.grid[1])]

    @staticmethod
    def _cube_state(cube: NodePath) -> RenderState:
        geom_np = cube if isinstance(cube.node(), GeomNode) else cube.find("**/+GeomNode")
        if geom_np.isEmpty():
            raise ValueError("cube model has no geometry")
        state = geom_np.getNetState().compose(geom_np.node().getGeomState(0))
        if state.getAttrib(TextureAttrib) is None:
            raise ValueError("cube model has no textures")
        return state.removeAttrib(ColorAttrib)

    def _tile_state(self, base: RenderState, tile: int) -> RenderState:
        source = base.getAttrib(TextureAttrib)
        attrib = TextureAttrib.make()
        for i in range(source.getNumOnStages()):
            stage = source.getOnStage(i)
            # glTF stages read "texcoord.0"; chunk meshes use the default name.
            chunk_stage = TextureStage(stage)
            chunk_stage.setTexcoordName(InternalName.getTexcoord())
            attrib = attrib.addOnStage(chunk_stage, self._crop(source.getOnTexture(stage), tile))
        return base.setAttrib(attrib)

    def _crop(self, atlas: Texture, tile: int) -> Texture:
        image = PNMImage()
        if not atlas.store(image):
            raise ValueError(f"cannot read texture '{atlas.getName()}'")
        cols, rows = self.grid
        width, height = image.getXSize() // cols, image.getYSize() // rows
        col, row = tile % cols, tile // cols
        # Keep the colour space, or sRGB textures come out too dark.
        part = PNMImage(width, height, image.getNumChannels(), image.getMaxval(), None, image.getColorSpace())
        # Image rows run top to bottom, tile rows bottom to top.
        part.copySubImage(image, 0, 0, col * width, (rows - 1 - row) * height, width, height)
        texture = Texture(f"{atlas.getName()}_{tile}")
        texture.load(part)
        texture.setFormat(atlas.getFormat())
        texture.setWrapU(SamplerState.WM_repeat)
        texture.setWrapV(SamplerState.WM_repeat)
        texture.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        texture.setMagfilter(SamplerState.FT_linear)
        texture.setAnisotropicDegree(8)
        return texture

    def tile_for(self, box_type: int, normal: Tuple[int, int, int]) -> int:
        """Return the tile shown on the ``normal`` side of a block type."""
        spec = self._types.get(str(box_type % len(self._types))) or self._types.get("0", {})
        value: Any = spec.get("all", 0)
        for name in FACE_NAMES[normal]:
            value = spec.get(name, value)
        if isinstance(value, (list, tuple)):
            value = int(value[0]) + int(value[1]) * self.grid[0]
        return max(0, min(len(self.states) - 1, int(value)))

    def tint_at(self, x: float) -> Color:
        """Return the team tint for a block centred at ``x`` (red below 0, blue above)."""
        weight = min(1.0, abs(x) / self._blend) if self._blend > 0.0 else 1.0
        amount = self._tint * weight
        team = self._blue if x >= 0.0 else self._red
        r, g, b = (1.0 - amount + amount * float(c) for c in team[:3])
        return (r, g, b, 1.0)


def load_block_textures(cfg: Dict[str, Any], path: str = "models/cube.glb") -> Optional[BlockTextures]:
    """Load block textures, or return None so the map still draws untextured."""
    try:
        import gltf

        model = gltf.load_model(path)
        cube = model if isinstance(model, NodePath) else NodePath(model)
        colors = cfg.get("colors", {})
        return BlockTextures(
            cube,
            cfg.get("cube_atlas", {}),
            (colors.get("team_red", (0.85, 0.2, 0.1)), colors.get("team_blue", (0.15, 0.45, 0.95))),
        )
    except Exception as exc:
        print(f"[blocks] textures unavailable: {exc}")
        return None
