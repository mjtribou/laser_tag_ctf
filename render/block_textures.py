"""Block textures and team tint for chunk meshes."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

from panda3d.core import (
    Filename,
    Material,
    MaterialAttrib,
    PNMImage,
    RenderState,
    SamplerState,
    Texture,
    TextureAttrib,
    TextureStage,
)

Color = Tuple[float, float, float, float]
Cell = Tuple[int, int, int]

# Outward face normal -> names accepted in the ``cube_atlas.types`` config.
FACE_NAMES = {
    (1, 0, 0): ("sides", "+x", "right"),
    (-1, 0, 0): ("sides", "-x", "left"),
    (0, 1, 0): ("sides", "+y", "front"),
    (0, -1, 0): ("sides", "-y", "back"),
    (0, 0, 1): ("+z", "top"),
    (0, 0, -1): ("-z", "bottom"),
}

# Image suffix -> (texture stage mode simplepbr reads it from, texture format).
MAPS = {
    "base": (TextureStage.M_modulate, Texture.F_srgb),
    "normal": (TextureStage.M_normal, Texture.F_rgb),
    "rough": (TextureStage.M_selector, Texture.F_rgb),
    "glow": (TextureStage.M_emission, Texture.F_srgb),
}


PATCH = 4  # blocks along each side of an area that shares one tile group

# One tile, or a group of tiles mixed together over a patch.
Option = Union[int, Tuple[int, ...]]


def _pick(options: Sequence[Any], cell: Cell) -> Any:
    """Choose an option from the block position: scattered, but always the same."""
    h = (cell[0] * 73856093) ^ (cell[1] * 19349663) ^ (cell[2] * 83492791)
    h = ((h & 0xFFFFFFFF) * 2654435761) & 0xFFFFFFFF
    return options[(h >> 16) % len(options)]


class BlockTextures:
    """Splits the texture atlas into one render state per tile.

    Separate repeating textures, rather than atlas coordinates, let a merged
    face spanning many blocks repeat its tile once per block. Tiles count from
    the bottom-left of the atlas, left to right.
    """

    def __init__(self, atlas_cfg: Dict[str, Any], team_colors: Tuple[Sequence[float], Sequence[float]]) -> None:
        self.grid = tuple(int(v) for v in atlas_cfg.get("grid", (4, 4)))
        self._types = {str(k): dict(v) for k, v in atlas_cfg.get("types", {}).items()} or {"0": {"all": 0}}
        tint = atlas_cfg.get("team_tint", {})
        self._tint = float(tint.get("intensity", 0.0)) if tint.get("enabled", True) else 0.0
        self._blend = 0.5 * float(tint.get("blend_width_m", 0.0))
        self._red, self._blue = team_colors
        self._options: Dict[Tuple[int, Cell], Tuple[Option, ...]] = {}

        prefix = str(atlas_cfg.get("images", "models/textures/blocks"))
        images = {}
        for name in MAPS:
            path = f"{prefix}_{name}.jpg"
            images[name] = PNMImage()
            if not images[name].read(Filename.fromOsSpecific(path)):
                raise FileNotFoundError(path)
        glow = float(atlas_cfg.get("glow", 1.0))
        material = Material("blocks")
        material.setBaseColor((1, 1, 1, 1))
        material.setMetallic(0.0)
        material.setRoughness(1.0)
        material.setEmission((glow, glow, glow, 1))
        stages = {}
        for name, (mode, _) in MAPS.items():
            stages[name] = TextureStage(f"block_{name}")
            stages[name].setMode(mode)
        self.states = []
        for tile in range(self.grid[0] * self.grid[1]):
            attrib = TextureAttrib.make()
            for name, image in images.items():
                attrib = attrib.addOnStage(stages[name], self._crop(name, image, tile))
            self.states.append(RenderState.make(attrib, MaterialAttrib.make(material)))

    def _crop(self, name: str, image: PNMImage, tile: int) -> Texture:
        cols, rows = self.grid
        width, height = image.getXSize() // cols, image.getYSize() // rows
        col, row = tile % cols, tile // cols
        # Keep the colour space, or sRGB textures come out too dark.
        part = PNMImage(width, height, image.getNumChannels(), image.getMaxval(), None, image.getColorSpace())
        # Image rows run top to bottom, tile rows bottom to top.
        part.copySubImage(image, 0, 0, col * width, (rows - 1 - row) * height, width, height)
        texture = Texture(f"block_{name}_{tile}")
        texture.load(part)
        texture.setFormat(MAPS[name][1])
        texture.setWrapU(SamplerState.WM_repeat)
        texture.setWrapV(SamplerState.WM_repeat)
        texture.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        texture.setMagfilter(SamplerState.FT_linear)
        texture.setAnisotropicDegree(8)
        return texture

    def _valid(self, value: Any) -> Option:
        if isinstance(value, (list, tuple)):
            return tuple(self._valid(v) for v in value) or (0,)
        return max(0, min(len(self.states) - 1, int(value)))

    def options_for(self, box_type: int, normal: Cell) -> Tuple[Option, ...]:
        """Return the tiles that may appear on the ``normal`` side of a block type."""
        key = (box_type, normal)
        if key not in self._options:
            spec = self._types.get(str(box_type % len(self._types))) or self._types.get("0", {})
            value: Any = spec.get("all", 0)
            for name in FACE_NAMES[normal]:
                value = spec.get(name, value)
            self._options[key] = self._valid(value if isinstance(value, (list, tuple)) else [value])
        return self._options[key]

    def tile_for(self, box_type: int, normal: Cell, cell: Cell) -> int:
        """Return the tile shown on one side of the block at ``cell``.

        If the options are groups, blocks in the same patch share a group, so
        surfaces form areas with their own character instead of random noise.
        """
        options = self.options_for(box_type, normal)
        if isinstance(options[0], tuple):
            options = _pick(options, tuple(c // PATCH for c in cell))
        return _pick(options, cell)

    def tint_at(self, x: float) -> Color:
        """Return the team tint for a block centred at ``x`` (red below 0, blue above)."""
        weight = min(1.0, abs(x) / self._blend) if self._blend > 0.0 else 1.0
        amount = self._tint * weight
        team = self._blue if x >= 0.0 else self._red
        r, g, b = (1.0 - amount + amount * float(c) for c in team[:3])
        return (r, g, b, 1.0)


def look_of(cfg: Dict[str, Any], name: str = "") -> Dict[str, Any]:
    """Return what blocks look like in arenas that ask for this look, or as usual."""
    return {**cfg.get("cube_atlas", {}), **cfg.get("looks", {}).get(name, {})}


def load_block_textures(cfg: Dict[str, Any], look: str = "") -> Optional[BlockTextures]:
    """Load block textures, or return None so the map still draws untextured."""
    try:
        colors = cfg.get("colors", {})
        return BlockTextures(
            look_of(cfg, look),
            (colors.get("team_red", (0.85, 0.2, 0.1)), colors.get("team_blue", (0.15, 0.45, 0.95))),
        )
    except Exception as exc:
        print(f"[blocks] textures unavailable: {exc}")
        return None
