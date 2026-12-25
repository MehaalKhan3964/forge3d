"""Convert flat Comfy Tatami map exports to a UV-ready Forge3D material."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def pack_material(src: Path, dst: Path, size: int, normal_format: str) -> None:
    """Inputs are matching 8-bit PNGs. Color is sRGB, data maps are linear."""
    if src.resolve() == dst.resolve():
        raise ValueError("Use a separate output directory to protect the original normal map")
    maps = {}
    for name in ("basecolor", "normal", "roughness", "ao", "metallic"):
        path = src / f"{name}.png"
        if name == "metallic" and not path.exists():
            continue
        with Image.open(path) as image:
            if image.mode not in ("L", "RGB", "RGBA") or (name in ("basecolor", "normal") and image.mode == "L"):
                raise ValueError(f"Expected 8-bit color or grayscale data in {path}")
            mode = "RGB" if name in ("basecolor", "normal") else "L"
            maps[name] = image.convert(mode)

    write_maps(maps, dst, size, normal_format)


def write_maps(maps: dict[str, Image.Image], dst: Path, size: int, normal_format: str) -> None:
    """Inputs are RGB albedo and normals, with L-mode scalar channels."""
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise ValueError(f"Choose an empty output directory: {dst}")
    extent = maps["basecolor"].size
    if extent[0] != extent[1] or any(im.size != extent for im in maps.values()):
        raise ValueError("All maps must have matching square dimensions")
    if normal_format not in ("directx", "opengl"):
        raise ValueError("Specify directx or opengl normals")
    if size <= 0:
        raise ValueError("Size must be positive")

    target = (min(size, extent[0]),) * 2

    def resize_float(channel):
        return np.asarray(Image.fromarray(channel).resize(target, Image.Resampling.BOX))

    def quantize(values):
        return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)

    # Average albedo in linear light. Filtering encoded sRGB darkens contrast edges.
    channels = []
    for channel in maps["basecolor"].split():
        c = np.asarray(channel, dtype=np.float32) / 255
        c = resize_float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))
        channels.append(quantize(np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)))
    albedo = Image.fromarray(np.stack(channels, axis=-1))

    normal = np.stack([resize_float(np.asarray(c, dtype=np.float32)) for c in maps["normal"].split()], axis=-1)
    normal = normal / 127.5 - 1
    if normal_format == "directx":
        normal[..., 1] *= -1
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0.01)
    normal[length[..., 0] <= 0.01] = (0, 0, 1)
    tangent = Image.fromarray(quantize(normal * 0.5 + 0.5))

    zero = Image.new("L", target, 0)
    metal = maps.get("metallic", zero).resize(target, Image.Resampling.BOX)
    ao = maps["ao"].resize(target, Image.Resampling.BOX)
    smooth = maps["roughness"].resize(target, Image.Resampling.BOX).point(lambda v: 255 - v)
    mask = Image.merge("RGBA", (metal, ao, zero, smooth))

    dst.mkdir(parents=True, exist_ok=True)
    for name, image in (("albedo", albedo), ("normal", tangent), ("mask_orm", mask)):
        image.save(dst / f"{name}.png")
