"""CPU-only helpers for locally supplied IS-Net weights and rotational props."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def segment(image: Image.Image, weights: Path) -> Image.Image:
    """Use IS-Net general-use directly. No downloader, remote API or model discovery."""
    if not weights.is_file():
        raise ValueError(f"Expected local IS-Net general-use ONNX weights at {weights}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("Automatic masking needs onnxruntime in the Forge3D environment.") from exc
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    try:
        model = ort.InferenceSession(str(weights), sess_options=opts, providers=["CPUExecutionProvider"])
        rgb = image.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
        pixels = np.asarray(rgb, dtype=np.float32)
        data = (pixels / max(1., pixels.max()) - 0.5).transpose(2, 0, 1)[None]
        pred = model.run([model.get_outputs()[0].name], {model.get_inputs()[0].name: data})[0][0, 0]
    except Exception as exc:
        raise RuntimeError(f"IS-Net execution failed: {exc}") from exc
    if pred.ndim != 2 or not np.isfinite(pred).all() or np.ptp(pred) < 1e-6:
        raise ValueError("No foreground found. Supply a cutout or --image-mask.")
    values = (pred - pred.min()) / np.ptp(pred)
    return Image.fromarray(np.rint(values * 255).astype(np.uint8)).resize(image.size, Image.Resampling.LANCZOS)


def silhouette(source):
    """Return the largest upright cutout and its profile, sampled top to bottom."""
    from scipy.ndimage import gaussian_filter1d, label
    rgba = np.asarray(source.convert("RGBA"))
    labels, count = label(rgba[..., 3] >= 128)
    if not count or np.all(labels > 0):
        raise ValueError("Lathe needs a cutout. Supply a transparent PNG, --image-mask or --auto-mask.")
    fg = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    ys = np.flatnonzero(fg.any(axis=1))
    if len(ys) < 16:
        raise ValueError("Foreground is too small to revolve.")
    left = fg[ys].argmax(axis=1)
    right = fg.shape[1] - 1 - fg[ys, ::-1].argmax(axis=1)
    center = (left + right) / 2
    radius = (right - left + 1) / 2
    if np.std(center) > .16 * radius.max() or fg.sum() < .90 * (2 * radius).sum():
        raise ValueError("Lathe needs a centered upright solid silhouette without handles or holes.")
    height = len(ys)
    radius = gaussian_filter1d(radius.astype(float), max(.6, height / 620))
    return rgba, ys, center, radius


def lathe(source: Image.Image, folder: Path, resolution: int, sides: int = 24, rows: int = 48):
    """Revolve an upright silhouette. Mirror the visible half around the back."""
    from scipy.ndimage import map_coordinates
    rgba, ys, center, radius = silhouette(source)
    height = len(ys)
    # Follow the sharpest profile changes first to keep collars and lips.
    rings = [0, height - 1]
    while len(rings) < min(rows, height):
        error = np.abs(radius - np.interp(np.arange(height), rings, radius[rings]))
        if error.max() < .55:
            break
        rings.append(int(error.argmax()))
        rings.sort()

    # Project the photographed half onto the surface, keeping samples inside the mask.
    y = np.linspace(0, height - 1, resolution)
    angle = np.linspace(-math.pi, math.pi, resolution)
    r = np.maximum(np.interp(y, np.arange(height), radius) - max(1, height / 350), 0)
    x = np.interp(y, np.arange(height), center)[:, None] + r[:, None] * np.sin(angle)
    coords = (np.broadcast_to(y[:, None] + ys[0], x.shape), x)
    result = np.stack([map_coordinates(rgba[..., i], coords, order=1, mode="nearest") for i in range(3)], axis=2)
    Image.fromarray(result).save(folder / "texture.png")

    rings.reverse()
    lines = ["o Revolved", "s 1"]
    for k in rings:
        h = 1 - k / (height - 1)
        for i in range(sides):
            a = math.tau * i / sides - math.pi
            lines.append(f"v {radius[k]*math.sin(a)/height:.8f} {h:.8f} {radius[k]*math.cos(a)/height:.8f}")
        for i in range(sides + 1):
            lines.append(f"vt {i/sides:.8f} {h:.8f}")
    for j in range(len(rings) - 1):
        for i in range(sides):
            corners = [(j, i), (j, i+1), (j+1, i+1), (j+1, i)]
            lines.append("f " + " ".join(f"{a*sides+b%sides+1}/{a*(sides+1)+b+1}" for a,b in corners))
    for index, reverse in ((0, True), (len(rings) - 1, False)):
        ids = list(range(sides))
        # Increasing ring indices face +Y, so reverse the bottom cap.
        if reverse:
            ids.reverse()
        offset = len(rings) * (sides + 1) + (0 if reverse else sides)
        for i in range(sides):
            a = math.tau*i/sides
            lines.append(f"vt {0.5+.025*math.sin(a):.8f} {(0.01 if reverse else .99)+.008*math.cos(a):.8f}")
        lines.append("s off")
        lines.append("f " + " ".join(f"{index*sides+i+1}/{offset+i+1}" for i in ids))
    (folder / "mesh.obj").write_text("\n".join(lines)+"\n", encoding="ascii")
    return {"sides": sides, "rings": len(rings), "texture_size": resolution}
