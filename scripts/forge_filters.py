"""Share SciPy operations between Blender and the Python CLI across Python ABI versions."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

try:
    from scipy import ndimage
except ModuleNotFoundError as exc:
    if exc.name != "scipy" or __name__ == "__main__":
        raise
    ndimage = None


def _external(operation, data, parameter=0):
    python = os.environ.get("FORGE3D_HOST_PYTHON")
    if not python:
        raise RuntimeError("SciPy missing in Blender. Run via forge3d.py or set FORGE3D_HOST_PYTHON to a Python executable with SciPy.")
    with tempfile.TemporaryDirectory(prefix="forge3d-") as directory:
        root = Path(directory)
        np.save(root / "input.npy", data, allow_pickle=False)
        subprocess.run([python, str(Path(__file__).resolve()), operation, directory, str(parameter)], check=True)
        with np.load(root / "output.npz", allow_pickle=False) as result:
            return tuple(result[key] for key in result.files)


def solidify(grid, humanoid):
    if ndimage is None:
        return _external("solidify", grid, int(humanoid))[0]
    if not humanoid:
        return ndimage.binary_fill_holes(grid)
    # Seal one-voxel gaps, fill horizontal slices and 3D cavities, then erode back.
    solid = ndimage.binary_dilation(grid)
    for z in range(grid.shape[2]):
        solid[:, :, z] = ndimage.binary_fill_holes(solid[:, :, z])
    return ndimage.binary_erosion(ndimage.binary_fill_holes(solid))


def keep_components(solid):
    if ndimage is None:
        return _external("components", solid)[0]
    labels, count = ndimage.label(solid)
    if count <= 1:
        return solid
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = sizes >= max(sizes.max() * 0.003, 30)
    return keep[labels]


def distance_indices(mask):
    if ndimage is None:
        return _external("distance", mask)
    return ndimage.distance_transform_edt(mask, return_indices=True)


def gaussian_filter(data, sigma):
    if ndimage is None:
        return _external("gaussian", data, sigma)[0]
    return ndimage.gaussian_filter(data, sigma=sigma)


if __name__ == "__main__":
    op, path, arg = sys.argv[1:]
    data = np.load(Path(path) / "input.npy", allow_pickle=False)
    result = {
        "solidify": lambda: (solidify(data, bool(int(arg))),),
        "components": lambda: (keep_components(data),),
        "distance": lambda: distance_indices(data),
        "gaussian": lambda: (gaussian_filter(data, float(arg)),),
    }[op]()
    np.savez(Path(path) / "output.npz", *result)
