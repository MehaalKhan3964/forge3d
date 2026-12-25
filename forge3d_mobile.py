"""Storage estimates for Forge3D bundles. Runtime performance needs device profiling."""
from __future__ import annotations

import json
from pathlib import Path
import struct

from PIL import Image


def read_glb(path):
    with Path(path).open("rb") as f:
        head = f.read(20)
        if len(head) != 20:
            raise ValueError(f"Truncated GLB: {path}")
        magic, version, size, length, kind = struct.unpack("<4sIII4s", head)
        if (magic, version, size, kind) != (b"glTF", 2, Path(path).stat().st_size, b"JSON"):
            raise ValueError(f"Expected a GLB 2.0 file: {path}")
        doc = json.loads(f.read(length))
        n, kind = struct.unpack("<I4s", f.read(8))
        data = f.read(n)
        if len(data) != n or kind != b"BIN\x00":
            raise ValueError("Missing or incomplete binary buffer")
    return doc, data


def mip_bytes(w, h, block, byte_count=16):
    """Round each mip up to complete compression blocks, including the tail."""
    if min(w, h, block, byte_count) < 1:
        raise ValueError("Invalid dimensions or block format")
    total = 0
    while True:
        total += ((w + block - 1) // block) * ((h + block - 1) // block) * byte_count
        if (w, h) == (1, 1):
            return total
        w, h = max(1, w // 2), max(1, h // 2)


def estimate(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "asset_manifest.json").read_text(encoding="utf8"))
    levels = {}
    glbs = manifest["exports"].get("glb_by_lod", {})
    for key, triangles in manifest["lods"]["tris"].items():
        item = {"triangles": triangles}
        if key in glbs:
            path = folder / glbs[key]
            doc, _ = read_glb(path)
            primitives = [p for m in doc["meshes"] for p in m["primitives"]]
            accessors = doc["accessors"]
            positions = {p["attributes"]["POSITION"] for p in primitives}
            refs = {ref for p in primitives for ref in [*p["attributes"].values(), p["indices"]]}
            views = {accessors[ref]["bufferView"] for ref in refs}
            item.update(vertices=sum(accessors[i]["count"] for i in positions),
                        primitives=len(primitives), file_bytes=path.stat().st_size,
                        geometry_bytes=sum(doc["bufferViews"][i]["byteLength"] for i in views))
        levels[key] = item
    warnings = []
    previous = None
    for level, metrics in levels.items():
        if previous is not None and "vertices" in metrics and "vertices" in levels[previous]:
            if metrics["vertices"] >= levels[previous]["vertices"]:
                warnings.append(f"{level} has at least as many exported vertices as {previous}. Inspect UV and normal splits.")
            if metrics["geometry_bytes"] >= levels[previous]["geometry_bytes"]:
                warnings.append(f"{level} geometry buffer size did not decrease versus {previous}.")
        previous = level
    textures = {}
    for key, relative in manifest["textures"].items():
        if not relative:
            continue
        with Image.open(folder / relative) as im:
            w, h = im.size
        block = 4 if key == "normal" else 6
        textures[key] = {"width": w, "height": h, "astc_block": block,
                         "astc_full_mip_bytes": mip_bytes(w, h, block),
                         "rgba32_full_mip_bytes": mip_bytes(w, h, 1, 4)}
    report = {"name": manifest["name"], "device": manifest.get("device", "default"),
              "lods": levels, "textures": textures, "warnings": warnings,
              "astc_all_maps_bytes": sum(t["astc_full_mip_bytes"] for t in textures.values()),
              "astc_albedo_only_bytes": textures.get("albedo", {}).get("astc_full_mip_bytes"),
              "assumptions": ["Texture totals count each exported map once at source resolution with all mip levels.",
                              "ASTC 4x4 normals and 6x6 other maps. Unity import caps, streaming and shader use can change residency.",
                              "Geometry bytes count referenced GLB vertex and index buffer views. FBX import may split vertices.",
                              "No frame time, actual GPU memory, batching or frame rate was measured."]}
    (folder / "mobile_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(estimate(parser.parse_args().export), indent=2))
