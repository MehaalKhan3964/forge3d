"""Combine opaque, static Forge3D GLBs into one GLB with shared textures and one material."""
import argparse
import copy
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge3d_mobile import read_glb


def build_atlas(sources, target, tile=256, pad=4, spacing=0):
    if not math.isfinite(spacing) or spacing < 0:
        raise ValueError("Spacing must be finite and nonnegative.")
    if len(sources) < 2 or tile < 16 or not 1 <= pad < tile // 4:
        raise ValueError("Use at least two GLBs, tile >= 16 and positive padding below a quarter tile.")
    if target.exists():
        raise ValueError(f"Choose a new output file: {target}")
    columns = 1 << math.ceil(math.log2(math.ceil(math.sqrt(len(sources)))))
    rows = 1 << math.ceil(math.log2(math.ceil(len(sources) / columns)))
    width, height = columns * tile, rows * tile
    if max(width, height) > 4096:
        raise ValueError("Atlas exceeds 4096px. Reduce tile size or split the group.")
    data = bytearray()
    doc = {"asset": {"version": "2.0", "generator": "Forge3D"}, "scene": 0,
           "scenes": [{"nodes": list(range(len(sources)))}], "nodes": [], "meshes": [],
           "accessors": [], "bufferViews": [], "textures": [], "images": []}

    def append(payload):
        data.extend(b"\0" * (-len(data) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(payload)})
        data.extend(payload)
        return len(doc["bufferViews"]) - 1

    layers = {}
    originals = []
    for index, path in enumerate(sources):
        obj, blob = read_glb(path)
        if (obj.get("skins") or obj.get("animations") or len(obj["nodes"]) != 1
                or len(obj["meshes"]) != 1 or len(obj["meshes"][0]["primitives"]) != 1
                or obj.get("extensionsRequired")):
            raise ValueError(f"{path} needs one static, uncompressed Forge3D mesh.")
        prim = obj["meshes"][0]["primitives"][0]
        if prim.get("targets") or prim.get("mode", 4) != 4 or "indices" not in prim:
            raise ValueError("Only indexed triangles without morph targets are supported")
        material = obj["materials"][prim["material"]]
        pbr = material["pbrMetallicRoughness"]
        if material.get("alphaMode", "OPAQUE") != "OPAQUE" or "emissiveTexture" in material:
            raise ValueError("Transparent or emissive materials need a separate atlas")
        if any(k.endswith("Texture") and isinstance(v, dict) and (v.get("texCoord",0) or v.get("extensions"))
               for group in (material, pbr) for k,v in group.items()):
            raise ValueError("Atlas requires untransformed UV0")
        maps = [pbr["baseColorTexture"], material["normalTexture"], pbr["metallicRoughnessTexture"]]
        if material["occlusionTexture"]["index"] != maps[2]["index"]:
            raise ValueError("Expected Forge3D packed occlusion/roughness/metallic")
        shared = copy.deepcopy(material)
        shared["name"] = "Forge3D_Atlas"
        shared["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 0
        shared["normalTexture"]["index"] = 1
        shared["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] = 2
        shared["occlusionTexture"]["index"] = 2
        if doc.setdefault("materials", [shared])[0] != shared:
            raise ValueError("Material factors must match for a shared material")
        ox, oy = (index % columns) * tile, (index // columns) * tile
        inner = tile - pad * 2
        for key, ref in zip(("albedo", "normal", "orm"), maps):
            image = obj["images"][obj["textures"][ref["index"]]["source"]]
            view = obj["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(BytesIO(blob[start:start + view["byteLength"]])) as im:
                rgb = im.convert("RGB").resize((inner, inner), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb)
            if key == "normal":
                vectors = arr.astype(np.float32) / 127.5 - 1
                vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
                arr = np.rint(127.5 * (vectors + 1)).astype(np.uint8)
            pixels = np.pad(arr, ((pad,pad),(pad,pad),(0,0)), mode="edge")
            if key not in layers:
                layers[key] = Image.new("RGB", (width, height))
            layers[key].paste(Image.fromarray(pixels), (ox, oy))

        def accessor(src, uv=False):
            a = copy.deepcopy(obj["accessors"][src])
            view = obj["bufferViews"][a["bufferView"]]
            if "byteStride" in view or "sparse" in a:
                raise ValueError("Interleaved and sparse buffers are unsupported")
            start = view.get("byteOffset", 0)
            raw = bytearray(blob[start:start + view["byteLength"]])
            if uv:
                if a["type"] != "VEC2" or a["componentType"] != 5126:
                    raise ValueError("Expected float UV0 coordinates")
                coords = np.frombuffer(raw, "<f4", a["count"] * 2, a.get("byteOffset",0)).reshape(-1,2)
                if not np.isfinite(coords).all() or coords.min() < -1e-5 or coords.max() > 1.00001:
                    raise ValueError(f"Tiling UVs cannot be packed safely: {path}")
                coords[:] = (coords * inner + (ox + pad, oy + pad)) / (width, height)
                a["min"], a["max"] = coords.min(0).tolist(), coords.max(0).tolist()
            a["bufferView"] = append(raw)
            doc["accessors"].append(a)
            return len(doc["accessors"]) - 1

        attrs = {k: accessor(v, k == "TEXCOORD_0") for k,v in prim["attributes"].items()}
        if "TEXCOORD_0" not in attrs:
            raise ValueError("Missing UV0")
        new = {"indices": accessor(prim["indices"]), "attributes": attrs, "material": 0}
        doc["meshes"].append({"name": path.stem, "primitives": [new]})
        node = dict(obj["nodes"][0], mesh=index, name=path.stem)
        if spacing:
            offset = (index - (len(sources) - 1) / 2) * spacing
            if "matrix" in node:
                node["matrix"][12] += offset
            else:
                node.setdefault("translation", [0., 0., 0.])[0] += offset
        doc["nodes"].append(node)
        originals.append({"source": path.name, "region_px": [ox+pad, oy+pad, inner, inner]})
    for i, (key, im) in enumerate(layers.items()):
        stream = BytesIO()
        im.save(stream, format="PNG")
        doc["images"].append({"bufferView": append(stream.getvalue()), "name": key, "mimeType": "image/png"})
        doc["textures"].append({"source": i})
    doc["extras"] = {"tiles": originals, "padding_px": pad}
    doc["buffers"] = [{"byteLength": len(data)}]
    raw = json.dumps(doc, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    data.extend(b"\0" * (-len(data) % 4))
    with target.open("xb") as out:
        out.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(raw) + len(data), len(raw), b"JSON"))
        out.write(raw)
        out.write(struct.pack("<I4s",len(data),b"BIN\0"))
        out.write(data)
    return width, height


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tile", type=int, choices=[64,128,256,512,1024], default=256)
    parser.add_argument("--padding", type=int, default=4)
    parser.add_argument("--spacing", type=float, default=0, help="Optional X spacing for previewing co-located props")
    args = parser.parse_args()
    try:
        print("Atlas dimensions:", build_atlas(args.inputs, args.out, args.tile, args.padding, args.spacing))
    except (ValueError, KeyError, OSError, IndexError, struct.error) as exc:
        parser.error(f"Cannot pack atlas: {exc}")
