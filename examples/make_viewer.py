"""Build a self-contained interactive comparison from static Forge3D exports."""
import argparse
import base64
import json
from pathlib import Path
import sys
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forge3d_mobile import read_glb, estimate


def encode(data):
    return base64.b64encode(data).decode("ascii")


def bundle(folder, web=None):
    report = estimate(folder)
    man = json.loads((folder/"asset_manifest.json").read_text(encoding="utf-8"))
    files = man["exports"]["glb_by_lod"]
    levels = []
    maps = []
    binary_offset = None
    for key, file in files.items():
        doc, raw = read_glb(folder/file)
        if len(doc["meshes"]) != 1 or "skins" in doc or len(doc["meshes"][0]["primitives"]) != 1:
            raise ValueError("Viewer expects a single static mesh")
        prim = doc["meshes"][0]["primitives"][0]

        def extract(i):
            a = doc["accessors"][i]
            view = doc["bufferViews"][a["bufferView"]]
            if "byteStride" in view or "sparse" in a:
                raise ValueError("Expected contiguous attributes")
            dtype = {5121:"u1", 5123:"<u2", 5125:"<u4", 5126:"<f4"}[a["componentType"]]
            components = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
            return np.frombuffer(raw, dtype, a["count"]*components, view.get("byteOffset",0)+a.get("byteOffset",0))

        attr = prim["attributes"]
        if not levels:
            binary_offset = (folder/file).stat().st_size - len(raw)
            material = doc["materials"][prim["material"]]
            pbr = material["pbrMetallicRoughness"]
            for ref in (pbr["baseColorTexture"], material["normalTexture"], pbr["metallicRoughnessTexture"]):
                image = doc["images"][doc["textures"][ref["index"]]["source"]]
                view = doc["bufferViews"][image["bufferView"]]
                offset = view.get("byteOffset", 0)
                if web:
                    maps.append([offset, view["byteLength"], image["mimeType"]])
                else:
                    maps.append("data:"+image["mimeType"]+";base64,"+encode(raw[offset:offset+view["byteLength"]]))
        pos = extract(attr["POSITION"]).reshape(-1,3).copy()
        low, high = pos.min(axis=0), pos.max(axis=0)
        pos = (pos - (low+high)*.5) / max(high-low)
        levels.append(dict(label=key, p=encode(pos.tobytes()), n=encode(extract(attr["NORMAL"]).tobytes()),
                           uv=encode(extract(attr["TEXCOORD_0"]).tobytes()),
                           tangent=encode(extract(attr["TANGENT"]).tobytes()),
                           idx=encode(extract(prim["indices"]).astype("<u4").tobytes()), **report["lods"][key]))
    assert levels
    url = None
    if web:
        filename = Path(files["LOD0"]).name
        shutil.copyfile(folder/filename, web/filename)
        url = "studio/" + filename
    return dict(url=url, binaryOffset=binary_offset, levels=levels, qa=man["qa"], name=man["name"], warnings=report["warnings"],
                memory=report["astc_all_maps_bytes"], size=report["textures"]["albedo"]["width"],
                maps=maps, generation=man.get("generation", {}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exports", nargs="+", type=Path, help="Export folders, image reconstruction first")
    ap.add_argument("--reference", type=Path, required=True, help="Reference PNG")
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="Standalone HTML for offline viewing")
    target.add_argument("--web", action="store_true", help="Update the curated Pages samples in docs/studio")
    args = ap.parse_args()
    web = ROOT / "docs" / "studio" if args.web else None
    if web:
        web.mkdir(exist_ok=True)
    model = {"assets":[bundle(f, web) for f in args.exports]}
    if web:
        shutil.copyfile(args.reference, web/"reference.png")
        model["ref"] = "studio/reference.png"
    else:
        model["ref"] = "data:image/png;base64," + encode(args.reference.read_bytes())
    data = "const scene=" + json.dumps(model, separators=(",",":")).replace("<", "\\u003c") + ";"
    if web:
        (web/"scene.js").write_text(data+"\n", encoding="utf-8")
    else:
        html = (ROOT/"docs"/"index.html").read_text(encoding="utf-8")
        script = '<script src="studio/scene.js"></script>'
        args.out.write_text(html.replace(script, "<script>"+data+"</script>"), encoding="utf-8")
