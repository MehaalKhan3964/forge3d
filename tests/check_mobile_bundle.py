"""Check a mobile export in a fresh background Blender process.

blender -b --factory-startup --python-exit-code 1 -P tests/check_mobile_bundle.py -- out/crate/export
"""
import json
from pathlib import Path
import struct
import sys


def check_glb(path, triangles, packed_mask):
    data = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON"), path
    doc = json.loads(data[20:20 + length])
    assert len(doc["meshes"]) == 1, f"Expected a single LOD in {path}"
    primitives = doc["meshes"][0]["primitives"]
    assert all(p.get("mode", 4) == 4 for p in primitives), "Expected triangles"
    assert sum(doc["accessors"][p["indices"]]["count"] for p in primitives) == triangles * 3, path
    if packed_mask:
        mat = doc["materials"][primitives[0]["material"]]
        assert mat["occlusionTexture"]["index"] == mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"], path


def check_bundle(folder):
    import bpy
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Use a fresh background Blender process without a loaded file")
    manifest = json.loads((folder / "asset_manifest.json").read_text(encoding="utf-8"))
    levels = manifest["lods"]
    count = len(levels["names"])
    assert 1 <= count <= 4
    heights = levels["screen_relative_heights"]
    assert len(heights) == count and all(0 < h < prev for h, prev in zip(heights, [1] + heights))
    keys = [f"LOD{i}" for i in range(count)]
    counts = [levels["tris"][key] for key in keys]
    assert all(a > b > 0 for a, b in zip(counts, counts[1:])) and counts[0] > 0
    glbs = manifest["exports"]["glb_by_lod"]
    assert set(glbs) == set(keys), "Export with --glb-lods to check every level"
    for key, name in glbs.items():
        check_glb(folder / name, levels["tris"][key], bool(manifest["textures"].get("mask_orm")))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(folder / manifest["fbx_file"]))
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.name.endswith("_COL")]
    assert sorted(o.name for o in meshes) == sorted(levels["names"]), "Unexpected FBX renderers"
    for name, triangles in zip(levels["names"], counts):
        mesh = bpy.data.objects[name].data
        mesh.calc_loop_triangles()
        assert len(mesh.loop_triangles) == triangles, name
    print(f"PASS: {count} LODs, FBX, standalone GLBs and manifest. QA status: {manifest['qa']['verdict']}")


if __name__ == "__main__":
    check_bundle(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
