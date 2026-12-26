"""Reduce components separately, packing the whole assembly into one UV atlas per LOD."""
from math import radians
from pathlib import Path
import sys

import bpy
import numpy as np


def read_mesh(path):
    with np.load(path) as data:
        v, f, targets = data["v"], data["f"], data["targets"]
    base = bpy.data.meshes.new(path.stem)
    base.vertices.add(len(v))
    base.vertices.foreach_set("co", v.ravel())
    base.loops.add(f.size)
    base.loops.foreach_set("vertex_index", f.ravel())
    base.polygons.add(len(f))
    base.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    base.update(calc_edges=True)
    base.validate()
    return base, targets


def reduce_part(name, base, target):
    obj = bpy.data.objects.new(name, base.copy())
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if len(obj.data.polygons) > target:
        mod = obj.modifiers.new("Reduce", "DECIMATE")
        mod.ratio = float(target) / len(obj.data.polygons)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if not 0 < len(obj.data.polygons) <= target:
        raise RuntimeError(f"Failed triangle budget for {name} (target {target})")
    return obj


def unwrap(objects, size):
    for obj in objects:
        obj.data.uv_layers.new(name="UVMap")
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=radians(66), island_margin=2/size,
                             margin_method="FRACTION", area_weight=.35)
    bpy.ops.object.mode_set(mode="OBJECT")


def main():
    folder = Path(sys.argv[-1])
    atlas = int(sys.argv[-2])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sources = {p.stem: read_mesh(p) for p in sorted(folder.glob("input*.npz"))}
    for level in range(3):
        objects = [reduce_part(name, base, targets[level]) for name,(base,targets) in sources.items()]
        if atlas:
            unwrap(objects, max(128, atlas >> level))
        for obj in objects:
            mesh = obj.data
            verts = np.asarray([tuple(vertex.co) for vertex in mesh.vertices])
            normals = np.asarray([tuple(vertex.normal) for vertex in mesh.vertices])
            faces = np.asarray([tuple(face.vertices) for face in mesh.polygons])
            if faces.shape[1] != 3:
                raise RuntimeError(f"Expected triangles for {obj.name}")
            arrays = dict(v=verts, n=normals, f=faces)
            if atlas:
                uv = np.asarray([tuple(loop.uv) for loop in mesh.uv_layers.active.data])
                uv[:,1] = 1-uv[:,1]
                arrays["uv"] = uv
            np.savez(folder / f"{obj.name}-{level}.npz", **arrays)
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    main()
