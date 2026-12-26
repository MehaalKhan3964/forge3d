"""Reduce each closed component separately, preserving its assembly coordinates."""
import sys
from pathlib import Path
import bpy
import numpy as np

folder = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
for path in sorted(folder.glob("input*.npz")):
    data = np.load(path)
    v, f = data["v"], data["f"]
    base = bpy.data.meshes.new("Hull")
    base.vertices.add(len(v))
    base.vertices.foreach_set("co", v.ravel())
    base.loops.add(f.size)
    base.loops.foreach_set("vertex_index", f.ravel())
    base.polygons.add(len(f))
    base.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    base.update(calc_edges=True)
    base.validate()
    obj = bpy.data.objects.new("Hull", base)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    for level, target in enumerate(data["targets"]):
        mesh = base.copy()
        obj.data = mesh
        if len(mesh.polygons) > target:
            mod = obj.modifiers.new("Reduce", "DECIMATE")
            mod.ratio = float(target) / len(mesh.polygons)
            mod.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=mod.name)
        verts = np.asarray([tuple(vertex.co) for vertex in mesh.vertices])
        normals = np.asarray([tuple(vertex.normal) for vertex in mesh.vertices])
        faces = np.asarray([tuple(face.vertices) for face in mesh.polygons])
        if not len(faces) or len(faces) > target or faces.shape[1] != 3:
            raise RuntimeError(f"Failed budget for {path.name} at LOD{level}")
        np.savez(folder / f"{path.stem}-{level}.npz", v=verts, n=normals, f=faces)
    bpy.data.objects.remove(obj, do_unlink=True)
