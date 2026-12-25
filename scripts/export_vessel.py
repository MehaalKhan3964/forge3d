"""Blender bridge for revolved props. Material UVs stay attached to height at every LOD."""
import json
from math import sin, cos, pi, radians, atan2
from pathlib import Path
import runpy
import sys

import bpy
import bmesh


def create(name, profile, settings, mat=None):
    n = profile["sides"]
    rings = profile["rings"]
    h = settings["height"]
    pivot = 0.5 if settings["pivot"] == "center" else 0.
    vertices = []
    for y,r in rings:
        for i in range(n):
            angle = 2*pi*i/n - pi/2
            vertices.append((h*r*sin(angle), -h*r*cos(angle), h*(y-pivot)))
    faces, coords = [], []
    for j in range(len(rings)-1):
        for i in range(n):
            corners = [(j,i),(j,i+1),(j+1,i+1),(j+1,i)]
            faces.append([k*n+a%n for k,a in corners])
            # Exactly two matching half-wraps. A seam is allowed only at each side.
            coords.extend([(2*a/n-int(2*i/n), .025+.95*rings[k][0]) for k,a in corners])
    for row, ids in [(0,range(n-1,-1,-1)),(len(rings)-1,range(n))]:
        faces.append([row*n+i for i in ids])
        for i in ids:
            angle=2*pi*i/n
            coords.append((.5+.008*sin(angle), (.987 if row else .013) + .008*cos(angle)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    if mesh.validate():
        raise ValueError(f"{name} required unexpected mesh repairs")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    if any(not e.is_manifold or not e.is_contiguous for e in bm.edges) or bm.calc_volume(signed=True) <= 0:
        raise ValueError(f"{name} has open or inverted geometry")
    bm.free()
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles) != profile["triangles"] or any(t.area <= 0 for t in mesh.loop_triangles):
        raise ValueError(f"Invalid triangle count or area in {name}")
    if mat:
        mesh.materials.append(mat)
        uv = mesh.uv_layers.new(name="UVMap")
        for loop, pair in zip(uv.data, coords):
            loop.uv = pair
        for poly in mesh.polygons:
            poly.use_smooth = poly.index < len(faces)-2
        # Preserve the turned edges while smoothing the circumference even at low side counts.
        for edge in mesh.edges:
            a,b = edge.vertices
            if a//n != b//n:
                continue
            k = a//n
            if k in (0,len(rings)-1):
                edge.use_edge_sharp = True
                continue
            ys, rs = zip(*rings[k-1:k+2])
            slope = [atan2(rs[i+1]-rs[i],ys[i+1]-ys[i]) for i in (0,1)]
            edge.use_edge_sharp = abs(slope[1]-slope[0]) > radians(46)
    mesh.update()
    return obj


def main():
    start = sys.argv.index("--")+1
    settings = json.loads(Path(sys.argv.pop(start)).read_text(encoding="utf8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    exporter = runpy.run_path(str(Path(__file__).with_name("06_export_unity.py")))
    mat = exporter["_build_gltf_pbr_material"]("Vessel", sys.argv[sys.argv.index("--tex-dir")+1], "detailed")
    # FBX and OBJ should refer to the sibling textures folder.
    import shutil
    dest = Path(sys.argv[start]) / "textures"
    dest.mkdir(exist_ok=True)
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image.name in ("albedo.png","normal.png"):
            path = dest / node.image.name
            shutil.copyfile(Path(sys.argv[sys.argv.index("--tex-dir")+1])/path.name, path)
            colorspace = node.image.colorspace_settings.name
            node.image = bpy.data.images.load(str(path), check_existing=False)
            node.image.colorspace_settings.name = colorspace
    for i, profile in enumerate(settings["levels"]):
        create(f"Mesh_LOD{i}",profile,settings,mat)
    if settings["collider"]:
        create("Vessel_COL",settings["collider"],settings)
    exporter["main"]()


if __name__ == "__main__":
    main()
