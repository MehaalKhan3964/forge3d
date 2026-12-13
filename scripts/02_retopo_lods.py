"""Stage 2: Retopology and Mobile LOD Chain Generation (LOD0, LOD1, LOD2).

CLI:
    blender -b <stage1_blend> -P 02_retopo_lods.py -- <out_blend> \
        --type <humanoid|creature|prop> \
        --style <auto|detailed|faceted> \
        --budgets <budgets.json> \
        [--role <hero|npc>] \
        [--remesher <quadriflow|autoremesher|decimate>] \
        --report <stage2.json>

Outputs `<out_blend>` containing:
  - `Source_High` (preserved from Stage 1 for baking)
  - `Mesh_LOD0`, `Mesh_LOD1`, `Mesh_LOD2` (strictly manifold, 0 loose verts, 0 zero-area faces,
    outward normals, strictly decreasing triangle counts LOD2 < LOD1 < LOD0 <= budget, scale 1,1,1)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import bmesh
import bpy
import mathutils
from mathutils.bvhtree import BVHTree
import numpy as np

def _find_autoremesher() -> str:
    env_p = os.environ.get("FORGE3D_AUTOREMESHER", "").strip()
    if env_p and os.path.isfile(env_p):
        return env_p
    which_p = shutil.which("autoremesher")
    if which_p and os.path.isfile(which_p):
        return which_p
    exe_name = "autoremesher.exe" if os.name == "nt" else "autoremesher"
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        repo_root / "tools" / "autoremesher" / exe_name,
        repo_root.parent / "tools" / "autoremesher" / exe_name,
    ):
        if cand.is_file():
            return str(cand)
    return ""


AUTOREMESHER_EXE = _find_autoremesher()


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Stage 2: Retopo & Mobile LOD generation")
    ap.add_argument("out_blend", type=str, help="Output .blend path")
    ap.add_argument(
        "--type",
        dest="asset_type",
        default="humanoid",
        choices=["humanoid", "hero", "npc", "clothes", "creature", "animal", "prop", "vehicle", "weapon"],
        help="Asset category",
    )
    ap.add_argument(
        "--role",
        default="",
        choices=["", "hero", "npc", "clothes", "creature", "animal", "prop", "vehicle", "weapon"],
        help="Optional explicit budget profile override",
    )
    ap.add_argument(
        "--target-tris",
        type=int,
        default=0,
        help="Optional explicit LOD0 target triangle override",
    )
    ap.add_argument(
        "--style",
        default="auto",
        choices=["auto", "detailed", "faceted", "stylized_quad"],
        help="Visual/retopo style",
    )
    ap.add_argument(
        "--remesher",
        default="auto",
        choices=["auto", "quadriflow", "autoremesher", "decimate"],
        help="Primary retopo engine before protected-decimate fallback",
    )
    ap.add_argument(
        "--sharp-angle",
        type=float,
        default=38.0,
        help="Normal-angle threshold in degrees for hard edges and weighted normals",
    )
    ap.add_argument(
        "--symmetry",
        default="auto",
        choices=["auto", "on", "off"],
        help="Mirror quad retopology across X=0 when source geometry is symmetric",
    )
    ap.add_argument(
        "--lods",
        type=int,
        default=3,
        help="Number of LOD meshes to generate (1..4)",
    )
    ap.add_argument(
        "--hard-flat",
        action="store_true",
        help="Force flat face shading instead of weighted face normals",
    )
    ap.add_argument("--budgets", type=str, required=True, help="Path to config/budgets.json")
    ap.add_argument("--report", type=str, required=True, help="Output JSON report path")
    return ap.parse_args(argv)


def is_humanoid_type(asset_type: str) -> bool:
    return asset_type in ("humanoid", "hero", "npc")


def load_profile(budgets_path: str, asset_type: str, role: str) -> tuple[str, dict, dict]:
    with open(budgets_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    type_map = cfg.get("type_to_profile", {})
    key = role if role else type_map.get(asset_type, asset_type)
    if key in type_map:
        key = type_map[key]
    profile_name = key if key in cfg.get("profiles", {}) else "hero"
    profile = cfg["profiles"][profile_name]
    pipeline = cfg.get("pipeline", {})
    return profile_name, profile, pipeline


def mesh_stats(obj: bpy.types.Object) -> dict:
    me = obj.data
    me.calc_loop_triangles()
    bm = bmesh.new()
    bm.from_mesh(me)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    bdry_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    multi_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    loose_verts = sum(1 for v in bm.verts if len(v.link_faces) == 0)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    bm.free()

    me.update()
    bpy.context.view_layer.update()
    n = len(me.vertices)
    if n > 0:
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mat = np.array(obj.matrix_world, dtype=np.float64)
        co = co @ mat[:3, :3].T + mat[:3, 3]
        bmin = co.min(axis=0)
        bmax = co.max(axis=0)
    else:
        bmin = np.zeros(3)
        bmax = np.zeros(3)
    return {
        "verts": len(me.vertices),
        "polygons": len(me.polygons),
        "triangles": len(me.loop_triangles),
        "quad_ratio": round(quads / max(len(me.polygons), 1), 3),
        "non_manifold_edges": nm_edges,
        "boundary_edges": bdry_edges,
        "multi_face_edges": multi_edges,
        "loose_verts": loose_verts,
        "zero_area_faces": zero_faces,
        "bbox_min": [round(float(x), 5) for x in bmin],
        "bbox_max": [round(float(x), 5) for x in bmax],
    }


def tri_count(obj: bpy.types.Object) -> int:
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def repair_manifold_mesh(obj: bpy.types.Object, weld_dist: float = 1e-5, max_iters: int = 20) -> dict:
    """Repair non-manifold edges, loose geometry, zero-area faces, and inconsistent normals."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)

    diag = 1.0
    if bm.verts:
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        diag = max(math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2), 1e-4)
    slit_thresh = max(diag * 0.015, 1e-4)

    # 1. Weld close vertices ONLY if mesh already has non-manifold / loose defects or explicit coarse weld
    bm.edges.ensure_lookup_table()
    has_nm = any(not e.is_manifold for e in bm.edges)
    has_loose = any(len(v.link_faces) == 0 for v in bm.verts)
    if has_nm or has_loose or weld_dist > 1e-4:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)

    def _fill_and_clean_step(prune_stub_faces: bool = False) -> bool:
        """Run one repair pass; return True if topology changed."""
        changed = False
        wire_e = [e for e in bm.edges if len(e.link_faces) == 0]
        if wire_e:
            bmesh.ops.delete(bm, geom=wire_e, context="EDGES")
            changed = True
        loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
            changed = True
        zero_f = [f for f in bm.faces if f.calc_area() < 1e-10]
        if zero_f:
            bmesh.ops.delete(bm, geom=zero_f, context="FACES")
            changed = True

        # Resolve >2-face (non-manifold interior/fin) edges by deleting smallest fin/interior face
        multi_e = [e for e in bm.edges if len(e.link_faces) > 2]
        if multi_e:
            to_del = set()
            for e in multi_e:
                faces_sorted = sorted(
                    e.link_faces,
                    key=lambda f: (
                        sum(1 for fe in f.edges if len(fe.link_faces) == 1) == 0,
                        f.calc_area(),
                    ),
                )
                for extra_f in faces_sorted[: len(faces_sorted) - 2]:
                    to_del.add(extra_f)
            if to_del:
                bmesh.ops.delete(bm, geom=list(to_del), context="FACES")
                return True

        # Split bowtie / non-manifold boundary vertices so figure-8 loops become fillable simple cycles
        bowtie_v = [v for v in bm.verts if sum(1 for e in v.link_edges if len(e.link_faces) == 1) > 2]
        if bowtie_v:
            split_edges = [e for v in bowtie_v for e in v.link_edges if len(e.link_faces) >= 2]
            if split_edges:
                try:
                    bmesh.ops.split_edges(bm, edges=split_edges[:256])
                    return True
                except Exception:
                    pass

        # Close open boundary holes (sides=0 removes arbitrary 64-edge limit)
        bdry_e = [e for e in bm.edges if len(e.link_faces) == 1]
        if bdry_e:
            try:
                res = bmesh.ops.holes_fill(bm, edges=bdry_e, sides=0)
                filled = res.get("faces", [])
                if filled:
                    bmesh.ops.triangulate(bm, faces=filled)
                    return True
            except Exception:
                pass
            try:
                res2 = bmesh.ops.edgenet_fill(bm, edges=bdry_e, sides=0)
                if res2.get("faces"):
                    bmesh.ops.triangulate(bm, faces=res2["faces"])
                    return True
            except Exception:
                pass
            try:
                res3 = bmesh.ops.triangle_fill(bm, edges=bdry_e)
                if res3.get("faces"):
                    return True
            except Exception:
                pass
            tiny_bdry = [e for e in bdry_e if e.calc_length() < slit_thresh]
            if tiny_bdry:
                try:
                    bmesh.ops.collapse(bm, edges=tiny_bdry)
                    return True
                except Exception:
                    pass
            if prune_stub_faces:
                stub_faces = [f for f in bm.faces if sum(1 for fe in f.edges if len(fe.link_faces) == 1) >= 2]
                if not stub_faces:
                    stub_faces = [f for f in bm.faces if any(len(fe.link_faces) == 1 for fe in f.edges)]
                if stub_faces and len(stub_faces) < max(len(bm.faces) // 3, 16):
                    bmesh.ops.delete(bm, geom=stub_faces, context="FACES")
                    return True
        return changed

    for it in range(max_iters):
        if not _fill_and_clean_step(prune_stub_faces=(it >= max_iters // 2)):
            break

    # Remove tiny disconnected specks (< 0.2% total faces and < 2.5% main diag), protecting closed boxes
    bm.faces.ensure_lookup_table()
    visited = [False] * len(bm.faces)
    islands = []
    for i, f in enumerate(bm.faces):
        if visited[i]:
            continue
        comp = []
        q = deque([f])
        visited[i] = True
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if not visited[nf.index]:
                        visited[nf.index] = True
                        q.append(nf)
        islands.append(comp)
    if len(islands) > 1:
        islands.sort(key=len, reverse=True)
        main_verts = {v for f in islands[0] for v in f.verts}
        mxs = [v.co.x for v in main_verts]
        mys = [v.co.y for v in main_verts]
        mzs = [v.co.z for v in main_verts]
        main_diag = max(
            math.sqrt((max(mxs) - min(mxs)) ** 2 + (max(mys) - min(mys)) ** 2 + (max(mzs) - min(mzs)) ** 2),
            1e-4,
        )
        min_keep = max(int(len(bm.faces) * 0.002), 4)
        drop = []
        for isl in islands[1:]:
            if len(isl) >= min_keep:
                continue
            is_closed_box = len(isl) >= 4 and all(len(e.link_faces) == 2 for f in isl for e in f.edges)
            if is_closed_box:
                continue
            iverts = {v for f in isl for v in f.verts}
            ixs = [v.co.x for v in iverts]
            iys = [v.co.y for v in iverts]
            izs = [v.co.z for v in iverts]
            idiag = math.sqrt((max(ixs) - min(ixs)) ** 2 + (max(iys) - min(iys)) ** 2 + (max(izs) - min(izs)) ** 2)
            if idiag < 0.025 * main_diag:
                drop.extend(isl)
        if drop:
            bmesh.ops.delete(bm, geom=drop, context="FACES")

    # Final cleanup of loose elements, degenerate faces, and any remaining non-manifold edges
    for it in range(16):
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)
        if not _fill_and_clean_step(prune_stub_faces=(it >= 3)):
            break
    # Strict manifold guarantee: split pinched 4+/6+ multi-face seams first, strip residual stubs, and recap
    for it_m in range(12):
        multi_e = [e for e in bm.edges if len(e.link_faces) > 2]
        if multi_e:
            try:
                bmesh.ops.split_edges(bm, edges=multi_e[:512])
            except Exception:
                pass
            _fill_and_clean_step(prune_stub_faces=True)
            continue
        nm_e = [e for e in bm.edges if not e.is_manifold]
        if not nm_e:
            break
        bad_faces = list({
            f for e in nm_e for f in e.link_faces
            if sum(1 for fe in f.edges if not fe.is_manifold) >= 2 or len(e.link_faces) != 2
        })
        if not bad_faces:
            bad_faces = list({f for e in nm_e for f in e.link_faces})
        if bad_faces and len(bad_faces) < max(len(bm.faces) // 2, 16):
            bmesh.ops.delete(bm, geom=bad_faces, context="FACES")
            _fill_and_clean_step(prune_stub_faces=True)
        else:
            break

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _orient_closed_shells_outward(bm)
    bm.to_mesh(me)
    bm.free()
    me.update()

    return mesh_stats(obj)


def _orient_closed_shells_outward(bm: bmesh.types.BMesh) -> None:
    """Orient each closed contiguous manifold shell outward using exact signed volume."""
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    vis = set()
    for seed in bm.faces:
        if seed.index in vis:
            continue
        comp = []
        q = deque([seed])
        vis.add(seed.index)
        while q:
            cf = q.popleft()
            comp.append(cf)
            for ce in cf.edges:
                for nf in ce.link_faces:
                    if nf.index not in vis:
                        vis.add(nf.index)
                        q.append(nf)
        edges = {ce for cf in comp for ce in cf.edges}
        if edges and all(ce.is_manifold and ce.is_contiguous for ce in edges):
            sv = 0.0
            for cf in comp:
                vs = [v.co for v in cf.verts]
                for i in range(1, len(vs) - 1):
                    sv += vs[0].dot(vs[i].cross(vs[i + 1])) / 6.0
            if sv < 0.0:
                bmesh.ops.reverse_faces(bm, faces=comp)


def ensure_grounded_identity(obj: bpy.types.Object, center_xy: bool = True) -> None:
    """Keep scale (1,1,1), rotation (0,0,0), location (0,0,0), and honor Stage 1 pivot mode."""
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mat = np.array(obj.matrix_world, dtype=np.float64)
    co = co @ mat[:3, :3].T + mat[:3, 3]
    sc = bpy.context.scene
    preserve_origin = bool(sc.get("forge3d_preserve_origin", False))
    pivot_mode = str(sc.get("forge3d_pivot_mode", "bottom"))
    if not preserve_origin:
        vmin = co.min(axis=0)
        vmax = co.max(axis=0)
        if pivot_mode == "center":
            co -= 0.5 * (vmin + vmax)
        else:
            if center_xy:
                cx = 0.5 * (vmin[0] + vmax[0])
                cy = 0.5 * (vmin[1] + vmax[1])
                if abs(cx) > 1e-4:
                    co[:, 0] -= cx
                if abs(cy) > 1e-4:
                    co[:, 1] -= cy
            zmin = float(vmin[2])
            if abs(zmin) > 1e-5:
                co[:, 2] -= zmin
    me.vertices.foreach_set("co", co.ravel().astype(np.float32))
    me.update()
    obj.matrix_world = mathutils.Matrix.Identity(4)


def triangulate_mesh(obj: bpy.types.Object) -> None:
    """Triangulate all polygons in place so flat-shaded low-poly facets are strictly planar."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def triangulate_ngons_only(obj: bpy.types.Object) -> int:
    """Triangulate only faces with >4 verts so clean quads and triangles are preserved."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        obj.data.update()
    cnt = len(ngons)
    bm.free()
    return cnt


def flatten_planar_facets(
    obj: bpy.types.Object,
    iterations: int = 3,
    factor: float = 0.35,
    exclude_z_above: float | None = None,
    protect_sharp_deg: float = 35.0,
) -> int:
    """Gently flatten quad/poly faces into clean intentional planes while keeping sharp spikes/crown crisp."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    sharp_rad = math.radians(protect_sharp_deg)
    faces_to_flatten = []
    for f in bm.faces:
        if exclude_z_above is not None and f.calc_center_median().z >= exclude_z_above:
            continue
        if protect_sharp_deg > 0.0:
            has_sharp = False
            for e in f.edges:
                if len(e.link_faces) == 2:
                    try:
                        if e.calc_face_angle(0.0) >= sharp_rad:
                            has_sharp = True
                            break
                    except Exception:
                        pass
            if has_sharp:
                continue
        faces_to_flatten.append(f)

    if faces_to_flatten:
        bmesh.ops.planar_faces(bm, faces=faces_to_flatten, iterations=iterations, factor=factor)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        obj.data.update()
    cnt = len(faces_to_flatten)
    bm.free()
    return cnt


def taubin_smooth_mesh(
    obj: bpy.types.Object,
    iters: int = 6,
    lam: float = 0.45,
    mu: float = -0.47,
    protect_sharp_deg: float = 42.0,
    region_mask_fn=None,
) -> int:
    """Volume-preserving Taubin (lambda/mu) denoising that removes lumpy AI ripples while
    protecting sharp creases/ridges (>= protect_sharp_deg), boundaries, and optional region mask from melting.
    """
    me = obj.data
    n_verts = len(me.vertices)
    if n_verts == 0 or iters <= 0:
        return 0

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    sharp_rad = math.radians(protect_sharp_deg)
    protected = [False] * n_verts
    neighbors: list[list[int]] = [[] for _ in range(n_verts)]

    for v in bm.verts:
        vi = v.index
        is_prot = False
        if region_mask_fn is not None and not region_mask_fn(v.co):
            is_prot = True
        nbrs = []
        for e in v.link_edges:
            nbrs.append(e.other_vert(v).index)
            if not e.smooth or len(e.link_faces) != 2:
                is_prot = True
            else:
                try:
                    if e.calc_face_angle(0.0) >= sharp_rad:
                        is_prot = True
                except Exception:
                    pass
        neighbors[vi] = nbrs
        if not nbrs:
            is_prot = True
        protected[vi] = is_prot

    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    prot_mask = np.array(protected, dtype=bool)
    free_indices = np.where(~prot_mask)[0]

    def _laplacian_step(pts: np.ndarray, factor: float) -> np.ndarray:
        nxt = pts.copy()
        for vi in free_indices:
            nbs = neighbors[vi]
            avg = pts[nbs].mean(axis=0)
            nxt[vi] = pts[vi] + factor * (avg - pts[vi])
        return nxt

    for _ in range(iters):
        coords = _laplacian_step(coords, lam)
        coords = _laplacian_step(coords, mu)

    for vi in free_indices:
        bm.verts[vi].co = mathutils.Vector((float(coords[vi, 0]), float(coords[vi, 1]), float(coords[vi, 2])))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _orient_closed_shells_outward(bm)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return int(len(free_indices))


def apply_weighted_normals(obj: bpy.types.Object, sharp_deg: float = 42.0, weight: int = 50) -> bool:
    """Apply smooth shading + angle-based sharp edges + preserve pre-marked sharp edges + WEIGHTED_NORMAL."""
    me = obj.data
    n_polys = len(me.polygons)
    n_edges = len(me.edges)
    if n_polys == 0:
        return False

    # Snapshot any pre-marked sharp_edge attributes (e.g. from clean .obj) BEFORE set_sharp_from_angle overwrites them
    pre_sharp = None
    if n_edges > 0 and "sharp_edge" in me.attributes:
        attr = me.attributes["sharp_edge"]
        if attr.domain == "EDGE" and attr.data_type == "BOOLEAN" and len(attr.data) == n_edges:
            pre_sharp = np.empty(n_edges, dtype=bool)
            attr.data.foreach_get("value", pre_sharp)

    me.polygons.foreach_set("use_smooth", [True] * n_polys)
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))

    if pre_sharp is not None and pre_sharp.any() and "sharp_edge" in me.attributes:
        attr = me.attributes["sharp_edge"]
        if len(attr.data) == n_edges:
            ang_sharp = np.empty(n_edges, dtype=bool)
            attr.data.foreach_get("value", ang_sharp)
            combined = pre_sharp | ang_sharp
            attr.data.foreach_set("value", combined.tolist())

    me.update()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    mod = obj.modifiers.new("Forge3D_WeightedNormal", "WEIGHTED_NORMAL")
    mod.weight = int(weight)
    mod.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    me.update()
    return bool(getattr(me, "has_custom_normals", True))


def _slice_z_x_components(bm: bmesh.types.BMesh, z_val: float) -> list[tuple[float, float, float]]:
    """Intersect bmesh with horizontal plane Z=z_val and return (min_x, max_x, mean_x) per connected loop."""
    segs = []
    eps = 1e-6
    for f in bm.faces:
        vs = [v.co for v in f.verts]
        ds = [v.z - z_val for v in vs]
        if all(d > eps for d in ds) or all(d < -eps for d in ds):
            continue
        pts = []
        m = len(vs)
        for i in range(m):
            j = (i + 1) % m
            d0, d1 = ds[i], ds[j]
            if (d0 >= 0 and d1 < 0) or (d0 < 0 and d1 >= 0):
                t = d0 / (d0 - d1)
                pts.append(vs[i].lerp(vs[j], t))
        if len(pts) >= 2 and (pts[0] - pts[1]).length > 1e-5:
            segs.append((pts[0], pts[1]))
    if not segs:
        return []
    q = 5000.0
    key_of = lambda p: (int(round(p.x * q)), int(round(p.y * q)), int(round(p.z * q)))
    adj = {}
    pos = {}
    for a, b in segs:
        ka, kb = key_of(a), key_of(b)
        if ka == kb:
            continue
        pos[ka], pos[kb] = a, b
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)
    vis = set()
    comps = []
    for st in adj:
        if st in vis:
            continue
        stk = [st]
        vis.add(st)
        xs = []
        while stk:
            cur = stk.pop()
            xs.append(pos[cur].x)
            for nb in adj.get(cur, ()):
                if nb not in vis:
                    vis.add(nb)
                    stk.append(nb)
        if len(xs) >= 3:
            comps.append((min(xs), max(xs), sum(xs) / len(xs)))
    return comps


def check_humanoid_limb_separation(obj: bpy.types.Object) -> tuple[bool, str]:
    """Verify retopologized humanoid keeps distinct L/R legs (below crotch_z) and arm/torso separation."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    if not bm.verts:
        bm.free()
        return False, "empty_mesh"
    zs = [v.co.z for v in bm.verts]
    xs = [v.co.x for v in bm.verts]
    zmin, zmax = min(zs), max(zs)
    h = max(zmax - zmin, 1e-4)
    w = max(max(xs) - min(xs), 1e-4)

    # Use Stage 1 detected crotch_z (below any hanging tunic/kurta hem) just like Gate 5
    sc = bpy.context.scene
    crotch_z = float(sc.get("forge3d_crotch_z", zmin + 0.28 * h))
    crotch_z = min(crotch_z, zmin + 0.30 * h)
    leg_span = max(crotch_z - 0.03 * h - zmin, 0.08 * h)

    # Require at least 2 of 3 lower-leg bands cleanly separated AND shin/ankle band (0.30) never fused
    leg_results = []
    for frac in (0.30, 0.55, 0.78):
        z_slice = zmin + frac * leg_span
        comps = _slice_z_x_components(bm, z_slice)
        sig = [c for c in comps if (c[1] - c[0]) > 0.01 * h]
        has_pos = any(c[2] > 0.015 * h for c in sig)
        has_neg = any(c[2] < -0.015 * h for c in sig)
        spanning = any(c[0] < -0.03 * h and c[1] > 0.03 * h for c in sig)
        ok_band = bool(len(sig) >= 2 and has_pos and has_neg and not spanning)
        leg_results.append((ok_band, z_slice))
    if not leg_results[0][0] or sum(1 for ok, _z in leg_results if ok) < 2:
        bad_z = next((z for ok, z in leg_results if not ok), leg_results[0][1])
        bm.free()
        return False, f"legs_fused_at_z{bad_z:.2f}"

    waist_comps = _slice_z_x_components(bm, zmin + 0.56 * h)
    if waist_comps:
        torso = min(waist_comps, key=lambda c: abs(c[2]))
        if (torso[1] - torso[0]) > 0.62 * w:
            bm.free()
            return False, "arms_fused_at_waist"

    bm.free()
    return True, "limbs_ok"


def _rasterize_sil(
    obj: bpy.types.Object,
    plane: str,
    bmin: np.ndarray,
    bmax: np.ndarray,
    grid_res: int = 128,
    min_z_filter: float | None = None,
) -> np.ndarray:
    me = obj.data
    me.calc_loop_triangles()
    n_v = len(me.vertices)
    if n_v == 0 or len(me.loop_triangles) == 0:
        return np.zeros((grid_res, grid_res), dtype=bool)
    co = np.empty(n_v * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_v, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    tris_idx = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tris_idx)
    tris_idx = tris_idx.reshape(-1, 3)
    if min_z_filter is not None:
        tri_zmax = co[tris_idx, 2].max(axis=1)
        tris_idx = tris_idx[tri_zmax >= min_z_filter]
        if len(tris_idx) == 0:
            return np.zeros((grid_res, grid_res), dtype=bool)
    if plane == "front":
        u_raw, v_raw = co[:, 0], co[:, 2]
        u0, u1, v0, v1 = bmin[0], bmax[0], bmin[2], bmax[2]
    else:
        u_raw, v_raw = co[:, 1], co[:, 2]
        u0, u1, v0, v1 = bmin[1], bmax[1], bmin[2], bmax[2]
    span = max(u1 - u0, v1 - v0, 1e-6)
    pad = span * 0.04
    scale = (grid_res - 1) / (span + 2.0 * pad)
    pts2 = np.stack([(u_raw - (0.5 * (u0 + u1) - 0.5 * span - pad)) * scale,
                     (v_raw - (0.5 * (v0 + v1) - 0.5 * span - pad)) * scale], axis=1)
    t2 = pts2[tris_idx]
    mask = np.zeros((grid_res, grid_res), dtype=bool)
    x0 = np.clip(np.floor(t2[:, :, 0].min(axis=1)).astype(np.int32), 0, grid_res - 1)
    x1 = np.clip(np.ceil(t2[:, :, 0].max(axis=1)).astype(np.int32), 0, grid_res - 1)
    y0 = np.clip(np.floor(t2[:, :, 1].min(axis=1)).astype(np.int32), 0, grid_res - 1)
    y1 = np.clip(np.ceil(t2[:, :, 1].max(axis=1)).astype(np.int32), 0, grid_res - 1)
    ax, ay, bx, by, cx, cy = t2[:, 0, 0], t2[:, 0, 1], t2[:, 1, 0], t2[:, 1, 1], t2[:, 2, 0], t2[:, 2, 1]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    for i in range(len(t2)):
        d = denom[i]
        if abs(d) < 1e-9:
            continue
        inv_d = 1.0 / d
        gx, gy = np.meshgrid(np.arange(x0[i], x1[i] + 1) + 0.5, np.arange(y0[i], y1[i] + 1) + 0.5)
        w0 = ((by[i] - cy[i]) * (gx - cx[i]) + (cx[i] - bx[i]) * (gy - cy[i])) * inv_d
        w1 = ((cy[i] - ay[i]) * (gx - cx[i]) + (ax[i] - cx[i]) * (gy - cy[i])) * inv_d
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (1.0 - w0 - w1 >= -1e-4)
        if inside.any():
            mask[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1] |= inside
    return mask


def measure_candidate_fidelity(
    cand: bpy.types.Object,
    source_obj: bpy.types.Object,
    asset_type: str,
    target_tris: int = 0,
) -> dict:
    """Center/ground candidate first, then measure XY drift, full-body IoU, and humanoid head/crown IoU."""
    ensure_grounded_identity(cand, center_xy=True)
    st = mesh_stats(cand)
    bmin, bmax = np.array(st["bbox_min"]), np.array(st["bbox_max"])
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    preserve_origin = bool(bpy.context.scene.get("forge3d_preserve_origin", False))
    pivot_mode = str(bpy.context.scene.get("forge3d_pivot_mode", "bottom"))
    if not preserve_origin and pivot_mode == "bottom" and (abs(cx) > 0.0085 or abs(cy) > 0.0085):
        return {
            "ok": False,
            "msg": f"center_drift:({cx*100:+.2f},{cy*100:+.2f})cm",
            "iou_min": 0.0,
            "crown_iou_min": 0.0,
            "p99_s2c": 1.0,
        }

    s_co = np.empty(len(source_obj.data.vertices) * 3, dtype=np.float64)
    source_obj.data.vertices.foreach_get("co", s_co)
    s_co = s_co.reshape(-1, 3)
    mw_s = np.array(source_obj.matrix_world, dtype=np.float64)
    s_co = s_co @ mw_s[:3, :3].T + mw_s[:3, 3]
    ubmin = np.minimum(bmin, s_co.min(axis=0))
    ubmax = np.maximum(bmax, s_co.max(axis=0))

    mf_s = _rasterize_sil(source_obj, "front", ubmin, ubmax, 128)
    mf_c = _rasterize_sil(cand, "front", ubmin, ubmax, 128)
    ms_s = _rasterize_sil(source_obj, "side", ubmin, ubmax, 128)
    ms_c = _rasterize_sil(cand, "side", ubmin, ubmax, 128)
    iou_f = float(np.logical_and(mf_s, mf_c).sum()) / max(1, int(np.logical_or(mf_s, mf_c).sum()))
    iou_s = float(np.logical_and(ms_s, ms_c).sum()) / max(1, int(np.logical_or(ms_s, ms_c).sum()))
    iou_min = min(iou_f, iou_s)

    crown_iou_f, crown_iou_s = iou_f, iou_s
    if is_humanoid_type(asset_type):
        h = max(float(ubmax[2] - ubmin[2]), 0.1)
        neck_z = float(bpy.context.scene.get("forge3d_neck_z", ubmin[2] + 0.74 * h))
        head_s = s_co[s_co[:, 2] >= neck_z]
        if len(head_s) > 10:
            hbmin = np.array([head_s[:, 0].min(), head_s[:, 1].min(), neck_z], dtype=np.float64)
            hbmax = np.array([head_s[:, 0].max(), head_s[:, 1].max(), ubmax[2]], dtype=np.float64)
            hbmin = np.minimum(hbmin, np.array([bmin[0], bmin[1], neck_z]))
            hbmax = np.maximum(hbmax, np.array([bmax[0], bmax[1], bmax[2]]))
            cf_s = _rasterize_sil(source_obj, "front", hbmin, hbmax, 128, min_z_filter=neck_z)
            cf_c = _rasterize_sil(cand, "front", hbmin, hbmax, 128, min_z_filter=neck_z)
            cs_s = _rasterize_sil(source_obj, "side", hbmin, hbmax, 128, min_z_filter=neck_z)
            cs_c = _rasterize_sil(cand, "side", hbmin, hbmax, 128, min_z_filter=neck_z)
            crown_iou_f = float(np.logical_and(cf_s, cf_c).sum()) / max(1, int(np.logical_or(cf_s, cf_c).sum()))
            crown_iou_s = float(np.logical_and(cs_s, cs_c).sum()) / max(1, int(np.logical_or(cs_s, cs_c).sum()))

    crown_min = min(crown_iou_f, crown_iou_s)

    diag = max(float(np.linalg.norm(ubmax - ubmin)), 1e-4)
    bm_c = bmesh.new()
    bm_c.from_mesh(cand.data)
    bm_c.transform(cand.matrix_world)
    bvh_c = BVHTree.FromBMesh(bm_c)
    bm_c.free()

    step = max(1, len(s_co) // 3000)
    pts_s = s_co[::step]
    dists = []
    for p in pts_s:
        hit = bvh_c.find_nearest(mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))))
        if hit[3] is not None:
            dists.append(float(hit[3]) / diag)
    p99_s2c = float(np.percentile(dists, 99)) if dists else 0.0

    if 0 < target_tris <= 1500:
        min_iou = 0.86
    elif 0 < target_tris <= 2500:
        min_iou = 0.88
    elif 0 < target_tris <= 3500:
        min_iou = 0.92
    else:
        min_iou = 0.94
    if iou_min < min_iou:
        return {
            "ok": False,
            "msg": f"low_iou:({iou_f:.3f}/{iou_s:.3f})<{min_iou:.2f}_crown:({crown_iou_f:.3f}/{crown_iou_s:.3f})_p99={p99_s2c:.4f}",
            "iou_min": iou_min,
            "crown_iou_min": crown_min,
            "p99_s2c": p99_s2c,
        }
    if is_humanoid_type(asset_type) and crown_min < 0.84:
        return {
            "ok": False,
            "msg": f"low_crown_iou:({crown_iou_f:.3f}/{crown_iou_s:.3f})<0.84_iou:({iou_f:.3f}/{iou_s:.3f})_p99={p99_s2c:.4f}",
            "iou_min": iou_min,
            "crown_iou_min": crown_min,
            "p99_s2c": p99_s2c,
        }
    max_p99_s2c = 0.042
    if p99_s2c > max_p99_s2c:
        return {
            "ok": False,
            "msg": f"high_3d_drift:p99={p99_s2c:.4f}>{max_p99_s2c:.3f}_iou:({iou_f:.3f}/{iou_s:.3f})",
            "iou_min": iou_min,
            "crown_iou_min": crown_min,
            "p99_s2c": p99_s2c,
        }
    return {
        "ok": True,
        "msg": f"iou_ok:({iou_f:.3f}/{iou_s:.3f})_crown:({crown_iou_f:.3f}/{crown_iou_s:.3f})_p99={p99_s2c:.4f}",
        "iou_min": iou_min,
        "crown_iou_min": crown_min,
        "p99_s2c": p99_s2c,
    }


def _split_bad_quads_non_colliding(
    bm: bmesh.types.BMesh,
    bad_quads: list[bmesh.types.BMFace],
    edge_set: set[tuple[int, int]],
) -> None:
    """Split each bad quad along a non-colliding diagonal (or poke if both diagonals already exist)."""
    for f in bad_quads:
        if not f.is_valid or len(f.verts) != 4:
            continue
        v0, v1, v2, v3 = f.verts[0], f.verts[1], f.verts[2], f.verts[3]
        d02 = (v0.index, v2.index) if v0.index < v2.index else (v2.index, v0.index)
        d13 = (v1.index, v3.index) if v1.index < v3.index else (v3.index, v1.index)
        if d02 not in edge_set:
            try:
                bmesh.utils.face_split(f, v0, v2)
                edge_set.add(d02)
                continue
            except Exception:
                pass
        if d13 not in edge_set:
            try:
                bmesh.utils.face_split(f, v1, v3)
                edge_set.add(d13)
                continue
            except Exception:
                pass
        bmesh.ops.poke(bm, faces=[f])


def _validate_quads_for_triangulation(bm: bmesh.types.BMesh) -> None:
    """Split any quad that is concave/folded or whose diagonals collide with existing edges or other quads."""
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    edge_set: set[tuple[int, int]] = {
        (e.verts[0].index, e.verts[1].index)
        if e.verts[0].index < e.verts[1].index
        else (e.verts[1].index, e.verts[0].index)
        for e in bm.edges
    }
    used_diags = set(edge_set)
    bad_quads = []
    for f in list(bm.faces):
        if len(f.verts) != 4:
            continue
        i0, i1, i2, i3 = f.verts[0].index, f.verts[1].index, f.verts[2].index, f.verts[3].index
        d02 = (i0, i2) if i0 < i2 else (i2, i0)
        d13 = (i1, i3) if i1 < i3 else (i3, i1)
        if d02 in used_diags or d13 in used_diags:
            bad_quads.append(f)
            continue
        pts = [v.co for v in f.verts]
        fn = f.normal
        if fn.length < 1e-8:
            bad_quads.append(f)
            continue
        tris_ok = True
        for (a, b, c), (d, e, g) in (
            ((pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3])),
            ((pts[0], pts[1], pts[3]), (pts[1], pts[2], pts[3])),
        ):
            n1 = (b - a).cross(c - a)
            n2 = (e - d).cross(g - d)
            if n1.length < 1e-10 or n2.length < 1e-10:
                tris_ok = False
                break
            n1.normalize()
            n2.normalize()
            if n1.dot(n2) < 0.75 or n1.dot(fn) < 0.65 or n2.dot(fn) < 0.65:
                tris_ok = False
                break
        if not tris_ok:
            bad_quads.append(f)
        else:
            used_diags.add(d02)
            used_diags.add(d13)
    if bad_quads:
        _split_bad_quads_non_colliding(bm, bad_quads, edge_set)


def tris_to_quads_safe(obj: bpy.types.Object) -> float:
    """Convert flat convex triangle pairs to clean quads without breaking post-triangulation contiguity."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if not bm.faces:
        bm.free()
        return 0.0

    # Sanitize any pre-existing quads left by decimation so no colliding quads remain
    _validate_quads_for_triangulation(bm)

    bmesh.ops.join_triangles(
        bm,
        faces=bm.faces[:],
        angle_face_threshold=math.radians(20.0),
        angle_shape_threshold=math.radians(25.0),
        cmp_sharp=True,
    )
    _validate_quads_for_triangulation(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _orient_closed_shells_outward(bm)

    def _is_tri_clean(bm_src: bmesh.types.BMesh) -> bool:
        for q_method in ("BEAUTY", "SHORT_EDGE"):
            bm_test = bm_src.copy()
            bmesh.ops.triangulate(bm_test, faces=bm_test.faces[:], quad_method=q_method)
            nm_post = sum(1 for e in bm_test.edges if not e.is_manifold)
            nc_post = sum(1 for e in bm_test.edges if not e.is_contiguous)
            bm_test.free()
            if nm_post != 0 or nc_post != 0:
                return False
        return True

    if _is_tri_clean(bm):
        bm.to_mesh(obj.data)
        obj.data.update()
        bm.free()
        return float(mesh_stats(obj)["quad_ratio"])

    bm.free()
    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    bm2.verts.ensure_lookup_table()
    edge_set2 = {
        (e.verts[0].index, e.verts[1].index)
        if e.verts[0].index < e.verts[1].index
        else (e.verts[1].index, e.verts[0].index)
        for e in bm2.edges
    }
    all_quads = [f for f in bm2.faces if len(f.verts) == 4]
    if all_quads:
        _split_bad_quads_non_colliding(bm2, all_quads, edge_set2)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    _orient_closed_shells_outward(bm2)
    if _is_tri_clean(bm2):
        bm2.to_mesh(obj.data)
        obj.data.update()
    bm2.free()
    return float(mesh_stats(obj)["quad_ratio"])


def check_candidate_fidelity(cand: bpy.types.Object, source_obj: bpy.types.Object, asset_type: str) -> tuple[bool, str]:
    """Verify shrinkwrapped candidate matches Source_High XY centering and silhouette IoU."""
    res = measure_candidate_fidelity(cand, source_obj, asset_type)
    return bool(res["ok"]), str(res["msg"])


def set_shading(obj: bpy.types.Object, smooth: bool) -> None:
    me = obj.data
    vals = [smooth] * len(me.polygons)
    if vals:
        me.polygons.foreach_set("use_smooth", vals)
    me.update()


def _component_protection_weights(me: bpy.types.Mesh, asset_type: str) -> tuple[np.ndarray, int]:
    """Compute per-vertex decimation weights (0.0=protected, 1.0=decimate freely) for connected shells."""
    n = len(me.vertices)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    seen: set[int] = set()
    comps: list[list[bmesh.types.BMVert]] = []
    for v in bm.verts:
        if v.index in seen:
            continue
        q = [v]
        seen.add(v.index)
        comp: list[bmesh.types.BMVert] = []
        while q:
            u = q.pop()
            comp.append(u)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w.index not in seen:
                    seen.add(w.index)
                    q.append(w)
        comps.append(comp)

    weights = np.ones(n, dtype=np.float64)
    for comp in comps:
        nv = len(comp)
        xs = [v.co.x for v in comp]
        ys = [v.co.y for v in comp]
        zs = [v.co.z for v in comp]
        mins = (min(xs), min(ys), min(zs))
        maxs = (max(xs), max(ys), max(zs))
        spans = (maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2])
        ax = spans.index(max(spans))
        sp = max(spans[ax], 1e-5)

        if nv <= 12:
            for v in comp:
                weights[v.index] = 0.0
        elif nv <= 36:
            for v in comp:
                t = (v.co[ax] - mins[ax]) / sp
                weights[v.index] = 0.0 if (t < 0.08 or t > 0.92) else 0.55
        elif nv <= 72:
            for v in comp:
                at_bound = any(
                    abs(v.co[k] - mins[k]) < 0.04 * max(spans[k], 1e-4)
                    or abs(v.co[k] - maxs[k]) < 0.04 * max(spans[k], 1e-4)
                    for k in range(3)
                )
                weights[v.index] = 0.08 if at_bound else 0.85
        elif not is_humanoid_type(asset_type):
            c_areas = [
                sum(f.calc_area() for f in v.link_faces) / max(1, len(v.link_faces))
                for v in comp
            ]
            med_ca = float(np.median(c_areas)) if c_areas else 1e-4
            sharp_thresh = math.radians(65.0)
            for v, va in zip(comp, c_areas):
                max_ang = max(
                    (e.calc_face_angle(0.0) for e in v.link_edges if len(e.link_faces) == 2),
                    default=1.5708,
                )
                if va > 1.8 * med_ca and max_ang >= sharp_thresh:
                    weights[v.index] = 0.38 if len(comps) == 1 else 0.45
                else:
                    weights[v.index] = 1.0
    bm.free()
    return weights, len(comps)


def build_protection_vertex_group(obj: bpy.types.Object, asset_type: str) -> tuple[str | None, int]:
    """Create a vertex group where LOW weight = PROTECTED, 1.0 = decimate freely.

    In Blender's Collapse Decimate modifier (invert_vertex_group=False), vertices with higher
    weight are collapsed first while low-weight vertices retain higher triangle density.
    - Multi-part meshes: protects small closed boxes/buckles/panels/symmetrical pairs.
    - Humanoid: additionally protects head + joint bend rings.
    """
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return None, 0

    weights, n_comps = _component_protection_weights(me, asset_type)
    if is_humanoid_type(asset_type):
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)

        z = co[:, 2]
        x = co[:, 0]
        zmin, zmax = float(z.min()), float(z.max())
        h = max(zmax - zmin, 1e-6)
        half_span = max(float(np.max(np.abs(x))), 0.1)

        sc = bpy.context.scene
        neck_z = float(sc.get("forge3d_neck_z", zmax - 0.25 * h))
        crotch_z = float(sc.get("forge3d_crotch_z", zmin + 0.35 * h))
        shoulder_z = float(sc.get("forge3d_shoulder_z", zmin + 0.68 * h))
        armpit_z = float(sc.get("forge3d_armpit_z", shoulder_z - 0.06 * h))

        # Protect Head (above neck) strongly so eyes/brows/mouth/nose keep crisp silhouette
        head_mask = z >= neck_z
        weights[head_mask] = np.minimum(weights[head_mask], 0.16)

        # Protect Neck / Shoulder / Armpit bend zones
        shoulder_band = (z >= armpit_z - 0.04 * h) & (z <= neck_z + 0.02 * h)
        weights[shoulder_band] = np.minimum(weights[shoulder_band], 0.42)

        # Protect Elbow and Wrist bands along extended arms
        in_arm_z = (z >= armpit_z - 0.05 * h) & (z <= shoulder_z + 0.08 * h)
        elbow_band = in_arm_z & (np.abs(x) >= 0.48 * half_span) & (np.abs(x) <= 0.72 * half_span)
        wrist_band = in_arm_z & (np.abs(x) >= 0.78 * half_span) & (np.abs(x) <= 0.96 * half_span)
        weights[elbow_band] = np.minimum(weights[elbow_band], 0.38)
        weights[wrist_band] = np.minimum(weights[wrist_band], 0.42)

        # Protect Hip / Crotch bend zone
        hip_band = (z >= crotch_z - 0.05 * h) & (z <= crotch_z + 0.07 * h)
        weights[hip_band] = np.minimum(weights[hip_band], 0.40)

        # Protect Knee and Ankle bands
        knee_z = zmin + 0.52 * (crotch_z - zmin)
        ankle_z = zmin + 0.14 * (crotch_z - zmin)
        knee_band = np.abs(z - knee_z) <= 0.045 * h
        ankle_band = np.abs(z - ankle_z) <= 0.04 * h
        weights[knee_band] = np.minimum(weights[knee_band], 0.36)
        weights[ankle_band] = np.minimum(weights[ankle_band], 0.34)

    vg_name = "forge3d_decimate_protect"
    if vg_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_name])
    vg = obj.vertex_groups.new(name=vg_name)
    for i in range(n):
        vg.add([i], float(weights[i]), "REPLACE")
    return vg_name, n_comps


def clone_object(src: bpy.types.Object, name: str) -> bpy.types.Object:
    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = name
    dup.data.name = f"{name}_Mesh"
    bpy.context.scene.collection.objects.link(dup)
    return dup


def decimate_to_tris(
    obj: bpy.types.Object,
    target_tris: int,
    max_tris: int,
    asset_type: str,
    use_protection: bool = True,
) -> dict:
    """Head/joint-protected Collapse Decimate computed against TRIANGLE count, plus manifold repair."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    vg_name, n_comps = build_protection_vertex_group(obj, asset_type) if use_protection else (None, 1)

    for attempt in range(5):
        cur_tris = tri_count(obj)
        if cur_tris <= max_tris and attempt > 0:
            break
        if cur_tris <= target_tris:
            break

        raw_ratio = target_tris / float(cur_tris)
        # Progressive decimation prevents extreme single-shot collapse ratios from pinching holes
        if raw_ratio < 0.08 and attempt == 0:
            ratio = max(0.08, math.sqrt(raw_ratio))
        else:
            ratio = max(0.002, min(0.98, raw_ratio))
        mod = obj.modifiers.new("Forge3D_Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = False
        if vg_name and vg_name in obj.vertex_groups and attempt < 3:
            mod.vertex_group = vg_name
            if is_humanoid_type(asset_type) and n_comps <= 1:
                mod.vertex_group_factor = 1.0 if attempt == 0 else (0.5 if attempt == 1 else 0.0)
            elif is_humanoid_type(asset_type):
                mod.vertex_group_factor = 3.0 if attempt == 0 else (1.0 if attempt == 1 else 0.0)
            else:
                mod.vertex_group_factor = 3.0 if attempt == 0 else (1.5 if attempt == 1 else 0.0)
            mod.invert_vertex_group = False
        bpy.ops.object.modifier_apply(modifier=mod.name)

        stats = mesh_stats(obj)
        if stats["non_manifold_edges"] != 0 or stats["zero_area_faces"] != 0 or stats["loose_verts"] != 0:
            stats = repair_manifold_mesh(obj, weld_dist=1e-5)
        if stats["triangles"] <= max_tris and stats["non_manifold_edges"] == 0:
            break
        # If still over max_tris, drop protection slightly on refinement pass
        target_tris = int(max_tris * 0.92)

    if vg_name and vg_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_name])

    # Safety retry: if weighted decimate pinched thin sheets into non-manifold edges, decimate cleanly unweighted
    cur_st = mesh_stats(obj)
    if cur_st["non_manifold_edges"] != 0 and use_protection:
        mod_u = obj.modifiers.new("Forge3D_DecimateUnweighted", "DECIMATE")
        mod_u.decimate_type = "COLLAPSE"
        mod_u.ratio = min(0.92, max(0.1, float(max_tris * 0.90) / max(cur_st["triangles"], 1)))
        bpy.ops.object.modifier_apply(modifier=mod_u.name)
        repair_manifold_mesh(obj, weld_dist=1e-5)

    ensure_grounded_identity(obj)
    return mesh_stats(obj)


def try_quadriflow(
    clean_obj: bpy.types.Object,
    target_tris: int,
    max_tris: int,
    min_ratio: float,
    max_ratio: float,
    asset_type: str = "humanoid",
    sharp_deg: float = 38.0,
    use_symmetry: bool = False,
) -> tuple[bpy.types.Object | None, str]:
    """Attempt Blender QuadriFlow on Clean_Manifold (with smooth+revoxel conditioning fallback)."""
    cand = clone_object(clean_obj, "_QF_Candidate")
    bpy.ops.object.select_all(action="DESELECT")
    cand.select_set(True)
    bpy.context.view_layer.objects.active = cand

    before_tris = tri_count(cand)
    target_quads = max(200, int(target_tris // 2))
    lo = int(target_tris * min_ratio)
    hi = int(target_tris * max_ratio)

    def _run_qf(obj_target: bpy.types.Object, q_faces: int) -> tuple[int, str | None]:
        bpy.ops.object.select_all(action="DESELECT")
        obj_target.select_set(True)
        bpy.context.view_layer.objects.active = obj_target
        try:
            try:
                bpy.ops.object.quadriflow_remesh(
                    target_faces=q_faces,
                    use_preserve_sharp=False,
                    use_preserve_boundary=False,
                    use_mesh_symmetry=bool(use_symmetry),
                )
            except TypeError:
                bpy.ops.object.quadriflow_remesh(
                    target_faces=q_faces,
                    use_preserve_boundary=False,
                    use_mesh_symmetry=bool(use_symmetry),
                )
            return tri_count(obj_target), None
        except Exception as exc:
            return 0, f"quadriflow_exception:{exc}"

    def _condition_manifold(obj_target: bpy.types.Object, voxel_mul: float = 0.0050) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        obj_target.select_set(True)
        bpy.context.view_layer.objects.active = obj_target
        max_d = max(float(max(obj_target.dimensions)), 1e-3)
        obj_target.data.remesh_voxel_size = max(max_d * voxel_mul, max_d * 0.0015)
        obj_target.data.remesh_voxel_adaptivity = 0.0
        obj_target.data.use_remesh_fix_poles = False
        bpy.ops.object.voxel_remesh()
        sm = obj_target.modifiers.new("_QF_Smooth", "SMOOTH")
        sm.iterations = 2
        sm.factor = 0.5
        bpy.ops.object.modifier_apply(modifier=sm.name)
        repair_manifold_mesh(obj_target, weld_dist=1e-6)

    def _run_qf_safe(obj_target: bpy.types.Object, q_faces: int) -> tuple[int, str | None]:
        """Run QuadriFlow safely on single or small multi-shell meshes without C++ multi-shell freezes."""
        bm_s = bmesh.new()
        bm_s.from_mesh(obj_target.data)
        bm_s.faces.ensure_lookup_table()
        vis_s = [False] * len(bm_s.faces)
        isl = []
        for ii, ff in enumerate(bm_s.faces):
            if vis_s[ii]:
                continue
            comp_s = []
            qq = deque([ff])
            vis_s[ii] = True
            while qq:
                uu = qq.popleft()
                comp_s.append(uu)
                for ee in uu.edges:
                    for nf in ee.link_faces:
                        if not vis_s[nf.index]:
                            vis_s[nf.index] = True
                            qq.append(nf)
            isl.append(comp_s)
        if len(isl) <= 1:
            bm_s.free()
            return _run_qf(obj_target, q_faces)
        isl.sort(key=len, reverse=True)
        if len(isl[0]) >= 0.98 * len(bm_s.faces):
            drop_s = [ff for c in isl[1:] for ff in c]
            bmesh.ops.delete(bm_s, geom=drop_s, context="FACES")
            lv = [vv for vv in bm_s.verts if not vv.link_faces]
            if lv:
                bmesh.ops.delete(bm_s, geom=lv, context="VERTS")
            bm_s.to_mesh(obj_target.data)
            obj_target.data.update()
            bm_s.free()
            return _run_qf(obj_target, q_faces)
        bm_s.free()
        if len(isl) > 8:
            return 0, "quadriflow_too_many_shells"
        # Separate <= 8 shells, remesh each individually, and rejoin
        bpy.ops.object.select_all(action="DESELECT")
        obj_target.select_set(True)
        bpy.context.view_layer.objects.active = obj_target
        before_sep = set(bpy.data.objects)
        bpy.ops.mesh.separate(type="LOOSE")
        parts = [obj_target] + [o for o in bpy.data.objects if o not in before_sep and o.type == "MESH"]
        tot_p = max(sum(len(p.data.polygons) for p in parts), 1)
        for p in parts:
            pq = max(32, int(round(q_faces * len(p.data.polygons) / tot_p)))
            _t, p_err = _run_qf(p, pq)
            if p_err:
                for po in parts:
                    if po is not obj_target and po.name in bpy.data.objects:
                        bpy.data.objects.remove(po, do_unlink=True)
                return 0, p_err
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        bpy.context.view_layer.objects.active = obj_target
        if len(parts) > 1:
            bpy.ops.object.join()
        return tri_count(obj_target), None

    cond_base = None
    after_tris, err = _run_qf_safe(cand, target_quads)
    if err or after_tris == before_tris or after_tris == 0:
        # Multi-scale re-voxel + post-smooth removes 1-voxel pinch handles that stall QuadriFlow
        bpy.data.objects.remove(cand, do_unlink=True)
        cand = None
        for voxel_mul in (0.0050, 0.0065, 0.0080):
            cond_base = clone_object(clean_obj, "_QF_CondBase")
            _condition_manifold(cond_base, voxel_mul=voxel_mul)
            before_cond = tri_count(cond_base)
            cand_try = clone_object(cond_base, "_QF_Candidate")
            after_tris, err = _run_qf_safe(cand_try, target_quads)
            if not err and after_tris > 0 and after_tris != before_cond:
                cand = cand_try
                break
            bpy.data.objects.remove(cand_try, do_unlink=True)
            bpy.data.objects.remove(cond_base, do_unlink=True)
            cond_base = None
        if cand is None:
            return None, err or "quadriflow_unchanged"

    # Calibrate once if QuadriFlow deviates >12% below target_tris or exceeds max_tris
    if after_tris >= 200 and (after_tris < int(target_tris * 0.88) or after_tris > max_tris):
        if after_tris < int(target_tris * 0.88):
            aim_tris = int(target_tris * 0.96)
            calib_quads = min(int(target_quads * (aim_tris / float(after_tris)) * 1.04), int(max_tris * 1.4))
        else:
            aim_tris = min(target_tris, int(max_tris * 0.94))
            calib_quads = int(target_quads * (aim_tris / float(after_tris)) * 0.95)
        calib_quads = max(200, calib_quads)
        bpy.data.objects.remove(cand, do_unlink=True)
        cand = clone_object(cond_base if cond_base is not None else clean_obj, "_QF_Candidate")
        c_tris, c_err = _run_qf_safe(cand, calib_quads)
        if c_err or c_tris == 0 or (cond_base is not None and c_tris == tri_count(cond_base)):
            if cond_base is not None:
                bpy.data.objects.remove(cond_base, do_unlink=True)
            bpy.data.objects.remove(cand, do_unlink=True)
            return None, c_err or "quadriflow_calib_failed"
        after_tris = c_tris

    if cond_base is not None:
        bpy.data.objects.remove(cond_base, do_unlink=True)

    if not (lo <= after_tris <= hi):
        bpy.data.objects.remove(cand, do_unlink=True)
        return None, f"quadriflow_out_of_range:{after_tris} not in [{lo},{hi}]"

    stats = repair_manifold_mesh(cand, weld_dist=1e-5)
    if stats["non_manifold_edges"] != 0:
        bpy.data.objects.remove(cand, do_unlink=True)
        return None, f"quadriflow_non_manifold:{stats['non_manifold_edges']}"

    # If QuadriFlow landed between max_tris and hi, gently trim to <= max_tris
    if stats["triangles"] > max_tris:
        decimate_to_tris(cand, int(max_tris * 0.95), max_tris, "prop", use_protection=False)
        stats = mesh_stats(cand)
        if stats["non_manifold_edges"] != 0 or stats["triangles"] > max_tris:
            bpy.data.objects.remove(cand, do_unlink=True)
            return None, f"quadriflow_trim_failed:tris={stats['triangles']},nm={stats['non_manifold_edges']}"

    if is_humanoid_type(asset_type):
        ok_limb, limb_msg = check_humanoid_limb_separation(cand)
        if not ok_limb:
            bpy.data.objects.remove(cand, do_unlink=True)
            return None, f"quadriflow_{limb_msg}"

    ensure_grounded_identity(cand)
    return cand, f"quadriflow_ok:{stats['triangles']}tris_q{stats['quad_ratio']}"


def _resolve_self_intersections(bm: bmesh.types.BMesh, orig_coords: list[mathutils.Vector]) -> None:
    """Relax any non-adjacent self-intersecting faces back toward pre-snap coordinates."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    for it in range(6):
        bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm, epsilon=0.0001)
        ov = [
            (a, b) for a, b in bvh.overlap(bvh)
            if a < b and not (set(bm.faces[a].verts) & set(bm.faces[b].verts))
        ]
        if not ov:
            break
        bad_verts = set()
        for a, b in ov:
            for v in bm.faces[a].verts:
                bad_verts.add(v.index)
            for v in bm.faces[b].verts:
                bad_verts.add(v.index)
        alpha = 0.55 if it < 4 else 1.0
        for vi in bad_verts:
            if vi < len(orig_coords):
                bm.verts[vi].co = bm.verts[vi].co.lerp(orig_coords[vi], alpha)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def _resolve_voxel_islands(
    obj: bpy.types.Object,
    orig_coords: list[mathutils.Vector] | None = None,
    voxel_res: float = 0.0045,
) -> int:
    """Prevent pinched needle tips from breaking Voxel_Proxy into detached islands (which breaks Bone Heat)."""
    me = obj.data
    if len(me.vertices) < 12:
        return 0
    zs = [v.co.z for v in me.vertices]
    height = max((max(zs) - min(zs)) if zs else 1.6, 0.1)
    voxel_size = max(0.0035, height * voxel_res)
    radius = max(0.026, 3.2 * voxel_size)

    fixed_total = 0
    for _it in range(5):
        tmp = obj.copy()
        tmp.data = me.copy()
        bpy.context.collection.objects.link(tmp)
        bpy.ops.object.select_all(action="DESELECT")
        tmp.select_set(True)
        bpy.context.view_layer.objects.active = tmp
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bm_t = bmesh.new()
        bm_t.from_mesh(tmp.data)
        bmesh.ops.remove_doubles(bm_t, verts=bm_t.verts, dist=0.0005)
        bm_t.to_mesh(tmp.data)
        bm_t.free()
        mod = tmp.modifiers.new(name="_VoxTest", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = voxel_size
        mod.adaptivity = 0.0
        bpy.ops.object.modifier_apply(modifier=mod.name)

        bm_v = bmesh.new()
        bm_v.from_mesh(tmp.data)
        bm_v.verts.ensure_lookup_table()
        seen: set[int] = set()
        comps: list[list[mathutils.Vector]] = []
        for v in bm_v.verts:
            if v.index in seen:
                continue
            q = [v]
            seen.add(v.index)
            pts: list[mathutils.Vector] = []
            while q:
                u = q.pop()
                pts.append(u.co.copy())
                for e in u.link_edges:
                    w = e.other_vert(u)
                    if w.index not in seen:
                        seen.add(w.index)
                        q.append(w)
            comps.append(pts)
        bm_v.free()
        tmp_data = tmp.data
        bpy.data.objects.remove(tmp, do_unlink=True)
        bpy.data.meshes.remove(tmp_data)

        if len(comps) <= 1:
            break
        comps.sort(key=len, reverse=True)
        island_centers = [sum(c, mathutils.Vector((0.0, 0.0, 0.0))) / float(len(c)) for c in comps[1:]]

        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        changed = 0
        for c_pos in island_centers:
            # Find nearest vertex & nearby ring vertices around detached voxel droplet
            cands = [(v, (v.co - c_pos).length) for v in bm.verts if (v.co - c_pos).length <= radius]
            if not cands:
                nearest_v = min(bm.verts, key=lambda v: (v.co - c_pos).length)
                cands = [(nearest_v, (nearest_v.co - c_pos).length)]
            for v, _d in cands:
                nbrs = [e.other_vert(v).co for e in v.link_edges]
                if not nbrs:
                    continue
                nbr_avg = sum(nbrs, mathutils.Vector((0.0, 0.0, 0.0))) / float(len(nbrs))
                target = nbr_avg
                if orig_coords and v.index < len(orig_coords):
                    target = orig_coords[v.index].lerp(nbr_avg, 0.45)
                v.co = v.co.lerp(target, 0.45)
                changed += 1
        if changed == 0:
            bm.free()
            break
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.update()
        fixed_total += changed
    return fixed_total


def shrinkwrap_preserve_silhouette(
    obj: bpy.types.Object,
    source_obj: bpy.types.Object,
    max_shift_ratio: float = 0.022,
    blend: float = 0.92,
    skip_verts: set[int] | None = None,
) -> float:
    """Snap retopologized LOD0 vertices onto Source_High (clamped) with face-flip protection."""
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = mathutils.bvhtree.BVHTree.FromObject(source_obj, deps)
    me = obj.data
    dims = obj.dimensions
    height = max(float(max(dims)), 0.1)
    max_shift = height * max_shift_ratio

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    orig_coords = [v.co.copy() for v in bm.verts]

    shifts = []
    for v in bm.verts:
        if skip_verts and v.index in skip_verts:
            continue
        loc, _nrm, _idx, _dist = bvh.find_nearest(v.co)
        if loc is None:
            continue
        delta = loc - v.co
        d = delta.length
        if d > 1e-6:
            if d > max_shift:
                delta = delta.normalized() * max_shift
            old_co = v.co.copy()
            old_ns = [(f, f.normal.copy(), f.calc_area()) for f in v.link_faces]
            v.co = old_co + delta * blend
            flipped = False
            for f, old_n, old_a in old_ns:
                f.normal_update()
                if old_n.length > 1e-6 and f.normal.dot(old_n) < 0.15:
                    flipped = True
                    break
                if f.calc_area() < old_a * 0.12:
                    flipped = True
                    break
            if flipped:
                v.co = old_co
                for f, _, _ in old_ns:
                    f.normal_update()
            else:
                shifts.append(min(d, max_shift) * blend)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _resolve_self_intersections(bm, orig_coords)
    bm.to_mesh(me)
    bm.free()
    me.update()
    st = mesh_stats(obj)
    if st["non_manifold_edges"] != 0 or st["zero_area_faces"] != 0:
        repair_manifold_mesh(obj, weld_dist=1e-5)
    ensure_grounded_identity(obj, center_xy=False)
    return round(float(max(shifts)) if shifts else 0.0, 5)


def feature_preserving_shrinkwrap(
    obj: bpy.types.Object,
    source_obj: bpy.types.Object,
    asset_type: str = "humanoid",
    max_pull_ratio: float = 0.035,
    max_shift_ratio: float = 0.022,
    blend: float = 0.92,
) -> tuple[int, float]:
    """Detect protruding Source_High convex features across any mesh, pull nearest LOD0 vertices
    onto them (clamped, 0 face flips, 0 non-manifold edges), then apply normal clamped shrinkwrap.
    Only excludes the narrow inner-leg gap band on humanoids with separated legs (from Stage 1 metadata).
    """
    deps = bpy.context.evaluated_depsgraph_get()
    bvh_obj = mathutils.bvhtree.BVHTree.FromObject(obj, deps)

    me = obj.data
    dims = obj.dimensions
    height = max(float(dims.z), float(max(dims)), 0.1)
    max_pull = height * max_pull_ratio
    sc = bpy.context.scene
    neck_z = float(sc.get("forge3d_neck_z", height * 0.74))
    crotch_z = float(sc.get("forge3d_crotch_z", 0.0))
    min_leg_gap = float(sc.get("forge3d_min_leg_gap", 0.0))
    exclude_leg_gap = is_humanoid_type(asset_type) and crotch_z > 0.0 and min_leg_gap > 0.0
    leg_gap_half_x = max(0.015 * height, min_leg_gap * 0.6)

    src_me = source_obj.data
    n_src = len(src_me.vertices)
    if n_src == 0 or len(me.vertices) == 0:
        return 0, 0.0

    co_src = np.empty(n_src * 3, dtype=np.float64)
    src_me.vertices.foreach_get("co", co_src)
    co_src = co_src.reshape(n_src, 3)
    mw_s = np.array(source_obj.matrix_world, dtype=np.float64)
    co_src = co_src @ mw_s[:3, :3].T + mw_s[:3, 3]

    step = max(1, n_src // 300000)
    pts_sample = co_src[::step]

    # Collect protruding Source_High feature peaks generically across the mesh
    cell_fine = max(0.014 * height, 0.011)
    cell_coarse = max(0.024 * height, 0.018)
    cell_best: dict[tuple[int, int, int, int], tuple[float, mathutils.Vector]] = {}

    for row in pts_sample:
        px, py, pz = float(row[0]), float(row[1]), float(row[2])
        if exclude_leg_gap and pz < crotch_z and abs(px) < leg_gap_half_x:
            continue

        is_fine = 1 if (is_humanoid_type(asset_type) and pz >= neck_z) else 0
        p = mathutils.Vector((px, py, pz))
        loc, nrm_o, _idx, dist = bvh_obj.find_nearest(p)
        if loc is None or dist > max_pull * 1.35:
            continue
        out_proj = (p - loc).dot(nrm_o)
        min_proj = (0.0040 * height) if is_fine else (0.0055 * height)
        if out_proj <= min_proj:
            continue
        cs = cell_fine if is_fine else cell_coarse
        key = (is_fine, int(math.floor(px / cs)), int(math.floor(py / cs)), int(math.floor(pz / cs)))
        prev = cell_best.get(key)
        if prev is None or out_proj > prev[0]:
            cell_best[key] = (out_proj, p)

    # Non-maximum suppression across cell boundaries so each ridge/peak keeps crisp detail
    candidates = sorted(cell_best.values(), key=lambda x: x[0], reverse=True)
    nms_radius_fine = 0.015 * height
    nms_radius_coarse = 0.024 * height
    peaks: list[tuple[float, mathutils.Vector]] = []
    for out_proj, p in candidates:
        rad = nms_radius_fine if (is_humanoid_type(asset_type) and p.z >= neck_z) else nms_radius_coarse
        if any((p - qp).length < rad for _, qp in peaks):
            continue
        peaks.append((out_proj, p))

    # Map each detected peak to its nearest unclaimed LOD0 vertex within max_pull, with adjacent-face flip guard
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    orig_coords_peaks = [v.co.copy() for v in bm.verts]

    kd = mathutils.kdtree.KDTree(len(bm.verts))
    for v in bm.verts:
        kd.insert(v.co, v.index)
    kd.balance()

    pinned_verts: set[int] = set()
    max_shift_seen = 0.0

    for _out_proj, p_peak in peaks:
        for _co_v, vi, dist in kd.find_n(p_peak, 4):
            if vi in pinned_verts or dist > max_pull:
                continue
            v = bm.verts[vi]
            if exclude_leg_gap and p_peak.z < crotch_z and abs(v.co.x) < leg_gap_half_x:
                continue
            delta = p_peak - v.co
            if delta.length < 1e-6:
                pinned_verts.add(vi)
                break
            if v.normal.length > 1e-5 and v.normal.dot(delta.normalized()) < -0.15:
                continue

            # Guard against inverting or collapsing any adjacent face
            old_co = v.co.copy()
            old_ns = [(f, f.normal.copy(), f.calc_area()) for f in v.link_faces]
            v.co = p_peak.copy()
            flipped = False
            for f, old_n, old_a in old_ns:
                f.normal_update()
                if old_n.length > 1e-6 and f.normal.dot(old_n) < 0.15:
                    flipped = True
                    break
                if f.calc_area() < old_a * 0.15:
                    flipped = True
                    break
            if flipped:
                v.co = old_co
                for f, _, _ in old_ns:
                    f.normal_update()
                continue

            pinned_verts.add(vi)
            max_shift_seen = max(max_shift_seen, float(delta.length))
            break

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _resolve_self_intersections(bm, orig_coords_peaks)
    bm.to_mesh(me)
    bm.free()
    me.update()

    st_peak = mesh_stats(obj)
    if st_peak["non_manifold_edges"] != 0 or st_peak["zero_area_faces"] != 0:
        repair_manifold_mesh(obj, weld_dist=1e-5)
        pinned_verts = set()
        for v in obj.data.vertices:
            if any((v.co - p_peak).length < 1e-4 for _, p_peak in peaks):
                pinned_verts.add(v.index)

    # Normal clamped shrinkwrap on remaining vertices (never pulling pinned peak tips back down)
    rem_shift = shrinkwrap_preserve_silhouette(
        obj, source_obj, max_shift_ratio=max_shift_ratio, blend=blend, skip_verts=pinned_verts
    )
    _resolve_voxel_islands(obj, orig_coords=orig_coords_peaks)
    return len(pinned_verts), round(max(max_shift_seen, rem_shift), 5)


def enforce_x_symmetry_mirror(
    cand: bpy.types.Object,
    source_obj: bpy.types.Object,
    asset_type: str,
    max_tris: int,
    base_iou: float,
) -> tuple[bpy.types.Object, bool, str]:
    """Mirror quad topology across X=0 when source symmetry holds; keep original if any guard fails."""
    sym_obj = clone_object(cand, "_Sym_Candidate")
    try:
        bm = bmesh.new()
        bm.from_mesh(sym_obj.data)
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=(0.0, 0.0, 0.0),
            plane_no=(1.0, 0.0, 0.0),
            clear_inner=True,
            dist=1e-5,
        )
        for v in bm.verts:
            if abs(v.co.x) < 2e-4:
                v.co.x = 0.0
        bm.to_mesh(sym_obj.data)
        bm.free()
        sym_obj.data.update()

        bpy.ops.object.select_all(action="DESELECT")
        sym_obj.select_set(True)
        bpy.context.view_layer.objects.active = sym_obj
        mod = sym_obj.modifiers.new("Forge3D_Mirror", "MIRROR")
        mod.use_axis = (True, False, False)
        mod.use_clip = True
        mod.use_bisect_axis = (True, False, False)
        mod.merge_threshold = 2e-4
        bpy.ops.object.modifier_apply(modifier=mod.name)

        triangulate_ngons_only(sym_obj)
        st = repair_manifold_mesh(sym_obj, weld_dist=1e-5)
        ensure_grounded_identity(sym_obj)
        st = mesh_stats(sym_obj)

        if st["non_manifold_edges"] != 0 or st["zero_area_faces"] != 0:
            bpy.data.objects.remove(sym_obj, do_unlink=True)
            return cand, False, f"sym_rejected_manifold:nm={st['non_manifold_edges']}"
        if st["quad_ratio"] < 0.80:
            bpy.data.objects.remove(sym_obj, do_unlink=True)
            return cand, False, f"sym_rejected_quad_ratio:{st['quad_ratio']}"
        if st["triangles"] > max_tris:
            decimate_to_tris(sym_obj, int(max_tris * 0.95), max_tris, "prop", use_protection=False)
            st = mesh_stats(sym_obj)
            if st["non_manifold_edges"] != 0 or st["triangles"] > max_tris:
                bpy.data.objects.remove(sym_obj, do_unlink=True)
                return cand, False, f"sym_rejected_budget:{st['triangles']}>{max_tris}"

        fid_sym = measure_candidate_fidelity(sym_obj, source_obj, asset_type, target_tris=max_tris)
        if not fid_sym["ok"] or (base_iou - fid_sym["iou_min"]) > 0.02:
            bpy.data.objects.remove(sym_obj, do_unlink=True)
            return cand, False, f"sym_rejected_iou:{fid_sym['iou_min']:.3f}<{base_iou:.3f}-0.02"

        if is_humanoid_type(asset_type):
            ok_limb, limb_msg = check_humanoid_limb_separation(sym_obj)
            if not ok_limb:
                bpy.data.objects.remove(sym_obj, do_unlink=True)
                return cand, False, f"sym_rejected_{limb_msg}"

        bpy.data.objects.remove(cand, do_unlink=True)
        return sym_obj, True, f"sym_mirrored_ok:{st['triangles']}tris_q{st['quad_ratio']}"
    except Exception as exc:
        if sym_obj and sym_obj.name in bpy.data.objects:
            bpy.data.objects.remove(sym_obj, do_unlink=True)
        return cand, False, f"sym_exception:{exc}"


def try_autoremesher(
    clean_obj: bpy.types.Object,
    target_tris: int,
    max_tris: int,
    min_ratio: float,
    max_ratio: float,
    sharp_deg: float = 75.0,
    asset_type: str = "humanoid",
) -> tuple[bpy.types.Object | None, str]:
    """Attempt external AutoRemesher CLI on Clean_Manifold; calibrate quad count, validate tris & manifoldness."""
    if not os.path.isfile(AUTOREMESHER_EXE):
        return None, "autoremesher_not_found"

    with tempfile.TemporaryDirectory(prefix="forge3d_ar_") as tmp:
        in_obj = os.path.join(tmp, "in.obj")
        out_obj = os.path.join(tmp, "out.obj")
        rep_txt = os.path.join(tmp, "report.txt")

        # Keep AutoRemesher input <= 65k tris via clean isotropic voxel resample (~55k tris, fast 5-12s run)
        ar_src = clean_obj
        ar_temp = None
        cur_ar_tris = tri_count(clean_obj)
        if cur_ar_tris > 65000:
            ar_temp = clone_object(clean_obj, "_AR_VoxSrc")
            max_d_ar = max(float(max(ar_temp.dimensions)), 1e-3)
            cur_vox = float(getattr(ar_temp.data, "remesh_voxel_size", max_d_ar * 0.004) or (max_d_ar * 0.004))
            ar_temp.data.remesh_voxel_size = max(cur_vox * math.sqrt(cur_ar_tris / 55000.0), max_d_ar * 0.002)
            ar_temp.data.remesh_voxel_adaptivity = 0.0
            ar_temp.data.use_remesh_fix_poles = False
            bpy.ops.object.select_all(action="DESELECT")
            ar_temp.select_set(True)
            bpy.context.view_layer.objects.active = ar_temp
            bpy.ops.object.voxel_remesh()
            ar_src = ar_temp

        bpy.ops.object.select_all(action="DESELECT")
        ar_src.select_set(True)
        bpy.context.view_layer.objects.active = ar_src
        bpy.ops.wm.obj_export(
            filepath=in_obj,
            export_selected_objects=True,
            export_materials=False,
            export_uv=False,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
        if ar_temp is not None:
            bpy.data.objects.remove(ar_temp, do_unlink=True)

        def _run_ar(q_count: int) -> tuple[bpy.types.Object | None, dict | None, str]:
            if os.path.isfile(out_obj):
                os.remove(out_obj)
            ar_edge_deg = max(float(sharp_deg), 65.0)
            cmd = [
                AUTOREMESHER_EXE,
                "-i",
                in_obj,
                "-o",
                out_obj,
                "--report",
                rep_txt,
                "--target-quads",
                str(q_count),
                "--adaptivity",
                "1.0",
                "--sharp-edge",
                f"{ar_edge_deg:.1f}",
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=65)
            except Exception as exc:
                return None, None, f"autoremesher_exec_error:{exc}"

            if proc.returncode != 0 or not os.path.isfile(out_obj):
                return None, None, f"autoremesher_failed_rc{proc.returncode}"

            before_objs = set(bpy.data.objects)
            bpy.ops.wm.obj_import(filepath=out_obj, forward_axis="NEGATIVE_Z", up_axis="Y")
            new_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
            if not new_objs:
                return None, None, "autoremesher_empty_import"
            c_obj = new_objs[0]
            c_obj.name = "_AR_Candidate"
            if triangulate_ngons_only(c_obj) > 0:
                repair_manifold_mesh(c_obj, weld_dist=1e-5)
            c_stats = repair_manifold_mesh(c_obj, weld_dist=1e-5)
            return c_obj, c_stats, "ok"

        target_quads = max(150, int(target_tris // 2))
        lo = int(target_tris * min_ratio)
        hi = int(target_tris * max_ratio)

        used_quads = target_quads
        cand, stats, err_msg = _run_ar(used_quads)
        if cand is None or stats is None:
            return None, err_msg

        # AutoRemesher with --adaptivity 1.0 can undershoot target_quads; calibrate up once
        if stats["triangles"] < lo and stats["triangles"] >= 160:
            used_quads = min(
                int(used_quads * (target_tris / float(stats["triangles"])) * 1.05),
                int(max_tris * 1.4),
            )
            bpy.data.objects.remove(cand, do_unlink=True)
            cand, stats, err_msg = _run_ar(used_quads)
            if cand is None or stats is None:
                return None, err_msg

        # If cand overshot max_tris or hi (e.g. elongated shapes), recalibrate target_quads down once safely
        if stats["triangles"] > max_tris:
            aim_tris = min(float(target_tris) * 0.94, float(max_tris) * 0.94)
            floor_q = max(int(target_quads * 0.35), 200)
            calib_q2 = max(floor_q, int(used_quads * aim_tris / float(max(stats["triangles"], 1))))
            bpy.data.objects.remove(cand, do_unlink=True)
            cand, stats, err_msg = _run_ar(calib_q2)
            if cand is None or stats is None:
                return None, err_msg

        if not (lo <= stats["triangles"] <= hi) or stats["non_manifold_edges"] != 0:
            msg = f"autoremesher_invalid:tris={stats['triangles']},nm={stats['non_manifold_edges']}"
            bpy.data.objects.remove(cand, do_unlink=True)
            return None, msg

        if stats["triangles"] > max_tris:
            decimate_to_tris(cand, int(max_tris * 0.95), max_tris, "prop", use_protection=False)
            stats = mesh_stats(cand)
            if stats["non_manifold_edges"] != 0 or stats["triangles"] > max_tris:
                bpy.data.objects.remove(cand, do_unlink=True)
                return None, "autoremesher_trim_failed"

        if is_humanoid_type(asset_type):
            ok_limb, limb_msg = check_humanoid_limb_separation(cand)
            if not ok_limb:
                bpy.data.objects.remove(cand, do_unlink=True)
                return None, f"autoremesher_{limb_msg}"

        ensure_grounded_identity(cand)
        return cand, f"autoremesher_ok:{stats['triangles']}tris_q{stats['quad_ratio']}"


def try_preserve_faceted_lowpoly(
    source_obj: bpy.types.Object,
    lod0_budget: int,
    asset_type: str = "humanoid",
) -> tuple[bpy.types.Object | None, str]:
    """Preserve original clean low-poly/quad meshes (<= budget*1.1 and manifold), keeping Col_Forge3D if present."""
    cand = clone_object(source_obj, "_LowPoly_Candidate")
    cand.data.materials.clear()
    orig_tris = tri_count(cand)
    if orig_tris > int(lod0_budget * 1.1):
        bpy.data.objects.remove(cand, do_unlink=True)
        return None, f"source_too_dense:{orig_tris}>{int(lod0_budget * 1.1)}"

    stats = mesh_stats(cand)
    # Skip destructive welding when source is already watertight/clean (preserves sharp UVs & Col_Forge3D)
    if stats["non_manifold_edges"] != 0 or stats["loose_verts"] != 0 or stats["zero_area_faces"] != 0:
        stats = repair_manifold_mesh(cand, weld_dist=1e-5)

    if stats["non_manifold_edges"] != 0 or stats["loose_verts"] != 0 or stats["zero_area_faces"] != 0:
        msg = f"lowpoly_repair_incomplete:nm={stats['non_manifold_edges']},loose={stats['loose_verts']}"
        bpy.data.objects.remove(cand, do_unlink=True)
        return None, msg

    # Ensure repair didn't destroy the mesh
    if stats["triangles"] < int(orig_tris * 0.85):
        bpy.data.objects.remove(cand, do_unlink=True)
        return None, f"lowpoly_repair_lost_faces:{orig_tris}->{stats['triangles']}"

    # If slightly over strict budget (between 1.0x and 1.1x), gently trim to <= budget
    if stats["triangles"] > lod0_budget:
        stats = decimate_to_tris(cand, int(lod0_budget * 0.96), lod0_budget, asset_type, use_protection=True)
        if stats["non_manifold_edges"] != 0 or stats["triangles"] > lod0_budget:
            bpy.data.objects.remove(cand, do_unlink=True)
            return None, "lowpoly_trim_failed"

    ensure_grounded_identity(cand)
    return cand, f"preserved_original_lowpoly:{stats['triangles']}tris_q{stats['quad_ratio']}"


def build_lod_from_mesh(
    parent_obj: bpy.types.Object,
    name: str,
    target_tris: int,
    max_tris: int,
    asset_type: str,
    clean_fallback: bpy.types.Object,
    preserve_parent_topology: bool = False,
) -> tuple[bpy.types.Object, dict]:
    """Generate LOD1 or LOD2 cleanly with strictly 0 non-manifold edges and <= max_tris."""
    lod = clone_object(parent_obj, name)
    stats = decimate_to_tris(lod, target_tris, max_tris, asset_type, use_protection=True)

    # For preserved clean multi-part lowpoly, retry unprotected decimate on parent_obj first
    # so modular sub-shells, UVs, and Col_Forge3D stay intact instead of falling back to Clean_Manifold!
    min_ok_tris = 12 if preserve_parent_topology else 20
    if stats["non_manifold_edges"] != 0 or stats["triangles"] > max_tris or stats["triangles"] < min_ok_tris:
        if preserve_parent_topology:
            bpy.data.objects.remove(lod, do_unlink=True)
            lod = clone_object(parent_obj, name)
            stats = decimate_to_tris(lod, target_tris, max_tris, asset_type, use_protection=False)

    if stats["non_manifold_edges"] != 0 or stats["triangles"] > max_tris or stats["triangles"] < min_ok_tris:
        bpy.data.objects.remove(lod, do_unlink=True)
        lod = clone_object(clean_fallback, name)
        stats = decimate_to_tris(lod, target_tris, max_tris, asset_type, use_protection=True)

    if stats["non_manifold_edges"] != 0:
        raise RuntimeError(f"{name} failed manifold guarantee: nm_edges={stats['non_manifold_edges']}")
    return lod, stats


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args(list(sys.argv))

    out_blend = str(Path(args.out_blend).resolve())
    report_path = str(Path(args.report).resolve())
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    profile_name, profile, pipeline_cfg = load_profile(args.budgets, args.asset_type, args.role)
    lod0_budget = int(profile["lod0_max_tris"])
    lod1_budget = int(profile["lod1_max_tris"])
    lod2_budget = int(profile["lod2_max_tris"])
    lod3_budget = max(40, int(lod2_budget * 0.55))
    min_ratio = float(pipeline_cfg.get("retopo_min_ratio", 0.65))
    max_ratio = float(pipeline_cfg.get("retopo_max_ratio", 1.35))

    source_obj = bpy.data.objects.get("Source_High")
    clean_obj = bpy.data.objects.get("Clean_Manifold")
    if source_obj is None or clean_obj is None:
        raise RuntimeError("Stage 1 blend must contain both 'Source_High' and 'Clean_Manifold'")

    sc = bpy.context.scene
    src_welded_tris = int(sc.get("forge3d_source_welded_tris", tri_count(source_obj)))
    use_sym = (args.symmetry == "on") or (args.symmetry == "auto" and bool(sc.get("forge3d_is_symmetric", False)))

    resolved_style = args.style
    if resolved_style == "auto":
        resolved_style = "faceted" if src_welded_tris <= int(lod0_budget * 1.1) else "detailed"
    sc["forge3d_style"] = resolved_style
    sc["forge3d_sharp_angle"] = float(args.sharp_angle)

    ar_sharp_deg = float(args.sharp_angle)
    wn_sharp_deg = float(args.sharp_angle)
    wn_weight = int(pipeline_cfg.get("weighted_normal_weight", 50))

    if args.target_tris > 0:
        lod0_budget = int(args.target_tris)
        lod0_target = max(100, int(lod0_budget * 0.96))
        cand_budget = lod0_budget
        lod1_budget = max(80, int(lod0_budget * 0.50))
        lod2_budget = max(40, int(lod0_budget * 0.25))
        lod3_budget = max(24, int(lod0_budget * 0.14))
        eff_min_ratio, eff_max_ratio = min_ratio, max_ratio
    elif resolved_style == "faceted":
        base_faceted = int(profile.get("faceted_lod0_tris", int(lod0_budget * 0.55)))
        if is_humanoid_type(args.asset_type) and profile_name == "hero":
            lod0_target = min(base_faceted, 2500, lod0_budget - 40)
            cand_budget = min(lod0_budget, 2560)
            eff_min_ratio = max(min_ratio, 2100.0 / float(lod0_target))
            eff_max_ratio = min(max_ratio, 2560.0 / float(lod0_target))
        else:
            lod0_target = min(base_faceted, lod0_budget - 40)
            cand_budget = lod0_budget
            eff_min_ratio, eff_max_ratio = min_ratio, max_ratio
    elif resolved_style == "stylized_quad":
        lod0_target = min(int(profile.get("stylized_quad_lod0_tris", int(lod0_budget * 0.88))), lod0_budget)
        cand_budget = lod0_budget
        eff_min_ratio, eff_max_ratio = min_ratio, max_ratio
    else:
        lod0_target = int(lod0_budget * 0.94)
        cand_budget = lod0_budget
        eff_min_ratio, eff_max_ratio = min_ratio, max_ratio

    lod0_obj = None
    retopo_attempts = []
    lod0_method = ""
    symmetry_applied = False

    # Path A: Preserve sparse clean low-poly / quad source (<= budget * 1.1) when explicitly stylized/faceted
    if resolved_style in ("faceted", "stylized_quad") or (args.remesher == "decimate" and args.asset_type == "clothes"):
        cand, msg = try_preserve_faceted_lowpoly(source_obj, lod0_budget, args.asset_type)
        retopo_attempts.append(msg)
        if cand is not None:
            lod0_obj = cand
            lod0_method = "preserve_clean_lowpoly"

    # Path B: Feature-aware quad retopology (prefer AutoRemesher curvature/adaptivity when available, fallback QuadriFlow)
    shrinkwrap_shift_m = 0.0
    if lod0_obj is None and args.remesher != "decimate":
        if args.remesher == "autoremesher":
            ladder = ("autoremesher", "quadriflow")
        elif args.remesher == "quadriflow":
            ladder = ("quadriflow", "autoremesher")
        elif AUTOREMESHER_EXE and os.path.isfile(AUTOREMESHER_EXE):
            ladder = ("autoremesher", "quadriflow")
        else:
            ladder = ("quadriflow",)

        eval_all = (args.remesher == "auto")
        passing_cands: list[tuple[float, str, bpy.types.Object, float, float]] = []

        for engine in ladder:
            if engine == "autoremesher":
                cand, msg = try_autoremesher(
                    clean_obj, lod0_target, cand_budget, eff_min_ratio, eff_max_ratio,
                    sharp_deg=ar_sharp_deg, asset_type=args.asset_type,
                )
            else:
                cand, msg = try_quadriflow(
                    clean_obj, lod0_target, cand_budget, eff_min_ratio, eff_max_ratio,
                    asset_type=args.asset_type, sharp_deg=ar_sharp_deg, use_symmetry=use_sym,
                )
            retopo_attempts.append(msg)
            if cand is not None:
                pull_r = 0.035 if is_humanoid_type(args.asset_type) else 0.060
                shift_r = 0.026 if is_humanoid_type(args.asset_type) else 0.050
                peaks_n, snap_m = feature_preserving_shrinkwrap(
                    cand, source_obj, asset_type=args.asset_type,
                    max_pull_ratio=pull_r, max_shift_ratio=shift_r, blend=0.95,
                )
                fid = measure_candidate_fidelity(cand, source_obj, args.asset_type, target_tris=lod0_budget)
                retopo_attempts.append(f"{engine}_{fid['msg']}_peaks={peaks_n}_snap={snap_m:.4f}m")
                if fid["ok"]:
                    st_c = mesh_stats(cand)
                    crown_bonus = 0.15 if fid["crown_iou_min"] >= 0.955 else 0.0
                    score_c = fid["crown_iou_min"] + fid["iou_min"] + 0.55 * st_c["quad_ratio"] + crown_bonus
                    passing_cands.append((score_c, engine, cand, snap_m, fid["iou_min"]))
                    if not eval_all:
                        break
                else:
                    bpy.data.objects.remove(cand, do_unlink=True)

        if passing_cands:
            passing_cands.sort(key=lambda item: item[0], reverse=True)
            _best_score, lod0_method, lod0_obj, shrinkwrap_shift_m, base_iou = passing_cands[0]
            for _sc_o, _eng_o, c_other, _sm_o, _iou_o in passing_cands[1:]:
                bpy.data.objects.remove(c_other, do_unlink=True)

            # Apply symmetry mirroring across X=0 when detected / requested
            if use_sym and lod0_method in ("autoremesher", "quadriflow"):
                lod0_obj, symmetry_applied, sym_msg = enforce_x_symmetry_mirror(
                    lod0_obj, source_obj, args.asset_type, cand_budget, base_iou
                )
                retopo_attempts.append(sym_msg)

    # Fallback: Feature/joint-protected Collapse Decimate on Clean_Manifold
    if lod0_obj is None:
        lod0_obj = clone_object(clean_obj, "Mesh_LOD0")
        decimate_to_tris(lod0_obj, lod0_target, lod0_budget, args.asset_type, use_protection=True)
        if resolved_style == "faceted":
            peaks_f, shift_f = feature_preserving_shrinkwrap(
                lod0_obj, source_obj, asset_type=args.asset_type,
                max_pull_ratio=0.035, max_shift_ratio=0.015, blend=0.90,
            )
            sliver_weld = max(float(max(lod0_obj.dimensions)) * 0.005, 0.005)
            repair_manifold_mesh(lod0_obj, weld_dist=sliver_weld)
            triangulate_mesh(lod0_obj)
            repair_manifold_mesh(lod0_obj, weld_dist=1e-5)
            lod0_method = "adaptive_faceted_lowpoly"
            retopo_attempts.append(f"adaptive_faceted:{tri_count(lod0_obj)}tris_peaks={peaks_f}_snap={shift_f:.4f}m")
        else:
            q_after = tris_to_quads_safe(lod0_obj)
            lod0_method = "protected_collapse_decimate"
            retopo_attempts.append(f"decimate_fallback:{tri_count(lod0_obj)}tris_q={q_after:.2f}")

    lod0_obj.name = "Mesh_LOD0"
    lod0_obj.data.name = "Mesh_LOD0_Mesh"
    if triangulate_ngons_only(lod0_obj) > 0:
        repair_manifold_mesh(lod0_obj, weld_dist=1e-5)

    # Prevent pinched needle tips from breaking humanoid Voxel_Proxy during Stage 4 skinning
    if is_humanoid_type(args.asset_type):
        vox_fixed = _resolve_voxel_islands(lod0_obj)
        if vox_fixed > 0:
            ensure_grounded_identity(lod0_obj)
            retopo_attempts.append(f"vox_islands_fixed={vox_fixed}")

    lod0_stats = mesh_stats(lod0_obj)
    if lod0_stats["non_manifold_edges"] != 0:
        raise RuntimeError(f"Mesh_LOD0 is non-manifold: {lod0_stats['non_manifold_edges']}")

    # Generate configurable LOD chain (1..4 LODs) with strictly decreasing triangle counts
    num_lods = max(1, min(4, int(args.lods)))
    is_preserved_lowpoly = (lod0_method == "preserve_clean_lowpoly")
    lod_objs: list[bpy.types.Object] = [lod0_obj]
    lod_stats_list: list[dict] = [lod0_stats]
    lod_budgets_list: list[int] = [lod0_budget]

    extra_budgets = [
        (lod1_budget, 0.55, 16),
        (lod2_budget, 0.52, 12),
        (lod3_budget, 0.55, 8),
    ]
    for lod_idx in range(1, num_lods):
        prev_obj = lod_objs[-1]
        prev_tris = lod_stats_list[-1]["triangles"]
        b_cfg, frac, min_floor = extra_budgets[lod_idx - 1]
        cur_max = min(b_cfg, max(min_floor, prev_tris - max(6, int(prev_tris * 0.15))))
        cur_target = min(int(b_cfg * 0.92), max(min_floor, int(prev_tris * frac)))
        cur_obj, cur_stats = build_lod_from_mesh(
            prev_obj, f"Mesh_LOD{lod_idx}", cur_target, cur_max, args.asset_type, clean_obj,
            preserve_parent_topology=is_preserved_lowpoly,
        )
        if triangulate_ngons_only(cur_obj) > 0:
            cur_stats = repair_manifold_mesh(cur_obj, weld_dist=1e-5)
        lod_objs.append(cur_obj)
        lod_stats_list.append(cur_stats)
        lod_budgets_list.append(b_cfg)

    # Stage 5: Sharp feature preservation — normal-angle hard edges + weighted normals (no blind smoothing!)
    use_weighted_normals = not bool(args.hard_flat)
    sc["forge3d_lod0_method"] = lod0_method
    sc["forge3d_weighted_normals"] = bool(use_weighted_normals)

    for obj in lod_objs:
        obj.data.materials.clear()
        if use_weighted_normals:
            apply_weighted_normals(obj, sharp_deg=wn_sharp_deg, weight=wn_weight)
        else:
            if hasattr(obj.data, "set_sharp_from_angle"):
                obj.data.set_sharp_from_angle(angle=math.radians(wn_sharp_deg))
            set_shading(obj, smooth=False)

    lod_stats_list = [mesh_stats(obj) for obj in lod_objs]
    lod0_stats = lod_stats_list[0]
    lod1_stats = lod_stats_list[1] if len(lod_stats_list) > 1 else lod0_stats
    lod2_stats = lod_stats_list[2] if len(lod_stats_list) > 2 else lod1_stats

    # Keep only Source_High and generated Mesh_LOD* objects
    keep = {source_obj, *lod_objs}
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)

    # Verify strict LOD monotonicity & LOD0 budget
    t_counts = [st["triangles"] for st in lod_stats_list]
    if t_counts[0] > lod0_budget:
        raise RuntimeError(f"LOD0 triangle budget exceeded: {t_counts[0]} > {lod0_budget}")
    for k in range(1, len(t_counts)):
        if not (t_counts[k] < t_counts[k - 1]):
            raise RuntimeError(f"LOD triangle hierarchy violated: {t_counts}")

    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    report = {
        "stage": "02_retopo_lods",
        "out_blend": out_blend,
        "asset_type": args.asset_type,
        "budget_profile": profile_name,
        "requested_style": args.style,
        "resolved_style": resolved_style,
        "lod0_method": lod0_method,
        "sharp_angle_deg": wn_sharp_deg,
        "symmetry_requested": args.symmetry,
        "symmetry_applied": symmetry_applied,
        "weighted_normals": bool(use_weighted_normals),
        "num_lods": num_lods,
        "quad_ratio": lod0_stats["quad_ratio"],
        "lod0_quad_ratio": lod0_stats["quad_ratio"],
        "lod1_quad_ratio": lod1_stats["quad_ratio"],
        "lod2_quad_ratio": lod2_stats["quad_ratio"],
        "retopo_attempts": retopo_attempts,
        "budgets": {
            "lod0_max_tris": lod0_budget,
            "lod1_max_tris": lod1_budget,
            "lod2_max_tris": lod2_budget,
        },
        "lod0": lod0_stats,
        "lod1": lod1_stats,
        "lod2": lod2_stats,
        "lods": {f"LOD{idx}": st for idx, st in enumerate(lod_stats_list)},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    t0_cnt = t_counts[0]
    lod_summary = ", ".join(
        f"LOD{idx}={st['triangles']:,}/{b_val:,}" for idx, (st, b_val) in enumerate(zip(lod_stats_list, lod_budgets_list))
    )
    print(
        f"[stage2] OK in {report['elapsed_sec']}s | style={resolved_style} method={lod0_method} sym={symmetry_applied} | "
        f"{lod_summary} (q={lod0_stats['quad_ratio']:.2f}, nm={lod0_stats['non_manifold_edges']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
