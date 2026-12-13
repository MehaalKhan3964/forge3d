"""Stage 1: Sanitize raw AI-generated 3D mesh for mobile game production.

CLI:
    blender -b -P 01_sanitize_ai_mesh.py -- <input_model> <out_blend> \
        --type <humanoid|creature|prop> [--height <meters>] \
        [--facing <auto|-Y|+Y|+X|-X>] [--voxel-fraction <float>] \
        --report <stage1.json>

Outputs `<out_blend>` containing:
  - `Source_High`: cleaned, oriented, scaled, grounded high-poly mesh with original materials/UVs
                   (untouched topology except debris removal & transform normalization, used for baking)
  - `Clean_Manifold`: watertight voxel-remeshed manifold shell (0 non-manifold edges, outward normals,
                      grounded at Z=0, centered X/Y=0, scale=(1,1,1))
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np
from scipy import ndimage


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Stage 1: Sanitize raw AI mesh")
    ap.add_argument("input_model", type=str, help="Input .glb/.gltf/.obj/.fbx file")
    ap.add_argument("out_blend", type=str, help="Output .blend path")
    ap.add_argument(
        "--type",
        dest="asset_type",
        default="humanoid",
        choices=["humanoid", "hero", "npc", "clothes", "creature", "animal", "prop", "vehicle", "weapon"],
        help="Asset category",
    )
    ap.add_argument(
        "--pivot",
        default="bottom",
        choices=["bottom", "center"],
        help="Grounding mode: 'bottom' puts min Z at 0, 'center' centers X/Y/Z around (0,0,0)",
    )
    ap.add_argument(
        "--preserve-origin",
        action="store_true",
        help="Keep original world position & orientation (ideal for modular clothes aligned to a character rig)",
    )
    ap.add_argument(
        "--height",
        type=float,
        default=-1.0,
        help="Target height in meters (<=0 uses default 1.65m for humanoid/hero/npc, keeps original for creature/prop)",
    )
    ap.add_argument(
        "--facing",
        default="auto",
        choices=["auto", "-Y", "+Y", "+X", "-X"],
        help="Override detected forward facing direction before rotating to -Y",
    )
    ap.add_argument(
        "--voxel-fraction",
        type=float,
        default=0.004,
        help="Voxel remesh size as fraction of height/max-dim",
    )
    ap.add_argument(
        "--debris-ratio",
        type=float,
        default=0.015,
        help="Delete disconnected floating debris islands below this volume fraction",
    )
    ap.add_argument("--report", type=str, required=True, help="Output JSON report path")
    return ap.parse_args(argv)


def is_humanoid_type(asset_type: str) -> bool:
    return asset_type in ("humanoid", "hero", "npc")


def import_model(filepath: str) -> None:
    ext = Path(filepath).suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=filepath)
        else:
            bpy.ops.import_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    else:
        raise ValueError(f"Unsupported input format: {ext}")


def world_bbox(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    bpy.context.view_layer.update()
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.zeros(3), np.zeros(3)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mat = np.array(obj.matrix_world, dtype=np.float64)
    co = co @ mat[:3, :3].T + mat[:3, 3]
    return co.min(axis=0), co.max(axis=0)


def mesh_stats(obj: bpy.types.Object) -> dict:
    me = obj.data
    me.calc_loop_triangles()
    bm = bmesh.new()
    bm.from_mesh(me)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    bdry_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    multi_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    loose_verts = sum(1 for v in bm.verts if len(v.link_faces) == 0)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    bm.free()
    bmin, bmax = world_bbox(obj)
    return {
        "verts": len(me.vertices),
        "polygons": len(me.polygons),
        "triangles": len(me.loop_triangles),
        "non_manifold_edges": nm_edges,
        "boundary_edges": bdry_edges,
        "wire_edges": wire_edges,
        "multi_face_edges": multi_edges,
        "loose_verts": loose_verts,
        "zero_area_faces": zero_faces,
        "bbox_min": [round(float(x), 5) for x in bmin],
        "bbox_max": [round(float(x), 5) for x in bmax],
        "dimensions": [round(float(x), 5) for x in (bmax - bmin)],
    }


def apply_all_transforms(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def center_and_ground(
    obj: bpy.types.Object,
    target_height: float = 0.0,
    pivot: str = "bottom",
    preserve_origin: bool = False,
) -> tuple[float, np.ndarray]:
    """Normalize object transform to identity, optionally scale, and align pivot (bottom/center/preserve)."""
    me = obj.data
    mat = np.array(obj.matrix_world, dtype=np.float64)
    n = len(me.vertices)
    if n == 0:
        return 1.0, np.zeros(3)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    co_w = co @ mat[:3, :3].T + mat[:3, 3]

    vmin = co_w.min(axis=0)
    vmax = co_w.max(axis=0)
    height = float(vmax[2] - vmin[2])
    scale_factor = 1.0
    if target_height > 0.0 and height > 1e-6:
        scale_factor = target_height / height

    if preserve_origin:
        co_norm = co_w * scale_factor
    else:
        cx = 0.5 * (vmin[0] + vmax[0])
        cy = 0.5 * (vmin[1] + vmax[1])
        cz = 0.5 * (vmin[2] + vmax[2]) if pivot == "center" else vmin[2]
        co_norm = (co_w - np.array([cx, cy, cz], dtype=np.float64)) * scale_factor
        vmin2 = co_norm.min(axis=0)
        vmax2 = co_norm.max(axis=0)
        co_norm[:, 0] -= 0.5 * (vmin2[0] + vmax2[0])
        co_norm[:, 1] -= 0.5 * (vmin2[1] + vmax2[1])
        co_norm[:, 2] -= (0.5 * (vmin2[2] + vmax2[2]) if pivot == "center" else vmin2[2])

    me.vertices.foreach_set("co", co_norm.ravel().astype(np.float32))
    me.update()
    obj.matrix_world = mathutils.Matrix.Identity(4)
    return scale_factor, (co_norm.max(axis=0) - co_norm.min(axis=0))


def _is_closed_2manifold_component(flist: list[int], bm_faces, inv: np.ndarray) -> bool:
    """Return True if component has >= 4 faces and forms a closed 2-manifold shell (even across UV splits)."""
    if len(flist) < 4:
        return False
    if all(len(e.link_faces) == 2 for fi in flist for e in bm_faces[fi].edges):
        return True
    edge_counts: dict[tuple[int, int], int] = {}
    for fi in flist:
        for e in bm_faces[fi].edges:
            a = int(inv[e.verts[0].index])
            b = int(inv[e.verts[1].index])
            if a == b:
                return False
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    return bool(edge_counts) and all(cnt == 2 for cnt in edge_counts.values())


def remove_floating_debris(obj: bpy.types.Object, min_vol_ratio: float = 0.015) -> dict:
    """Delete genuine floating debris islands while preserving legitimate multi-part sub-assemblies.

    Important: glTF meshes arrive with vertices split along UV/normal seams, so naive
    bmesh connectivity treats every UV island as separate! We group faces using
    spatially welded vertex coordinates (quantized to 1e-4 of max dimension) so
    UV seams stay connected.
    Protected components (never deleted as debris):
      - Closed 2-manifold components with >= 4 faces
      - Significant structural sub-parts (>= 24 faces AND intersecting the main assembly bbox,
        or >= 0.15% of total surface area with >= 12 faces)
    Only tiny disconnected/detached noise specks or slivers are removed.
    """
    me = obj.data
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_verts == 0 or n_polys == 0:
        return {"components_before": 0, "components_removed": 0, "faces_removed": 0, "protected_manifold": 0}

    co = np.empty(n_verts * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)
    bmin_all = co.min(axis=0)
    bmax_all = co.max(axis=0)
    extent = float(np.max(bmax_all - bmin_all))
    overall_diag = float(np.linalg.norm(bmax_all - bmin_all))
    eps = max(extent * 1e-4, 1e-5)

    # Quantize vertex positions to weld UV/normal splits for connectivity
    q = np.rint(co / eps).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_weld = int(inv.max()) + 1

    parent = np.arange(n_weld, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    face_rep = np.empty(len(bm.faces), dtype=np.int32)
    for fi, f in enumerate(bm.faces):
        r0 = find(int(inv[f.verts[0].index]))
        for v in f.verts[1:]:
            rv = find(int(inv[v.index]))
            if rv != r0:
                parent[rv] = r0
        face_rep[fi] = r0

    comp_faces: dict[int, list[int]] = {}
    for fi in range(len(bm.faces)):
        root = find(int(face_rep[fi]))
        comp_faces.setdefault(root, []).append(fi)

    if len(comp_faces) <= 1:
        bm.free()
        return {"components_before": len(comp_faces), "components_removed": 0, "faces_removed": 0, "protected_manifold": 0}

    # Estimate bounding box, volume & surface area per component
    comp_metrics: list[tuple[int, float, float, int, np.ndarray, np.ndarray, float]] = []
    total_area = 0.0
    for root, flist in comp_faces.items():
        v_idx = set()
        area = 0.0
        for fi in flist:
            f = bm.faces[fi]
            area += f.calc_area()
            for v in f.verts:
                v_idx.add(v.index)
        pts = co[list(v_idx)]
        cmin = pts.min(axis=0)
        cmax = pts.max(axis=0)
        dims = np.maximum(cmax - cmin, 1e-5)
        bbox_vol = float(dims[0] * dims[1] * dims[2])
        cdiag = float(np.linalg.norm(dims))
        total_area += area
        comp_metrics.append((root, bbox_vol, area, len(flist), cmin, cmax, cdiag))

    # Rank by (area, vol) and compute structural assembly union bbox so detached hoses/accessories
    # adjacent to ANY major part (not just the single largest sub-patch) are protected
    comp_metrics.sort(key=lambda x: (x[2], x[1]), reverse=True)
    main_vol = comp_metrics[0][1]
    main_area = comp_metrics[0][2]
    struct_parts = [c for c in comp_metrics if c[3] >= 32 or (c[2] / max(total_area, 1e-9)) >= 0.002]
    if not struct_parts:
        struct_parts = [comp_metrics[0]]
    asm_cmin = np.min(np.stack([c[4] for c in struct_parts], axis=0), axis=0)
    asm_cmax = np.max(np.stack([c[5] for c in struct_parts], axis=0), axis=0)
    pad = max(overall_diag * 0.02, 1e-4)

    drop_roots = set()
    protected_manifold = 0
    for root, vol, area, nf, cmin, cmax, cdiag in comp_metrics[1:]:
        if _is_closed_2manifold_component(comp_faces[root], bm.faces, inv):
            protected_manifold += 1
            continue
        touches_asm = bool(np.all(cmax >= (asm_cmin - pad)) and np.all(cmin <= (asm_cmax + pad)))
        area_frac = area / max(total_area, 1e-9)
        if touches_asm and nf >= 24:
            continue
        if area_frac >= 0.0015 and nf >= 12:
            continue
        # Only drop genuine tiny noise crumbs or far-detached small specks
        if (nf < 24 and area_frac < 0.001 and cdiag < 0.04 * overall_diag) or (
            not touches_asm and vol < main_vol * min_vol_ratio and area < main_area * min_vol_ratio
        ):
            drop_roots.add(root)

    if not drop_roots:
        bm.free()
        return {
            "components_before": len(comp_faces),
            "components_removed": 0,
            "faces_removed": 0,
            "protected_manifold": protected_manifold,
        }

    faces_to_del = [bm.faces[fi] for r in drop_roots for fi in comp_faces[r]]
    n_del = len(faces_to_del)
    bmesh.ops.delete(bm, geom=faces_to_del, context="FACES")
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    return {
        "components_before": len(comp_faces),
        "components_removed": len(drop_roots),
        "faces_removed": n_del,
        "protected_manifold": protected_manifold,
    }


def detect_and_align_facing(obj: bpy.types.Object, asset_type: str, facing_override: str) -> dict:
    """Ensure humanoid faces -Y in Blender (+Z in Unity) with arms along X and Z up."""
    info = {
        "rotated_x_deg": 0.0,
        "rotated_z_deg": 0.0,
        "facing_method": facing_override,
        "foot_neg_ext": 0.0,
        "foot_pos_ext": 0.0,
    }
    if not is_humanoid_type(asset_type) and facing_override == "auto":
        return info

    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return info

    def get_co() -> np.ndarray:
        arr = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", arr)
        return arr.reshape(n, 3)

    def rotate_mesh(axis: str, deg: float) -> None:
        rad = math.radians(deg)
        rot = mathutils.Matrix.Rotation(rad, 4, axis)
        me.transform(rot)
        me.update()

    if facing_override != "auto":
        rot_map = {"-Y": 0.0, "+Y": 180.0, "+X": -90.0, "-X": 90.0}
        deg = rot_map[facing_override]
        if deg != 0.0:
            rotate_mesh("Z", deg)
        info["rotated_z_deg"] = deg
        return info

    # Auto orientation for humanoids
    co = get_co()
    dims = co.max(axis=0) - co.min(axis=0)
    # 1. Check if lying on its back (Y-up raw mesh without axis conversion)
    if dims[1] > dims[2] * 1.4 and dims[1] > dims[0] * 0.9:
        rotate_mesh("X", 90.0)
        info["rotated_x_deg"] = 90.0
        co = get_co()
        dims = co.max(axis=0) - co.min(axis=0)

    # 2. Check if arm-span (widest horizontal axis) is along Y instead of X
    if dims[1] > dims[0] * 1.35:
        rotate_mesh("Z", 90.0)
        info["rotated_z_deg"] += 90.0
        co = get_co()

    # 3. Check front (-Y) vs back (+Y) using foot-to-ankle forward protrusion
    zmin, zmax = float(co[:, 2].min()), float(co[:, 2].max())
    h = max(zmax - zmin, 1e-6)
    foot = co[co[:, 2] < zmin + 0.045 * h]
    ankle = co[(co[:, 2] >= zmin + 0.06 * h) & (co[:, 2] <= zmin + 0.14 * h)]

    if len(foot) >= 10 and len(ankle) >= 10:
        ay = float(np.median(ankle[:, 1]))
        neg_ext = float(ay - foot[:, 1].min())
        pos_ext = float(foot[:, 1].max() - ay)
        foot_shift = float(foot[:, 1].mean() - ay)
        info["foot_neg_ext"] = round(neg_ext, 5)
        info["foot_pos_ext"] = round(pos_ext, 5)
        info["foot_mean_shift_y"] = round(foot_shift, 5)
        info["facing_method"] = "foot_ankle_protrusion"
        # Toes should stick forward toward -Y (neg_ext > pos_ext and foot_shift < 0)
        if pos_ext > neg_ext * 1.08 and foot_shift > 0.0:
            rotate_mesh("Z", 180.0)
            info["rotated_z_deg"] = (info["rotated_z_deg"] + 180.0) % 360.0
    return info


def analyze_limbs(obj: bpy.types.Object) -> dict:
    """Measure leg/crotch separation, armpit separation, neck Z, and arm span."""
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    zmin, zmax = float(co[:, 2].min()), float(co[:, 2].max())
    h = max(zmax - zmin, 1e-6)

    # Scan leg bands (5% to 45% height) for center X gap between left & right legs
    leg_gaps = []
    crotch_z = zmin + 0.30 * h
    for pct in range(5, 46, 2):
        z0 = zmin + (pct - 1.0) / 100.0 * h
        z1 = zmin + (pct + 1.0) / 100.0 * h
        sl = co[(co[:, 2] >= z0) & (co[:, 2] <= z1)]
        if len(sl) < 6:
            continue
        xs = np.sort(sl[:, 0])
        diffs = np.diff(xs)
        # Look for a clear gap crossing near x=0 (between -0.15*w and +0.15*w)
        best_gap = 0.0
        for idx in np.where(diffs > 0.006)[0]:
            x_left, x_right = xs[idx], xs[idx + 1]
            if x_left < 0.05 * h and x_right > -0.05 * h:
                gap = float(x_right - x_left)
                if gap > best_gap:
                    best_gap = gap
        if best_gap > 0.0:
            leg_gaps.append((pct, zmin + pct / 100.0 * h, best_gap))

    legs_separated = len(leg_gaps) >= 3
    if leg_gaps:
        crotch_z = leg_gaps[-1][1]
        min_leg_gap = min(g[2] for g in leg_gaps)
        max_leg_gap = max(g[2] for g in leg_gaps)
    else:
        min_leg_gap = 0.0
        max_leg_gap = 0.0

    # Check if there is a thin bridge between legs below 25% height when legs aren't separated
    thin_leg_bridge = False
    if not legs_separated:
        sl = co[(co[:, 2] >= zmin + 0.08 * h) & (co[:, 2] <= zmin + 0.25 * h)]
        if len(sl) > 20:
            mid = sl[np.abs(sl[:, 0]) < 0.02 * h]
            sides = sl[np.abs(sl[:, 0]) >= 0.04 * h]
            if len(mid) > 0 and len(sides) > 10:
                mid_depth = float(np.ptp(mid[:, 1]))
                side_depth = float(np.ptp(sides[:, 1]))
                if side_depth > 1e-4 and (mid_depth / side_depth) < 0.25:
                    thin_leg_bridge = True

    # Find neck (narrowest X-width in top 8%..35% down from top)
    nb = 100
    band = np.clip(((zmax - co[:, 2]) / h * nb).astype(int), 0, nb - 1)
    widths = np.array(
        [float(np.ptp(co[band == b, 0])) if (band == b).sum() > 2 else 1e9 for b in range(nb)],
        dtype=np.float64,
    )
    neck_band = 8 + int(np.argmin(widths[8:35]))
    neck_z = zmax - (neck_band + 0.5) / nb * h

    # Find arm span & armpit Z (widest horizontal band between 50% and 88% height)
    arm_z_bands = []
    for pct in range(50, 88, 2):
        z0 = zmin + (pct - 1.5) / 100.0 * h
        z1 = zmin + (pct + 1.5) / 100.0 * h
        sl = co[(co[:, 2] >= z0) & (co[:, 2] <= z1)]
        if len(sl) < 6:
            continue
        w = float(np.ptp(sl[:, 0]))
        arm_z_bands.append((pct, zmin + pct / 100.0 * h, w))

    arm_span = max((b[2] for b in arm_z_bands), default=float(np.ptp(co[:, 0])))
    shoulder_z = max(arm_z_bands, key=lambda b: b[2])[1] if arm_z_bands else zmin + 0.72 * h

    # Check armpit separation: below shoulder_z (down to 45% height), torso width should narrow sharply
    torso_sl = co[(co[:, 2] >= zmin + 0.45 * h) & (co[:, 2] <= zmin + 0.56 * h)]
    torso_w = float(np.ptp(torso_sl[:, 0])) if len(torso_sl) > 6 else arm_span * 0.4
    armpits_separated = arm_span > torso_w * 1.45

    # Estimate armpit_z as lowest band where width > torso_w * 1.35
    armpit_z = shoulder_z - 0.06 * h
    for pct, zv, w in arm_z_bands:
        if w > torso_w * 1.35:
            armpit_z = zv
            break

    return {
        "legs_separated": bool(legs_separated),
        "thin_leg_bridge_detected": bool(thin_leg_bridge),
        "crotch_z": round(float(crotch_z), 4),
        "min_leg_gap_m": round(float(min_leg_gap), 4),
        "max_leg_gap_m": round(float(max_leg_gap), 4),
        "armpits_separated": bool(armpits_separated),
        "armpit_z": round(float(armpit_z), 4),
        "shoulder_z": round(float(shoulder_z), 4),
        "neck_z": round(float(neck_z), 4),
        "torso_width_m": round(float(torso_w), 4),
        "arm_span_m": round(float(arm_span), 4),
    }


def analyze_geometry_and_symmetry(obj: bpy.types.Object, asset_type: str) -> tuple[dict, dict]:
    """Generic geometry measurement, PCA extent, shell count, curvature zones, and bilateral X-symmetry."""
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        empty_geo = {
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [0.0, 0.0, 0.0],
            "dimensions": [0.0, 0.0, 0.0],
            "diag_m": 0.0,
            "aspect_ratios": [1.0, 1.0, 1.0],
            "pca_extents": [0.0, 0.0, 0.0],
            "component_count": 0,
            "segments": {},
        }
        empty_sym = {"is_symmetric": False, "symmetry_score": 0.0, "p90_dist_norm": 1.0, "mean_dist_norm": 1.0}
        return empty_geo, empty_sym

    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    bmin = co.min(axis=0)
    bmax = co.max(axis=0)
    dims = np.maximum(bmax - bmin, 1e-6)
    diag = float(np.linalg.norm(dims))
    max_d = float(np.max(dims))
    aspects = [round(float(d / max_d), 4) for d in dims]

    # PCA principal axis extents (sorted descending)
    centered = co - co.mean(axis=0)
    if n >= 3:
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        proj = centered @ eigvecs
        pca_ext = sorted([float(x) for x in (proj.max(axis=0) - proj.min(axis=0))], reverse=True)
    else:
        pca_ext = sorted([float(d) for d in dims], reverse=True)

    # Spatial-welded shell count + curvature/dihedral high-feature zone detection
    eps = max(max_d * 1e-4, 1e-5)
    q = np.rint(co / eps).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_weld = int(inv.max()) + 1
    parent = np.arange(n_weld, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    for f in bm.faces:
        r0 = _find(int(inv[f.verts[0].index]))
        for v in f.verts[1:]:
            rv = _find(int(inv[v.index]))
            if rv != r0:
                parent[rv] = r0
    comp_sizes: dict[int, int] = {}
    for f in bm.faces:
        root = _find(int(inv[f.verts[0].index]))
        comp_sizes[root] = comp_sizes.get(root, 0) + 1

    # Dihedral feature angle per vertex
    vert_max_angle = np.zeros(n, dtype=np.float64)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            ang = float(e.calc_face_angle(0.0))
            v0, v1 = e.verts[0].index, e.verts[1].index
            if ang > vert_max_angle[v0]:
                vert_max_angle[v0] = ang
            if ang > vert_max_angle[v1]:
                vert_max_angle[v1] = ang
    bm.free()

    sharp_thresh = math.radians(30.0)
    high_feature_mask = vert_max_angle >= sharp_thresh
    high_feat_frac = float(high_feature_mask.mean())

    # Spatial high-feature density across vertical thirds (normalized [0..1] along height)
    z0, z1 = float(bmin[2]), float(bmax[2])
    h_span = max(z1 - z0, 1e-6)
    z_norm = (co[:, 2] - z0) / h_span
    seg_info = {}
    for label, lo, hi in (("lower_third", 0.0, 0.33), ("middle_third", 0.33, 0.67), ("upper_third", 0.67, 1.01)):
        m_band = (z_norm >= lo) & (z_norm < hi)
        if m_band.any():
            pts_b = co[m_band]
            seg_info[label] = {
                "vert_fraction": round(float(m_band.mean()), 4),
                "feature_fraction": round(float(high_feature_mask[m_band].mean()), 4),
                "x_span_norm": round(float(np.ptp(pts_b[:, 0]) / max(dims[0], 1e-6)), 4),
                "y_span_norm": round(float(np.ptp(pts_b[:, 1]) / max(dims[1], 1e-6)), 4),
            }

    # Bilateral X-symmetry detection via KDTree on up to 8000 uniformly sampled vertices
    step = max(1, n // 8000)
    pts = co[::step]
    cx = 0.5 * float(bmin[0] + bmax[0])
    kd = mathutils.kdtree.KDTree(len(pts))
    for i, row in enumerate(pts):
        kd.insert((float(row[0]), float(row[1]), float(row[2])), i)
    kd.balance()

    dists = np.empty(len(pts), dtype=np.float64)
    for i, row in enumerate(pts):
        mx = 2.0 * cx - float(row[0])
        _co, _idx, d = kd.find((mx, float(row[1]), float(row[2])))
        dists[i] = float(d)

    p90_dist = float(np.percentile(dists, 90.0))
    p98_dist = float(np.percentile(dists, 98.0))
    mean_dist = float(np.mean(dists))
    outlier_frac = float((dists > 0.02 * diag).mean())
    p90_norm = p90_dist / max(diag, 1e-6)
    p98_norm = p98_dist / max(diag, 1e-6)
    mean_norm = mean_dist / max(diag, 1e-6)
    symmetry_score = max(
        0.0,
        min(1.0, 1.0 - max(p90_dist / max(0.04 * diag, 1e-6), p98_dist / max(0.06 * diag, 1e-6))),
    )
    is_symmetric = bool(
        p90_norm <= 0.007 and p98_norm <= 0.011 and outlier_frac <= 0.01
    )

    geo = {
        "asset_type": asset_type,
        "bbox_min": [round(float(x), 5) for x in bmin],
        "bbox_max": [round(float(x), 5) for x in bmax],
        "dimensions": [round(float(x), 5) for x in dims],
        "diag_m": round(diag, 5),
        "aspect_ratios": aspects,
        "pca_extents": [round(x, 5) for x in pca_ext],
        "component_count": len(comp_sizes),
        "top_component_faces": sorted(comp_sizes.values(), reverse=True)[:8],
        "high_feature_vert_fraction": round(high_feat_frac, 4),
        "segments": seg_info,
    }
    sym = {
        "axis": "X",
        "center_x": round(cx, 5),
        "sample_count": int(len(pts)),
        "p90_dist_m": round(p90_dist, 5),
        "p98_dist_m": round(p98_dist, 5),
        "mean_dist_m": round(mean_dist, 5),
        "p90_dist_norm": round(p90_norm, 5),
        "p98_dist_norm": round(p98_norm, 5),
        "mean_dist_norm": round(mean_norm, 5),
        "outlier_frac": round(outlier_frac, 4),
        "symmetry_score": round(symmetry_score, 4),
        "is_symmetric": is_symmetric,
    }
    return geo, sym


def carve_thin_leg_bridge(obj: bpy.types.Object, height: float) -> bool:
    """If a thin AI web fuses the legs below 26% height, delete faces in |x| < 0.008*h."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    cut_x = 0.008 * height
    cut_z = 0.26 * height
    to_del = [
        f for f in bm.faces
        if f.calc_center_median().z < cut_z and abs(f.calc_center_median().x) < cut_x
    ]
    if not to_del:
        bm.free()
        return False
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    bm.to_mesh(me)
    bm.free()
    me.update()
    return True


def solidify_hollow_shell(
    clean: bpy.types.Object,
    voxel_size: float,
    min_leg_gap: float = 0.0,
    asset_type: str = "humanoid",
) -> dict:
    """Detect and solidify hollow/double-walled AI meshes without inflating thin geometry or plugging open concavities.

    - For humanoids: 2D Z-slice + 3D flood-fill seals unclosed soles/double-walled AI shells.
    - For non-humanoids (props/vehicles/weapons/creatures): strictly 3D flood-fill without
      dilation or 2D slice cupping, so open undersides (helmets, bowls, cars) and thin spikes
      / blades are preserved intact.
    """
    bm_vol = bmesh.new()
    bm_vol.from_mesh(clean.data)
    bm_vol.normal_update()
    vol_before = float(abs(bm_vol.calc_volume(signed=True)))
    bm_vol.free()

    n = len(clean.data.vertices)
    if n < 16:
        return {"solidified": False, "vol_before": round(vol_before, 5), "vol_after": round(vol_before, 5)}

    co = np.empty(n * 3, dtype=np.float64)
    clean.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    bmin_raw = co.min(axis=0)
    bmax_raw = co.max(axis=0)
    max_dim = float(np.max(bmax_raw - bmin_raw))

    # Scale-proportional voxel size (no hardcoded 4mm floor that bloats small toys or thin blades)
    humanoid_mode = is_humanoid_type(asset_type)
    vs = max(voxel_size, max_dim * (0.0024 if humanoid_mode else 0.0020))
    if humanoid_mode and min_leg_gap > 0.0:
        vs = min(vs, max(min_leg_gap * 0.25, max_dim * 0.0020))

    bmin = bmin_raw - vs * 2.0
    bmax = bmax_raw + vs * 2.0
    shape = np.ceil((bmax - bmin) / vs).astype(int) + 1
    # Guard RAM for giant props: cap max dimension at 360 voxels
    max_dim_vox = int(shape.max())
    if max_dim_vox > 360:
        vs = vs * (max_dim_vox / 360.0)
        bmin = bmin_raw - vs * 2.0
        bmax = bmax_raw + vs * 2.0
        shape = np.ceil((bmax - bmin) / vs).astype(int) + 1

    grid = np.zeros(shape, dtype=bool)
    idx = np.clip(np.rint((co - bmin) / vs).astype(int), 0, shape - 1)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    if humanoid_mode:
        # Seal 1-voxel discretization gaps -> fill every horizontal Z-slice + 3D cavities -> erode back
        grid_d = ndimage.binary_dilation(grid, iterations=1)
        solid = np.empty_like(grid_d)
        for k in range(shape[2]):
            solid[:, :, k] = ndimage.binary_fill_holes(grid_d[:, :, k])
        solid = ndimage.binary_fill_holes(solid)
        solid = ndimage.binary_erosion(solid, iterations=1)
    else:
        # Non-humanoids: only fill genuinely enclosed 3D interior pockets without outer inflation
        solid = ndimage.binary_fill_holes(grid)

    solid_vol = float(solid.sum()) * (vs ** 3)
    if vol_before > 1e-9 and solid_vol < vol_before * 1.15:
        return {
            "solidified": False,
            "vol_before": round(vol_before, 5),
            "vol_solid_est": round(solid_vol, 5),
            "vol_after": round(vol_before, 5),
        }
    if not humanoid_mode and vol_before > 1e-9 and solid_vol > vol_before * 4.5:
        return {
            "solidified": False,
            "skipped_reason": "open_concavity_guard",
            "vol_before": round(vol_before, 5),
            "vol_solid_est": round(solid_vol, 5),
            "vol_after": round(vol_before, 5),
        }

    # Keep only significant solid components (>= 0.3% of largest solid component)
    lbl, n_c = ndimage.label(solid)
    if n_c > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        keep = sizes >= max(sizes.max() * 0.003, 30)
        solid = keep[lbl]

    # Vectorized extraction of exact exterior voxel boundary quads (100% outward-facing)
    p = np.pad(solid, 1, mode="constant", constant_values=False)
    nx, ny, nz = solid.shape

    def emit_faces(mask: np.ndarray, axis: int, sign: int) -> np.ndarray:
        xs, ys, zs = np.nonzero(mask)
        if len(xs) == 0:
            return np.zeros((0, 4, 3), dtype=np.int32)
        if axis == 0:
            x = xs + (1 if sign > 0 else 0)
            c = np.stack(
                [
                    np.stack([x, ys, zs], 1),
                    np.stack([x, ys + 1, zs], 1),
                    np.stack([x, ys + 1, zs + 1], 1),
                    np.stack([x, ys, zs + 1], 1),
                ],
                1,
            )
            if sign < 0:
                c = c[:, ::-1, :]
        elif axis == 1:
            y = ys + (1 if sign > 0 else 0)
            c = np.stack(
                [
                    np.stack([xs, y, zs], 1),
                    np.stack([xs, y, zs + 1], 1),
                    np.stack([xs + 1, y, zs + 1], 1),
                    np.stack([xs + 1, y, zs], 1),
                ],
                1,
            )
            if sign > 0:
                c = c[:, ::-1, :]
        else:
            z = zs + (1 if sign > 0 else 0)
            c = np.stack(
                [
                    np.stack([xs, ys, z], 1),
                    np.stack([xs + 1, ys, z], 1),
                    np.stack([xs + 1, ys + 1, z], 1),
                    np.stack([xs, ys + 1, z], 1),
                ],
                1,
            )
            if sign < 0:
                c = c[:, ::-1, :]
        return c

    all_q = np.concatenate(
        [
            emit_faces(solid & ~p[2:, 1:-1, 1:-1], 0, +1),
            emit_faces(solid & ~p[:-2, 1:-1, 1:-1], 0, -1),
            emit_faces(solid & ~p[1:-1, 2:, 1:-1], 1, +1),
            emit_faces(solid & ~p[1:-1, :-2, 1:-1], 1, -1),
            emit_faces(solid & ~p[1:-1, 1:-1, 2:], 2, +1),
            emit_faces(solid & ~p[1:-1, 1:-1, :-2], 2, -1),
        ],
        axis=0,
    )

    flat_c = all_q.reshape(-1, 3)
    sy = nz + 2
    sx = (ny + 2) * sy
    keys = flat_c[:, 0] * sx + flat_c[:, 1] * sy + flat_c[:, 2]
    ukeys, inv = np.unique(keys, return_inverse=True)
    ux = ukeys // sx
    rem = ukeys % sx
    uy = rem // sy
    uz = rem % sy
    verts = (np.stack([ux, uy, uz], 1) - 0.5) * vs + bmin
    faces = inv.reshape(-1, 4)

    new_me = bpy.data.meshes.new("Clean_Manifold_Solid_Mesh")
    new_me.from_pydata(verts.tolist(), [], faces.tolist())
    new_me.update()
    old_me = clean.data
    clean.data = new_me
    bpy.data.meshes.remove(old_me)

    bpy.ops.object.select_all(action="DESELECT")
    clean.select_set(True)
    bpy.context.view_layer.objects.active = clean

    # Smooth voxel staircases & re-voxel-remesh to get a smooth, 0-non-manifold solid shell
    sm = clean.modifiers.new("SolidSmooth", "SMOOTH")
    sm.factor = 0.5
    sm.iterations = 4
    bpy.ops.object.modifier_apply(modifier=sm.name)

    clean.data.remesh_voxel_size = float(max(voxel_size, vs))
    clean.data.remesh_voxel_adaptivity = 0.0
    clean.data.use_remesh_fix_poles = False
    bpy.ops.object.voxel_remesh()

    bm_after = bmesh.new()
    bm_after.from_mesh(clean.data)
    bm_after.normal_update()
    vol_after = float(abs(bm_after.calc_volume(signed=True)))
    bm_after.free()

    return {
        "solidified": True,
        "grid_voxel_m": round(float(vs), 5),
        "vol_before": round(vol_before, 5),
        "vol_after": round(vol_after, 5),
    }


def build_clean_manifold(
    source_obj: bpy.types.Object,
    voxel_size: float,
    carve_leg_bridge: bool = False,
    height: float = 1.65,
    min_leg_gap: float = 0.0,
    preserve_origin: bool = False,
    asset_type: str = "humanoid",
) -> tuple[bpy.types.Object, dict]:
    """Create watertight voxel-remeshed manifold shell `Clean_Manifold`."""
    clean = source_obj.copy()
    clean.data = source_obj.data.copy()
    clean.name = "Clean_Manifold"
    clean.data.name = "Clean_Manifold_Mesh"
    clean.data.materials.clear()
    bpy.context.scene.collection.objects.link(clean)

    bpy.ops.object.select_all(action="DESELECT")
    clean.select_set(True)
    bpy.context.view_layer.objects.active = clean

    # Weld split seams first
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    if carve_leg_bridge:
        carve_thin_leg_bridge(clean, height)

    # Thicken open 0-thickness non-humanoid shells (e.g. helmets, bowls, shrouds) inward BEFORE
    # voxelizing so OpenVDB builds a clean solid wall instead of a paper-thin double-walled wafer
    if not is_humanoid_type(asset_type):
        bm_chk = bmesh.new()
        bm_chk.from_mesh(clean.data)
        bdry_cnt = sum(1 for e in bm_chk.edges if len(e.link_faces) == 1)
        tot_e = max(len(bm_chk.edges), 1)
        bm_chk.free()
        if bdry_cnt > 0 and (bdry_cnt / tot_e) >= 0.005:
            max_dim_c = max(float(max(clean.dimensions)), 1e-4)
            pre_dims = np.array(clean.dimensions, dtype=np.float64)
            pre_sol_data = clean.data.copy()
            sol_mod = clean.modifiers.new("Forge3D_ThinShellSolidify", "SOLIDIFY")
            sol_mod.thickness = max(float(voxel_size) * 3.5, max_dim_c * 0.012)
            sol_mod.offset = -1.0
            sol_mod.use_even_offset = False
            sol_mod.thickness_clamp = 2.0
            bpy.ops.object.modifier_apply(modifier=sol_mod.name)
            bpy.context.view_layer.update()
            post_dims = np.array(clean.dimensions, dtype=np.float64)
            if np.any(post_dims > pre_dims * 1.05 + 0.02):
                old_sol = clean.data
                clean.data = pre_sol_data
                bpy.data.meshes.remove(old_sol)
            else:
                bpy.data.meshes.remove(pre_sol_data)

    # Voxel remesh for watertight manifoldness (use_remesh_fix_poles=False prevents non-manifold edges on thin shells)
    pre_vox_data = clean.data.copy()
    clean.data.remesh_voxel_size = float(voxel_size)
    clean.data.remesh_voxel_adaptivity = 0.0
    clean.data.use_remesh_fix_poles = False
    bpy.ops.object.voxel_remesh()

    # Cap excessive OpenVDB surface density while protecting humanoid leg/ankle gaps
    poly_cap = 140000 if is_humanoid_type(asset_type) else 85000
    target_polys = 110000.0 if is_humanoid_type(asset_type) else 60000.0
    if len(clean.data.polygons) > poly_cap:
        scale_v = math.sqrt(len(clean.data.polygons) / target_polys)
        new_vox = float(voxel_size) * scale_v
        if is_humanoid_type(asset_type) and min_leg_gap > 0.0:
            max_d_c = max(float(max(clean.dimensions)), 1e-4)
            new_vox = min(new_vox, max(min_leg_gap * 0.30, max_d_c * 0.0020))
        if new_vox > float(voxel_size) * 1.05:
            voxel_size = new_vox
            old_d = clean.data
            clean.data = pre_vox_data
            bpy.data.meshes.remove(old_d)
            clean.data.remesh_voxel_size = float(voxel_size)
            clean.data.remesh_voxel_adaptivity = 0.0
            clean.data.use_remesh_fix_poles = False
            bpy.ops.object.voxel_remesh()
        else:
            bpy.data.meshes.remove(pre_vox_data)
    else:
        bpy.data.meshes.remove(pre_vox_data)

    # Detect & eliminate hollow double-walled AI cavities without inflating thin/open geometry
    solidify_info = solidify_hollow_shell(
        clean, voxel_size=voxel_size, min_leg_gap=min_leg_gap, asset_type=asset_type
    )

    # Post-voxel cleanup: only weld if needed (calling remove_doubles on thin voxel walls creates multi-face edges!),
    # delete tiny specks, ensure outward normals
    bm = bmesh.new()
    bm.from_mesh(clean.data)
    bm.edges.ensure_lookup_table()
    if any(not e.is_manifold for e in bm.edges) or any(len(v.link_faces) == 0 for v in bm.verts):
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)

    # Remove only tiny disconnected voxel specks (< 0.2% of total face count), keeping real multi-part shells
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
        total_f = len(bm.faces)
        min_keep = max(int(total_f * 0.002), 12)
        drop_faces = [f for isl in islands[1:] if len(isl) < min_keep for f in isl]
        if drop_faces:
            bmesh.ops.delete(bm, geom=drop_faces, context="FACES")

    # Delete any loose edges/verts and heal any rare post-voxel non-manifold edges
    for _ in range(8):
        loose_e = [e for e in bm.edges if not e.link_faces]
        if loose_e:
            bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
        multi_e = [e for e in bm.edges if len(e.link_faces) > 2]
        if multi_e:
            fins = {
                min(e.link_faces, key=lambda f: f.calc_area())
                for e in multi_e
            }
            bmesh.ops.delete(bm, geom=list(fins), context="FACES")
            continue
        bdry_e = [e for e in bm.edges if len(e.link_faces) == 1]
        if bdry_e:
            try:
                res = bmesh.ops.holes_fill(bm, edges=bdry_e, sides=0)
                if res.get("faces"):
                    bmesh.ops.triangulate(bm, faces=res["faces"])
                    continue
            except Exception:
                pass
            stubs = [f for f in bm.faces if any(len(fe.link_faces) == 1 for fe in f.edges)]
            if stubs and len(stubs) < max(len(bm.faces) // 4, 16):
                bmesh.ops.delete(bm, geom=stubs, context="FACES")
                continue
        break

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Orient every closed contiguous manifold shell outward using exact signed volume
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    vis_o = set()
    for seed in bm.faces:
        if seed.index in vis_o:
            continue
        comp_o = []
        q_o = deque([seed])
        vis_o.add(seed.index)
        while q_o:
            cf = q_o.popleft()
            comp_o.append(cf)
            for ce in cf.edges:
                for nf in ce.link_faces:
                    if nf.index not in vis_o:
                        vis_o.add(nf.index)
                        q_o.append(nf)
        edges_o = {ce for cf in comp_o for ce in cf.edges}
        if edges_o and all(ce.is_manifold and ce.is_contiguous for ce in edges_o):
            sv = 0.0
            for cf in comp_o:
                vs_c = [v.co for v in cf.verts]
                for ii in range(1, len(vs_c) - 1):
                    sv += vs_c[0].dot(vs_c[ii].cross(vs_c[ii + 1])) / 6.0
            if sv < 0.0:
                bmesh.ops.reverse_faces(bm, faces=comp_o)
    bm.to_mesh(clean.data)
    bm.free()
    clean.data.update()

    # Re-ground & center Clean_Manifold unless --preserve-origin keeps modular alignment with Source_High
    if not preserve_origin:
        co = np.empty(len(clean.data.vertices) * 3, dtype=np.float64)
        clean.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        z_shift = float(co[:, 2].min())
        cx_shift = 0.5 * float(co[:, 0].min() + co[:, 0].max())
        cy_shift = 0.5 * float(co[:, 1].min() + co[:, 1].max())
        co[:, 0] -= cx_shift
        co[:, 1] -= cy_shift
        co[:, 2] -= z_shift
        clean.data.vertices.foreach_set("co", co.ravel().astype(np.float32))
        clean.data.update()
    clean.matrix_world = mathutils.Matrix.Identity(4)

    # Shift Source_High by the same tiny delta? No: Source_High is already grounded at Z=0,
    # and z_shift is < half voxel (~2-3mm). Keeping both grounded at Z=0 aligns them cleanly!
    return clean, solidify_info


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args(list(sys.argv))

    in_path = str(Path(args.input_model).resolve())
    out_blend = str(Path(args.out_blend).resolve())
    report_path = str(Path(args.report).resolve())
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_model(in_path)

    # Restore imported armatures to their neutral REST/bind pose before freezing geometry
    switched_rest = False
    for arm in bpy.data.objects:
        if arm.type == "ARMATURE" and getattr(arm, "data", None) is not None:
            if getattr(arm.data, "pose_position", "POSE") != "REST":
                arm.data.pose_position = "REST"
                switched_rest = True
    if switched_rest:
        bpy.context.view_layer.update()

    # Exclude armature bone custom-shape widget meshes & objects outside active view layer
    bone_shape_objs = {
        pb.custom_shape
        for arm in bpy.data.objects
        if arm.type == "ARMATURE" and arm.pose
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    vl_objs = set(bpy.context.view_layer.objects)
    meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_viewport and o in vl_objs and o not in bone_shape_objs
    ]
    if not meshes:
        raise RuntimeError(f"No visible mesh objects found in {in_path}")

    # Convert each mesh cleanly (strip shape keys, clear parent, apply modifiers)
    converted_meshes: list[bpy.types.Object] = []
    for o in meshes:
        if getattr(o.data, "shape_keys", None) is not None:
            o.shape_key_clear()
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        if o.modifiers:
            bpy.ops.object.convert(target="MESH")
        cur_active = bpy.context.view_layer.objects.active
        converted_meshes.append(cur_active if (cur_active and cur_active.type == "MESH") else o)
    meshes = converted_meshes

    # Delete all non-mesh objects, widget meshes, and leftover shape-key datablocks
    keep_mesh_set = set(meshes)
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o not in keep_mesh_set:
            bpy.data.objects.remove(o, do_unlink=True)
    for sk in list(bpy.data.shape_keys):
        if sk.users == 0:
            bpy.data.shape_keys.remove(sk)

    # Unify UV layer name across meshes before joining so UVs don't vanish
    for o in meshes:
        if getattr(o.data, "shape_keys", None) is not None:
            o.shape_key_clear()
        if o.data.uv_layers:
            o.data.uv_layers[0].name = "UVMap"
            o.data.uv_layers.active_index = 0
        apply_all_transforms(o)

    # Merge all visible meshes into Source_High
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    source_obj = bpy.context.view_layer.objects.active
    source_obj.name = "Source_High"
    source_obj.data.name = "Source_High_Mesh"
    if getattr(source_obj.data, "shape_keys", None) is not None:
        source_obj.shape_key_clear()

    raw_stats = mesh_stats(source_obj)

    # Delete floating debris (< 1.5% volume)
    debris_info = remove_floating_debris(source_obj, min_vol_ratio=args.debris_ratio)

    # Align orientation to -Y forward (skip auto-facing when --preserve-origin keeps modular alignment)
    if args.preserve_origin and args.facing == "auto":
        facing_info = {"rotated_z_deg": 0.0, "method": "preserve_origin_skipped"}
    else:
        facing_info = detect_and_align_facing(source_obj, args.asset_type, args.facing)

    # Scale and normalize pivot (bottom, center, or preserve_origin)
    target_h = args.height
    if target_h <= 0.0:
        target_h = 1.65 if is_humanoid_type(args.asset_type) else 0.0
    scale_factor, dims = center_and_ground(
        source_obj, target_height=target_h, pivot=args.pivot, preserve_origin=args.preserve_origin
    )
    final_height = float(dims[2])
    max_dim = float(np.max(dims))

    # Measure welded source quality read-only (never mutate Source_High normals/topology!)
    bm_chk = bmesh.new()
    bm_chk.from_mesh(source_obj.data)
    bmesh.ops.remove_doubles(bm_chk, verts=bm_chk.verts, dist=1e-6)
    welded_nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
    welded_tris = sum(max(len(f.verts) - 2, 1) for f in bm_chk.faces)
    merged_source_doubles = False
    bm_chk.free()

    # Stage 2 generic measurement & symmetry detection + humanoid limb analysis when applicable
    geo_info, sym_info = analyze_geometry_and_symmetry(source_obj, args.asset_type)
    limb_info = analyze_limbs(source_obj) if is_humanoid_type(args.asset_type) else {}

    # Compute aspect-aware adaptive voxel size that never fuses legs or bloats thin weapons/details
    sorted_dims = sorted(float(d) for d in dims)
    mid_dim = sorted_dims[1]
    base_voxel = max_dim * args.voxel_fraction
    if mid_dim < 0.45 * max_dim:
        base_voxel = min(base_voxel, max(mid_dim * 0.015, max_dim * 0.0015))
    if limb_info.get("legs_separated") and limb_info.get("min_leg_gap_m", 0.0) > 0.0:
        safe_voxel = max(limb_info["min_leg_gap_m"] * 0.30, max_dim * 0.0020)
        voxel_size = min(base_voxel, safe_voxel)
    else:
        voxel_size = base_voxel

    carve_bridge = bool(limb_info.get("thin_leg_bridge_detected", False))
    clean_obj, solidify_info = build_clean_manifold(
        source_obj,
        voxel_size=voxel_size,
        carve_leg_bridge=carve_bridge,
        height=final_height,
        min_leg_gap=float(limb_info.get("min_leg_gap_m", 0.0)),
        preserve_origin=args.preserve_origin,
        asset_type=args.asset_type,
    )

    # Re-verify limb separation on Clean_Manifold
    clean_limb_info = analyze_limbs(clean_obj) if is_humanoid_type(args.asset_type) else {}

    # Store metadata as custom properties on scene for downstream stages
    sc = bpy.context.scene
    sc["forge3d_asset_type"] = args.asset_type
    sc["forge3d_height"] = final_height
    sc["forge3d_source_welded_tris"] = welded_tris
    sc["forge3d_source_welded_nm_edges"] = welded_nm
    sc["forge3d_pivot_mode"] = args.pivot
    sc["forge3d_preserve_origin"] = bool(args.preserve_origin)
    sc["forge3d_symmetry_score"] = float(sym_info["symmetry_score"])
    sc["forge3d_is_symmetric"] = bool(sym_info["is_symmetric"])
    sc["forge3d_bbox_dims"] = json.dumps(geo_info["dimensions"])
    sc["forge3d_component_count"] = int(geo_info["component_count"])
    if clean_limb_info:
        sc["forge3d_neck_z"] = float(clean_limb_info["neck_z"])
        sc["forge3d_crotch_z"] = float(clean_limb_info["crotch_z"])
        sc["forge3d_armpit_z"] = float(clean_limb_info["armpit_z"])
        sc["forge3d_shoulder_z"] = float(clean_limb_info["shoulder_z"])
        sc["forge3d_min_leg_gap"] = float(clean_limb_info.get("min_leg_gap_m", 0.0))

    source_stats = mesh_stats(source_obj)
    clean_stats = mesh_stats(clean_obj)

    if clean_stats["non_manifold_edges"] != 0:
        raise RuntimeError(
            f"Clean_Manifold still has {clean_stats['non_manifold_edges']} non-manifold edges!"
        )

    # Pack textures into .blend so Stage 2 & Stage 3 always have Source_High textures
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[stage1] pack_all warning: {exc}")

    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    report = {
        "stage": "01_sanitize_ai_mesh",
        "input_model": in_path,
        "out_blend": out_blend,
        "asset_type": args.asset_type,
        "target_height_m": target_h,
        "scale_factor": round(float(scale_factor), 6),
        "voxel_size_m": round(float(voxel_size), 6),
        "debris": debris_info,
        "facing": facing_info,
        "source_welded_tris": welded_tris,
        "source_welded_non_manifold_edges": welded_nm,
        "merged_source_doubles": merged_source_doubles,
        "raw_stats": raw_stats,
        "source_high_stats": source_stats,
        "clean_manifold_stats": clean_stats,
        "geometry_analysis": geo_info,
        "symmetry": sym_info,
        "limb_analysis_source": limb_info,
        "limb_analysis_clean": clean_limb_info,
        "solidify": solidify_info,
        "carved_thin_leg_bridge": carve_bridge,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[stage1] OK in {report['elapsed_sec']}s | Source_High={source_stats['triangles']:,} tris | "
        f"Clean_Manifold={clean_stats['triangles']:,} tris (nm={clean_stats['non_manifold_edges']}) | "
        f"height={final_height:.3f}m | rotZ={facing_info['rotated_z_deg']}deg"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
