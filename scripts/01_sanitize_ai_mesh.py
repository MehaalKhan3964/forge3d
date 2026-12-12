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
        choices=["humanoid", "hero", "npc", "clothes", "creature", "prop"],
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


def remove_floating_debris(obj: bpy.types.Object, min_vol_ratio: float = 0.015) -> dict:
    """Delete floating debris islands (< min_vol_ratio of largest/total volume).

    Important: glTF meshes arrive with vertices split along UV/normal seams, so naive
    bmesh connectivity treats every UV island as separate! We group faces using
    spatially welded vertex coordinates (quantized to 1e-4 of max dimension) so
    UV seams stay connected while genuinely detached floating specks are deleted.
    """
    me = obj.data
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_verts == 0 or n_polys == 0:
        return {"components_before": 0, "components_removed": 0, "faces_removed": 0}

    co = np.empty(n_verts * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)
    extent = float(np.max(co.max(axis=0) - co.min(axis=0)))
    eps = max(extent * 1e-4, 1e-5)

    # Quantize vertex positions to weld UV/normal splits for connectivity
    q = np.rint(co / eps).astype(np.int64)
    # Build welded vertex id mapping
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_weld = int(inv.max()) + 1

    # Union-Find on welded vertices across polygons
    parent = np.arange(n_weld, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    # Build polygon -> first welded vertex list & union all verts in each poly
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

    # Compress roots and group faces by component
    comp_faces: dict[int, list[int]] = {}
    for fi in range(len(bm.faces)):
        root = find(int(face_rep[fi]))
        comp_faces.setdefault(root, []).append(fi)

    if len(comp_faces) <= 1:
        bm.free()
        return {"components_before": len(comp_faces), "components_removed": 0, "faces_removed": 0}

    # Estimate bounding-box volume & surface area per component
    comp_metrics: list[tuple[int, float, float, int]] = []
    for root, flist in comp_faces.items():
        v_idx = set()
        area = 0.0
        for fi in flist:
            f = bm.faces[fi]
            area += f.calc_area()
            for v in f.verts:
                v_idx.add(v.index)
        pts = co[list(v_idx)]
        dims = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-5)
        bbox_vol = float(dims[0] * dims[1] * dims[2])
        comp_metrics.append((root, bbox_vol, area, len(flist)))

    comp_metrics.sort(key=lambda x: (x[1], x[2]), reverse=True)
    main_vol = comp_metrics[0][1]
    main_area = comp_metrics[0][2]

    drop_roots = set()
    for root, vol, area, nf in comp_metrics[1:]:
        # Drop if BOTH bbox volume < min_vol_ratio * main AND surface area < min_vol_ratio * main
        if vol < main_vol * min_vol_ratio and area < main_area * min_vol_ratio:
            drop_roots.add(root)

    if not drop_roots:
        bm.free()
        return {"components_before": len(comp_faces), "components_removed": 0, "faces_removed": 0}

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
) -> dict:
    """Detect and solidify hollow/double-walled AI meshes using 2D Z-slice + 3D voxel flood-fill.

    Raw AI 3D meshes often have open bottoms or thin double-walled shells (4-10mm thick), which
    causes OpenVDB voxel_remesh to build an invisible interior cavity wall. That wastes ~50% of
    the mobile triangle budget on interior walls, causes pitch-black AO, and breaks outward-normal QA.
    If the filled solid volume exceeds the current mesh volume by >= 15%, replace `clean` with
    the exact single-walled solid outer hull!
    """
    bm_vol = bmesh.new()
    bm_vol.from_mesh(clean.data)
    bm_vol.normal_update()
    vol_before = float(abs(bm_vol.calc_volume(signed=True)))
    bm_vol.free()

    # Choose grid resolution small enough to preserve inner-leg gap after 1-voxel closing
    vs = max(voxel_size, 0.004)
    if min_leg_gap > 0.0:
        vs = min(vs, max(min_leg_gap * 0.25, 0.0035))

    n = len(clean.data.vertices)
    if n < 16:
        return {"solidified": False, "vol_before": round(vol_before, 5), "vol_after": round(vol_before, 5)}

    co = np.empty(n * 3, dtype=np.float64)
    clean.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    bmin = co.min(axis=0) - vs * 2.0
    bmax = co.max(axis=0) + vs * 2.0
    shape = np.ceil((bmax - bmin) / vs).astype(int) + 1
    # Guard RAM for giant props: cap max dimension at 360 voxels
    max_dim_vox = int(shape.max())
    if max_dim_vox > 360:
        vs = vs * (max_dim_vox / 360.0)
        bmin = co.min(axis=0) - vs * 2.0
        bmax = co.max(axis=0) + vs * 2.0
        shape = np.ceil((bmax - bmin) / vs).astype(int) + 1

    grid = np.zeros(shape, dtype=bool)
    idx = np.clip(np.rint((co - bmin) / vs).astype(int), 0, shape - 1)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    # Seal 1-voxel discretization gaps -> fill every horizontal Z-slice + 3D cavities -> erode back
    grid_d = ndimage.binary_dilation(grid, iterations=1)
    solid = np.empty_like(grid_d)
    for k in range(shape[2]):
        solid[:, :, k] = ndimage.binary_fill_holes(grid_d[:, :, k])
    solid = ndimage.binary_fill_holes(solid)
    solid = ndimage.binary_erosion(solid, iterations=1)

    solid_vol = float(solid.sum()) * (vs ** 3)
    if vol_before > 1e-6 and solid_vol < vol_before * 1.15:
        return {
            "solidified": False,
            "vol_before": round(vol_before, 5),
            "vol_solid_est": round(solid_vol, 5),
            "vol_after": round(vol_before, 5),
        }

    # Keep only significant solid components (>= 1% of largest solid component)
    lbl, n_c = ndimage.label(solid)
    if n_c > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        keep = sizes >= max(sizes.max() * 0.01, 50)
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
    clean.data.use_remesh_fix_poles = True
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

    # Voxel remesh for watertight manifoldness
    clean.data.remesh_voxel_size = float(voxel_size)
    clean.data.remesh_voxel_adaptivity = 0.0
    clean.data.use_remesh_fix_poles = True
    bpy.ops.object.voxel_remesh()

    # Detect & eliminate hollow double-walled AI cavities (guarantees 100% solid single outer hull!)
    solidify_info = solidify_hollow_shell(clean, voxel_size=voxel_size, min_leg_gap=min_leg_gap)

    # Post-voxel cleanup: weld, delete tiny specks, remove degenerate faces, ensure outward normals
    bm = bmesh.new()
    bm.from_mesh(clean.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)

    # Remove tiny disconnected voxel specks (< 1% of face count)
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
        min_keep = max(int(len(islands[0]) * 0.01), 16)
        drop_faces = [f for isl in islands[1:] if len(isl) < min_keep for f in isl]
        if drop_faces:
            bmesh.ops.delete(bm, geom=drop_faces, context="FACES")

    # Delete any loose edges/verts
    loose_e = [e for e in bm.edges if not e.link_faces]
    if loose_e:
        bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(clean.data)
    bm.free()
    clean.data.update()

    # Re-ground & center Clean_Manifold (voxel remesh can shift min Z by ~half a voxel)
    # Keep exact scale matching Source_High height so bake alignment stays sub-millimeter!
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

    # Remove non-mesh objects (cameras, lights, empties, armatures after baking visual mesh)
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_viewport]
    if not meshes:
        raise RuntimeError(f"No visible mesh objects found in {in_path}")

    # Convert each mesh cleanly (apply modifiers / parent transforms)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        # Convert evaluates modifiers if any exist
        if o.modifiers:
            bpy.ops.object.convert(target="MESH")
        o.select_set(False)

    # Delete all non-mesh objects
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)

    # Unify UV layer name across meshes before joining so UVs don't vanish
    for o in meshes:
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

    # Measure welded source quality (so Stage 2 knows if input is already clean low-poly)
    bm_chk = bmesh.new()
    bm_chk.from_mesh(source_obj.data)
    bmesh.ops.remove_doubles(bm_chk, verts=bm_chk.verts, dist=1e-5)
    welded_nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
    welded_tris = sum(max(len(f.verts) - 2, 1) for f in bm_chk.faces)
    bm_chk.free()

    # Limb separation analysis for humanoids
    limb_info = analyze_limbs(source_obj) if is_humanoid_type(args.asset_type) else {}

    # Compute adaptive voxel size that never fuses separated legs
    base_voxel = max_dim * args.voxel_fraction
    if limb_info.get("legs_separated") and limb_info.get("min_leg_gap_m", 0.0) > 0.0:
        safe_voxel = max(limb_info["min_leg_gap_m"] * 0.30, max_dim * 0.0025)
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
    if clean_limb_info:
        sc["forge3d_neck_z"] = float(clean_limb_info["neck_z"])
        sc["forge3d_crotch_z"] = float(clean_limb_info["crotch_z"])
        sc["forge3d_armpit_z"] = float(clean_limb_info["armpit_z"])
        sc["forge3d_shoulder_z"] = float(clean_limb_info["shoulder_z"])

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
        "raw_stats": raw_stats,
        "source_high_stats": source_stats,
        "clean_manifold_stats": clean_stats,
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
