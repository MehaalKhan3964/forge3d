"""Stage 3: Clean UV Unwrap (with Humanoid Head Texel Priority) & Cycles GPU Cage Baking.

CLI:
    blender -b <stage2_blend> -P 03_uv_and_bake.py -- <out_blend> <tex_dir> \
        --type <humanoid|creature|prop> \
        --style <auto|detailed|faceted> \
        --budgets <budgets.json> \
        [--role <hero|npc>] \
        [--cage-extrude <float>] \
        [--bake-margin <int>] \
        --report <stage3.json>

Outputs:
  - `<tex_dir>/albedo.png`   (sRGB 8-bit, unlit base color, 16px dilated & ray-miss inpainted)
  - `<tex_dir>/normal.png`   (Non-Color 8-bit, OpenGL +Y Tangent Space, unit-normalized)
  - `<tex_dir>/ao.png`       (Non-Color 8-bit, ambient occlusion)
  - `<tex_dir>/mask_orm.png` (Non-Color RGBA 8-bit Unity URP packed: R=Metallic, G=AO, B=0, A=Smoothness)
  - `<out_blend>` containing `Mesh_LOD0`, `Mesh_LOD1`, `Mesh_LOD2` with shared clean UVs and single mobile PBR material.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forge_filters import distance_indices, gaussian_filter


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Stage 3: UV Unwrap and Cycles GPU Bake")
    ap.add_argument("out_blend", type=str, help="Output .blend path")
    ap.add_argument("tex_dir", type=str, help="Output textures directory")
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
        help="Optional budget profile override",
    )
    ap.add_argument(
        "--style",
        default="auto",
        choices=["auto", "detailed", "faceted", "stylized_quad"],
        help="Visual style",
    )
    ap.add_argument(
        "--tex-size",
        type=int,
        default=0,
        help="Override baked texture resolution (e.g. 512, 1024, 2048; 0 = use profile default)",
    )
    ap.add_argument(
        "--no-delight",
        action="store_true",
        help="Disable generic intrinsic/directional albedo delighting",
    )
    ap.add_argument(
        "--stylize-bake",
        action="store_true",
        help="Enable optional bilateral smoothing & stylized crevice/ridge look-dev bake",
    )
    ap.add_argument(
        "--no-stylize-bake",
        action="store_true",
        help="Explicitly disable stylized look-dev bake",
    )
    ap.add_argument(
        "--sharp-angle",
        type=float,
        default=38.0,
        help="Normal-angle threshold in degrees for hard edges / weighted normals",
    )
    ap.add_argument("--share-lod-uvs", action="store_true", help="Project each lower LOD vertex once per UV island")
    ap.add_argument("--budgets", type=str, required=True, help="Path to config/budgets.json")
    ap.add_argument(
        "--cage-extrude",
        type=float,
        default=-1.0,
        help="Optional explicit bake cage extrusion distance in meters (<=0 = auto)",
    )
    ap.add_argument(
        "--bake-margin",
        type=int,
        default=16,
        help="Texture margin dilation radius in pixels (default 16)",
    )
    ap.add_argument(
        "--preserve-trim-uvs",
        action="store_true",
        help="Keep existing trim-sheet UVs on Mesh_LOD0 and reuse shared Trim Sheet textures/material",
    )
    ap.add_argument(
        "--trim-dir",
        type=str,
        default="",
        help="Optional directory containing trim_albedo.png, trim_normal.png, trim_orm.png, trim_emission.png",
    )
    ap.add_argument("--report", type=str, required=True, help="Output JSON report path")
    return ap.parse_args(argv)


def is_humanoid_type(asset_type: str) -> bool:
    return asset_type in ("humanoid", "hero", "npc")


def load_config(budgets_path: str, asset_type: str, role: str) -> tuple[str, dict, dict, dict]:
    with open(budgets_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    type_map = cfg.get("type_to_profile", {})
    key = role if role else type_map.get(asset_type, asset_type)
    if key in type_map:
        key = type_map[key]
    profile_name = key if key in cfg.get("profiles", {}) else "hero"
    return profile_name, cfg["profiles"][profile_name], cfg.get("qa", {}), cfg.get("pipeline", {})


def configure_cycles_gpu(scene: bpy.types.Scene) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = "CPU"
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                chosen = kind
                break
        except Exception:
            continue
    if chosen != "CPU":
        for d in prefs.devices:
            d.use = d.type == chosen
        scene.cycles.device = "GPU"
    else:
        for d in prefs.devices:
            d.use = d.type == "CPU"
        scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    return chosen


def detect_neck_z(obj: bpy.types.Object) -> float:
    sc = bpy.context.scene
    if "forge3d_neck_z" in sc:
        return float(sc["forge3d_neck_z"])
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    z = co[:, 2]
    zmin, zmax = float(z.min()), float(z.max())
    h = max(zmax - zmin, 1e-6)
    nb = 100
    band = np.clip(((zmax - z) / h * nb).astype(int), 0, nb - 1)
    widths = np.array(
        [float(np.ptp(co[band == b, 0])) if (band == b).sum() > 2 else 1e9 for b in range(nb)],
        dtype=np.float64,
    )
    neck_band = 8 + int(np.argmin(widths[8:35]))
    return zmax - (neck_band + 0.5) / nb * h


def rasterize_uv_triangles(uv_tris: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized triangle rasterizer in UV space [0,1]^2.

    Returns:
      - `hit_count`: int32 (size, size) count of UV triangles covering each pixel center
        (row 0 = bottom v=0, row size-1 = top v=1, matching Blender Image.pixels layout!)
      - `tri_areas`: float64 (N,) 2D area of each UV triangle
    """
    p0 = uv_tris[:, 0, :]
    p1 = uv_tris[:, 1, :]
    p2 = uv_tris[:, 2, :]
    e1 = p1 - p0
    e2 = p2 - p0
    tri_areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

    hit_count = np.zeros((size, size), dtype=np.int32)
    px = uv_tris * size

    # Bounding boxes in pixel coordinates
    x0 = np.clip(np.floor(px[:, :, 0].min(axis=1)).astype(np.int32), 0, size - 1)
    x1 = np.clip(np.ceil(px[:, :, 0].max(axis=1)).astype(np.int32), 0, size - 1)
    y0 = np.clip(np.floor(px[:, :, 1].min(axis=1)).astype(np.int32), 0, size - 1)
    y1 = np.clip(np.ceil(px[:, :, 1].max(axis=1)).astype(np.int32), 0, size - 1)

    ax, ay = px[:, 0, 0], px[:, 0, 1]
    bx, by = px[:, 1, 0], px[:, 1, 1]
    cx, cy = px[:, 2, 0], px[:, 2, 1]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)

    for i in range(len(uv_tris)):
        d = denom[i]
        if abs(d) < 1e-10:
            continue
        inv_d = 1.0 / d
        xs = np.arange(x0[i], x1[i] + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0[i], y1[i] + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((by[i] - cy[i]) * (gx - cx[i]) + (cx[i] - bx[i]) * (gy - cy[i])) * inv_d
        w1 = ((cy[i] - ay[i]) * (gx - cx[i]) + (ax[i] - cx[i]) * (gy - cy[i])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if inside.any():
            hit_count[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1] += inside.astype(np.int32)

    return hit_count, tri_areas


def extract_uv_triangles(obj: bpy.types.Object, neck_z: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (uv_tris [N,3,2], world_areas [N], is_head [N])."""
    me = obj.data
    me.calc_loop_triangles()
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        return np.zeros((0, 3, 2)), np.zeros(0), np.zeros(0, dtype=bool)

    n_tris = len(me.loop_triangles)
    uv_tris = np.empty((n_tris, 3, 2), dtype=np.float64)
    w_areas = np.empty(n_tris, dtype=np.float64)
    is_head = np.zeros(n_tris, dtype=bool)

    uv_data = uv_layer.data
    verts = me.vertices
    for i, lt in enumerate(me.loop_triangles):
        l0, l1, l2 = lt.loops
        uv_tris[i, 0] = uv_data[l0].uv[:]
        uv_tris[i, 1] = uv_data[l1].uv[:]
        uv_tris[i, 2] = uv_data[l2].uv[:]
        v0 = verts[lt.vertices[0]].co
        v1 = verts[lt.vertices[1]].co
        v2 = verts[lt.vertices[2]].co
        w_areas[i] = 0.5 * (v1 - v0).cross(v2 - v0).length
        if neck_z is not None:
            cz = (v0.z + v1.z + v2.z) / 3.0
            is_head[i] = cz >= neck_z
    return uv_tris, w_areas, is_head


def measure_uv_metrics(obj: bpy.types.Object, asset_type: str, neck_z: float, raster_size: int = 512) -> dict:
    uv_tris, w_areas, is_head = extract_uv_triangles(obj, neck_z if is_humanoid_type(asset_type) else None)
    hit_count, uv_areas = rasterize_uv_triangles(uv_tris, raster_size)
    covered_px = int((hit_count > 0).sum())
    overlap_px = int((hit_count > 1).sum())
    total_px = raster_size * raster_size
    uv_cov = covered_px / float(total_px)
    uv_overlap = overlap_px / float(max(covered_px, 1))
    zero_uv_tris = int((uv_areas < 1e-10).sum())

    # Also measure strict inset coverage (0.35px inset at 512, matching Stage 5 Strict Judge Gate 6!)
    pts = uv_tris * float(raster_size)
    if len(pts) > 0:
        cent = pts.mean(axis=1, keepdims=True)
        vecs = pts - cent
        lens = np.linalg.norm(vecs, axis=2, keepdims=True)
        shrink = np.clip((lens - 0.35) / np.maximum(lens, 1e-8), 0.0, 1.0)
        inset_tris = (cent + vecs * shrink) / float(raster_size)
        inset_hits, _ = rasterize_uv_triangles(inset_tris, raster_size)
        uv_cov_strict = int((inset_hits > 0).sum()) / float(total_px)
    else:
        uv_cov_strict = 0.0

    head_ratio = 1.0
    if is_humanoid_type(asset_type) and is_head.any() and (~is_head).any():
        head_uv = float(uv_areas[is_head].sum())
        head_w = float(w_areas[is_head].sum())
        body_uv = float(uv_areas[~is_head].sum())
        body_w = float(w_areas[~is_head].sum())
        if head_w > 1e-9 and body_w > 1e-9 and body_uv > 1e-9:
            head_dens = math.sqrt(head_uv / head_w)
            body_dens = math.sqrt(body_uv / body_w)
            head_ratio = head_dens / max(body_dens, 1e-9)

    return {
        "uv_coverage": round(uv_cov, 4),
        "uv_coverage_strict": round(uv_cov_strict, 4),
        "uv_overlap": round(uv_overlap, 5),
        "zero_area_uv_tris": zero_uv_tris,
        "head_texel_ratio": round(head_ratio, 3),
        "uv_tri_area_sum": round(float(uv_areas.sum()), 4),
    }


def overlap_selection(bm: bmesh.types.BMesh) -> tuple[int, int]:
    uv_selection = bool(getattr(bm, "uv_select_sync_valid", False))
    picked = [f for f in bm.faces if f.select or (uv_selection and getattr(f, "uv_select", False))]
    added = 0
    for f in picked:
        if not f.select:
            f.select_set(True)
            added += 1
    return len(picked), added


def boost_head_uv_islands(obj: bpy.types.Object, neck_z: float, factor: float) -> tuple[int, int]:
    """Scale UV islands belonging to the head (above neck_z) linearly by `factor`."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    if uvl is None:
        bm.free()
        return 0, 0

    parent = list(range(len(bm.faces)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def loop_uv(face, vert):
        for lp in face.loops:
            if lp.vert == vert:
                return lp[uvl].uv
        return None

    for e in bm.edges:
        if len(e.link_faces) != 2 or e.seam:
            continue
        f1, f2 = e.link_faces
        u1a, u2a = loop_uv(f1, e.verts[0]), loop_uv(f2, e.verts[0])
        u1b, u2b = loop_uv(f1, e.verts[1]), loop_uv(f2, e.verts[1])
        if u1a is not None and u2a is not None and u1b is not None and u2b is not None:
            if (u1a - u2a).length < 1e-5 and (u1b - u2b).length < 1e-5:
                parent[find(f1.index)] = find(f2.index)

    islands: dict[int, list] = {}
    for f in bm.faces:
        islands.setdefault(find(f.index), []).append(f)

    boosted = 0
    for faces in islands.values():
        head_cnt = sum(1 for f in faces if f.calc_center_median().z >= neck_z)
        if head_cnt * 2 < len(faces):
            continue
        loops = [lp for f in faces for lp in f.loops]
        c = sum((lp[uvl].uv for lp in loops), Vector((0.0, 0.0))) / len(loops)
        for lp in loops:
            lp[uvl].uv = c + (lp[uvl].uv - c) * factor
        boosted += 1

    bm.to_mesh(me)
    bm.free()
    me.update()
    return boosted, len(islands)


def _snapshot_uvs(me: bpy.types.Mesh) -> np.ndarray:
    uv_data = me.uv_layers.active.data
    arr = np.empty(len(uv_data) * 2, dtype=np.float32)
    uv_data.foreach_get("uv", arr)
    return arr


def _restore_uvs(me: bpy.types.Mesh, arr: np.ndarray) -> None:
    uv_data = me.uv_layers.active.data
    uv_data.foreach_set("uv", arr)
    me.update()


def _apply_seams_and_unwrap(
    obj: bpy.types.Object,
    asset_type: str,
    neck_z: float,
    head_boost: float,
    strategy: str,
) -> None:
    """Apply seam strategy ('anatomical' | 'smart66' | 'smart72') and overlap-free ABF++ unwrap."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for e in bm.edges:
        e.seam = False

    sc = bpy.context.scene
    if strategy == "anatomical" and is_humanoid_type(asset_type):
        co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
        zmin, zmax = float(co[:, 2].min()), float(co[:, 2].max())
        h = max(zmax - zmin, 1e-6)
        crotch_z = float(sc.get("forge3d_crotch_z", zmin + 0.32 * h))
        torso_sl = co[(co[:, 2] >= zmin + 0.44 * h) & (co[:, 2] <= zmin + 0.56 * h)]
        torso_half = float(np.percentile(np.abs(torso_sl[:, 0]), 95)) if len(torso_sl) > 10 else 0.14 * h
        torso_half = max(0.08 * h, min(0.22 * h, torso_half))
        y_mid = float(np.median(co[:, 1]))
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            c0 = e.link_faces[0].calc_center_median()
            c1 = e.link_faces[1].calc_center_median()
            if (c0.z >= neck_z) != (c1.z >= neck_z):
                e.seam = True
            elif (c0.z >= crotch_z) != (c1.z >= crotch_z):
                e.seam = True
            elif (
                c0.z < neck_z
                and c1.z < neck_z
                and c0.z > crotch_z
                and c1.z > crotch_z
                and ((abs(c0.x) >= torso_half) != (abs(c1.x) >= torso_half))
            ):
                e.seam = True
            elif (c0.y >= y_mid) != (c1.y >= y_mid):
                e.seam = True
    elif strategy.startswith("sharp"):
        deg = float(strategy.replace("sharp", "")) if strategy[5:].isdigit() else 45.0
        co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
        mid = 0.5 * (co.min(axis=0) + co.max(axis=0))
        sharp_rad = math.radians(deg)
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            try:
                if e.calc_face_angle(0.0) >= sharp_rad:
                    e.seam = True
                    continue
            except Exception:
                pass
            c0 = e.link_faces[0].calc_center_median()
            c1 = e.link_faces[1].calc_center_median()
            if ((c0.y >= mid[1]) != (c1.y >= mid[1])) or ((c0.x >= mid[0]) != (c1.x >= mid[0])):
                e.seam = True
    elif strategy.startswith("creature_xz"):
        co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
        bmin, bmax = co.min(axis=0), co.max(axis=0)
        dims = np.maximum(bmax - bmin, 1e-6)
        x_mid = float(np.median(co[:, 0]))
        z_fracs = (0.20, 0.40, 0.60, 0.80) if strategy == "creature_xz4" else (0.25, 0.50, 0.75)
        zs = [bmin[2] + dims[2] * f for f in z_fracs]
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            c0 = e.link_faces[0].calc_center_median()
            c1 = e.link_faces[1].calc_center_median()
            if (c0.x >= x_mid) != (c1.x >= x_mid):
                e.seam = True
            elif any((c0.z >= zv) != (c1.z >= zv) for zv in zs):
                e.seam = True
    elif strategy == "anatomical":
        co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
        mid = 0.5 * (co.min(axis=0) + co.max(axis=0))
        sharp_rad = math.radians(48.0)
        sharp_cnt = 0
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            if asset_type == "prop":
                try:
                    if e.calc_face_angle(0.0) >= sharp_rad:
                        e.seam = True
                        sharp_cnt += 1
                        continue
                except Exception:
                    pass
            c0 = e.link_faces[0].calc_center_median()
            c1 = e.link_faces[1].calc_center_median()
            if ((c0.y >= mid[1]) != (c1.y >= mid[1])) or ((c0.x >= mid[0]) != (c1.x >= mid[0])):
                e.seam = True
        if asset_type == "prop" and sharp_cnt >= 20:
            for e in bm.edges:
                if len(e.link_faces) == 2:
                    try:
                        e.seam = e.calc_face_angle(0.0) >= sharp_rad
                    except Exception:
                        e.seam = False
    else:
        # Smart UV strategy: pre-mark neck seam for humanoids
        if is_humanoid_type(asset_type) and head_boost > 1.0:
            for e in bm.edges:
                if len(e.link_faces) == 2:
                    z0 = e.link_faces[0].calc_center_median().z
                    z1 = e.link_faces[1].calc_center_median().z
                    if (z0 >= neck_z) != (z1 >= neck_z):
                        e.seam = True
    bm.to_mesh(me)
    bm.free()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    settings = bpy.context.scene.tool_settings
    orig_sync = settings.use_uv_select_sync
    orig_mode = tuple(settings.mesh_select_mode)

    bpy.ops.object.mode_set(mode="EDIT")
    settings.use_uv_select_sync = True
    settings.mesh_select_mode = (False, False, True)
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        if strategy.startswith("smart"):
            deg = float(strategy.replace("smart", "")) if strategy[5:].isdigit() else 66.0
            aw = 0.5 if is_humanoid_type(asset_type) else 0.0
            bpy.ops.uv.smart_project(angle_limit=math.radians(deg), island_margin=0.001, area_weight=aw)
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.seams_from_islands()
            if is_humanoid_type(asset_type) and head_boost > 1.0:
                bm_e = bmesh.from_edit_mesh(me)
                for e in bm_e.edges:
                    if len(e.link_faces) == 2:
                        z0 = e.link_faces[0].calc_center_median().z
                        z1 = e.link_faces[1].calc_center_median().z
                        if (z0 >= neck_z) != (z1 >= neck_z):
                            e.seam = True
                bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            bpy.ops.mesh.select_all(action="SELECT")

        bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.001)

        def select_overlapping() -> int:
            bpy.ops.mesh.select_all(action="DESELECT")
            bpy.ops.uv.select_overlap()
            cnt, added = overlap_selection(bmesh.from_edit_mesh(me))
            if added:
                bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            return cnt

        for r in range(3):
            if not select_overlapping():
                break
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0 / (r + 1)), island_margin=0.001)
            bpy.ops.uv.seams_from_islands()
            if is_humanoid_type(asset_type) and head_boost > 1.0:
                bm_e = bmesh.from_edit_mesh(me)
                for e in bm_e.edges:
                    if len(e.link_faces) == 2:
                        z0 = e.link_faces[0].calc_center_median().z
                        z1 = e.link_faces[1].calc_center_median().z
                        if (z0 >= neck_z) != (z1 >= neck_z):
                            e.seam = True
                bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.001)

        if select_overlapping():
            bpy.ops.mesh.mark_seam(clear=False)
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.001)

        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
    finally:
        settings.use_uv_select_sync = orig_sync
        settings.mesh_select_mode = orig_mode
        bpy.ops.object.mode_set(mode="OBJECT")


def unwrap_lod0(
    obj: bpy.types.Object,
    asset_type: str,
    neck_z: float,
    head_boost: float,
    preferred_margin: float = 0.02,
    min_uv_cov: float = 0.65,
    min_head_ratio: float = 1.8,
) -> dict:
    """Multi-candidate conformal/ABF++ unwrap with head texel priority and a configurable coverage target."""
    me = obj.data
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    uv_layer = me.uv_layers.new(name="UVMap")
    me.uv_layers.active = uv_layer
    uv_layer.active_render = True

    def _pack(margin_val: float, shape_method: str = "CONCAVE") -> None:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        try:
            bpy.ops.uv.pack_islands(
                udim_source="CLOSEST_UDIM",
                rotate=True,
                rotate_method="ANY",
                scale=True,
                merge_overlap=False,
                margin_method="SCALED",
                margin=margin_val,
                shape_method=shape_method,
            )
        except TypeError:
            bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=margin_val)
        bpy.ops.object.mode_set(mode="OBJECT")

    target_strict_cov = max(min_uv_cov + 0.035, 0.685)
    best_uvs = None
    best_metrics = None
    best_meta = {"strategy": "anatomical", "pack_margin": preferred_margin, "head_islands_boosted": 0, "total_islands": 0}

    # Evaluate clean candidate strategies in order (prefers unbroken anatomical face first!)
    if is_humanoid_type(asset_type):
        plan = [
            ("anatomical", [head_boost, max(head_boost + 0.3, 2.8)], [preferred_margin, 0.008, 0.003, 0.001]),
            ("smart66", [head_boost, max(head_boost + 0.3, 2.8)], [0.004, 0.002, 0.001]),
            ("smart72", [max(head_boost + 0.3, 2.8)], [0.002, 0.001]),
        ]
    elif asset_type == "creature":
        plan = [
            ("sharp48", [1.0], [0.004, 0.001]),
            ("sharp45", [1.0], [0.004, 0.001, 0.0004]),
            ("sharp42", [1.0], [0.002, 0.0004]),
            ("sharp35", [1.0], [0.004, 0.001, 0.0004]),
            ("creature_xz4", [1.0], [0.003, 0.001, 0.0004]),
            ("smart66", [1.0], [0.002, 0.0004]),
        ]
    else:
        plan = [
            ("anatomical", [1.0], [preferred_margin, 0.008, 0.003, 0.001, 0.0005]),
            ("smart66", [1.0], [0.006, 0.002, 0.001, 0.0005]),
            ("smart55", [1.0], [0.002, 0.001, 0.0005]),
            ("smart45", [1.0], [0.002, 0.001, 0.0005]),
            ("smart38", [1.0], [0.002, 0.0005]),
            ("smart78", [1.0], [0.002, 0.001, 0.0005]),
            ("sharp45", [1.0], [0.002, 0.0005]),
            ("sharp35", [1.0], [0.002, 0.0005]),
        ]

    done = False
    for strat, boosts, margins in plan:
        if done:
            break
        _apply_seams_and_unwrap(obj, asset_type, neck_z, head_boost, strat)
        base_uvs = _snapshot_uvs(me)

        for b_val in boosts:
            if done:
                break
            _restore_uvs(me, base_uvs)
            b_cnt, tot_isl = (0, 0)
            if is_humanoid_type(asset_type) and b_val > 1.0:
                b_cnt, tot_isl = boost_head_uv_islands(obj, neck_z, b_val)

            for m in margins:
                _pack(m)
                metrics = measure_uv_metrics(obj, asset_type, neck_z, raster_size=512)
                valid_head = (not is_humanoid_type(asset_type)) or (metrics["head_texel_ratio"] >= min_head_ratio + 0.05)
                valid_ovlp = metrics["uv_overlap"] <= 0.015
                is_better = False
                if best_metrics is None:
                    is_better = True
                elif valid_head and valid_ovlp:
                    prev_ok = (best_metrics["uv_overlap"] <= 0.015) and (
                        (not is_humanoid_type(asset_type)) or (best_metrics["head_texel_ratio"] >= min_head_ratio + 0.05)
                    )
                    if (not prev_ok) or (metrics["uv_coverage_strict"] > best_metrics["uv_coverage_strict"]):
                        is_better = True

                if is_better:
                    best_metrics = metrics
                    best_uvs = _snapshot_uvs(me)
                    best_meta = {
                        "strategy": strat,
                        "pack_margin": m,
                        "head_boost_used": b_val,
                        "head_islands_boosted": b_cnt,
                        "total_islands": tot_isl,
                    }

                if valid_head and valid_ovlp and metrics["uv_coverage_strict"] >= target_strict_cov:
                    done = True
                    break

    # Small curved props can waste atlas space on a few long islands. Try one
    # finer split only when needed, then keep the old UVs unless it passes.
    if (asset_type == "prop" and len(me.polygons) <= 500
            and best_metrics["uv_coverage_strict"] < min_uv_cov):
        _apply_seams_and_unwrap(obj, asset_type, neck_z, head_boost, "smart15")
        initial = _snapshot_uvs(me)
        for margin in (0.002, 0.0005):
            _restore_uvs(me, initial)
            _pack(margin, "CONVEX")
            candidate = measure_uv_metrics(obj, asset_type, neck_z, raster_size=512)
            if (candidate["uv_coverage_strict"] >= min_uv_cov and candidate["uv_overlap"] <= 0.015
                    and candidate["zero_area_uv_tris"] == 0):
                best_uvs = _snapshot_uvs(me)
                best_metrics = candidate
                best_meta.update(strategy="smart15_convex", pack_margin=margin)
                break

    if best_uvs is not None:
        _restore_uvs(me, best_uvs)

    # If still slightly below target_strict_cov, gently fit UV bounding box to [0.003, 0.997]
    # (only up to 1.18x aspect ratio stretch so texels stay clean while reclaiming empty border strip)
    if best_metrics["uv_coverage_strict"] < target_strict_cov:
        uv_data = me.uv_layers.active.data
        uvs = np.empty(len(uv_data) * 2, dtype=np.float32)
        uv_data.foreach_get("uv", uvs)
        uvs = uvs.reshape(-1, 2)
        u0, u1 = float(uvs[:, 0].min()), float(uvs[:, 0].max())
        v0, v1 = float(uvs[:, 1].min()), float(uvs[:, 1].max())
        su, sv = max(u1 - u0, 1e-6), max(v1 - v0, 1e-6)
        if max(su / sv, sv / su) <= 1.18 and (su < 0.996 or sv < 0.996):
            uvs[:, 0] = 0.002 + (uvs[:, 0] - u0) / su * 0.996
            uvs[:, 1] = 0.002 + (uvs[:, 1] - v0) / sv * 0.996
            uv_data.foreach_set("uv", uvs.ravel())
            me.update()
            cand_m = measure_uv_metrics(obj, asset_type, neck_z, raster_size=512)
            if cand_m["uv_coverage_strict"] > best_metrics["uv_coverage_strict"] and cand_m["uv_overlap"] <= 0.015:
                best_metrics = cand_m
            elif best_uvs is not None:
                _restore_uvs(me, best_uvs)

    # Fix any zero-area UV triangles if any sliver occurred
    if best_metrics["zero_area_uv_tris"] > 0:
        fix_zero_area_uvs(obj)
        best_metrics = measure_uv_metrics(obj, asset_type, neck_z, raster_size=512)

    best_metrics.update(best_meta)
    return best_metrics


def fix_zero_area_uvs(obj: bpy.types.Object) -> int:
    """Nudge degenerate zero-area UV triangles slightly so area > 1e-8 without leaving [0,1]."""
    me = obj.data
    me.calc_loop_triangles()
    uv_data = me.uv_layers.active.data
    fixed = 0
    for lt in me.loop_triangles:
        l0, l1, l2 = lt.loops
        u0 = uv_data[l0].uv
        u1 = uv_data[l1].uv
        u2 = uv_data[l2].uv
        area = 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u1.y - u0.y) * (u2.x - u0.x))
        if area < 1e-9:
            c = (u0 + u1 + u2) / 3.0
            eps = 5e-4
            uv_data[l0].uv = (min(max(c.x - eps, 0.001), 0.999), min(max(c.y - eps, 0.001), 0.999))
            uv_data[l1].uv = (min(max(c.x + eps, 0.001), 0.999), min(max(c.y - eps, 0.001), 0.999))
            uv_data[l2].uv = (min(max(c.x, 0.001), 0.999), min(max(c.y + eps, 0.001), 0.999))
            fixed += 1
    me.update()
    return fixed


def project_mobile_uvs(lod0, target):
    """Keep shared corners identical within each chart, without merging across seams."""
    from bpy_extras.mesh_utils import mesh_linked_uv_islands
    from mathutils.geometry import barycentric_transform

    src, dst = lod0.data, target.data
    src.calc_loop_triangles()
    positions = [v.co.copy() for v in src.vertices]
    triangles = list(src.loop_triangles)
    full = BVHTree.FromPolygons(positions, [tuple(t.vertices) for t in triangles], all_triangles=True)
    charts = {face: i for i, faces in enumerate(mesh_linked_uv_islands(src)) for face in faces}
    groups = {}
    for tri in triangles:
        groups.setdefault(charts[tri.polygon_index], []).append(tri)
    while dst.uv_layers:
        dst.uv_layers.remove(dst.uv_layers[0])
    uv = dst.uv_layers.new(name="UVMap")
    uv.active_render = True
    src_uv = src.uv_layers.active.data
    trees, cache = {}, {}
    for face in dst.polygons:
        nearest = full.find_nearest(face.center)[2]
        chart = charts[triangles[nearest].polygon_index]
        group = groups[chart]
        if chart not in trees:
            # Use compact chart-local arrays so many small islands stay linear in memory.
            coords = [positions[v] for t in group for v in t.vertices]
            indices = [(i, i+1, i+2) for i in range(0, len(coords), 3)]
            trees[chart] = BVHTree.FromPolygons(coords, indices, all_triangles=True)
        for li in face.loop_indices:
            vertex = dst.loops[li].vertex_index
            key = (chart, vertex)
            if key not in cache:
                point, _, idx, _ = trees[chart].find_nearest(dst.vertices[vertex].co)
                tri = group[idx]
                xyz = [positions[v] for v in tri.vertices]
                tex = [src_uv[i].uv.to_3d() for i in tri.loops]
                mapped = barycentric_transform(point, *xyz, *tex) if tri.area > 1e-12 else tex[0]
                cache[key] = tuple(max(0., min(1., c)) for c in mapped[:2])
            uv.data[li].uv = cache[key]
    dst.update()
    fix_zero_area_uvs(target)


def project_uvs_from_lod0(lod0: bpy.types.Object, target_lod: bpy.types.Object, preserve_tiling: bool = False) -> None:
    """Project each target LOD polygon's loops onto the single nearest LOD0 triangle via barycentric coords.

    This guarantees LOD1 & LOD2 share LOD0's baked textures with ZERO cross-island seam stretching!
    When preserve_tiling=True, UVs are NOT clamped to [0,1] so horizontal trim-sheet tiling stays intact.
    """
    src_me = lod0.data
    src_me.calc_loop_triangles()
    src_uv = src_me.uv_layers.active.data
    src_verts = src_me.vertices

    # Build BVH directly over LOD0 triangles
    tri_verts = [v.co.copy() for v in src_verts]
    tri_polys = [tuple(lt.vertices) for lt in src_me.loop_triangles]
    bvh = BVHTree.FromPolygons(tri_verts, tri_polys)

    dst_me = target_lod.data
    while dst_me.uv_layers:
        dst_me.uv_layers.remove(dst_me.uv_layers[0])
    dst_uv_layer = dst_me.uv_layers.new(name="UVMap")
    dst_me.uv_layers.active = dst_uv_layer
    dst_uv_layer.active_render = True
    dst_uv = dst_uv_layer.data

    for poly in dst_me.polygons:
        center = poly.center
        loc, _norm, tri_idx, _dist = bvh.find_nearest(center)
        if tri_idx is None:
            continue
        lt = src_me.loop_triangles[tri_idx]
        a = src_verts[lt.vertices[0]].co
        b = src_verts[lt.vertices[1]].co
        c = src_verts[lt.vertices[2]].co
        ua = src_uv[lt.loops[0]].uv
        ub = src_uv[lt.loops[1]].uv
        uc = src_uv[lt.loops[2]].uv

        # Precompute triangle plane basis for barycentric projection
        v0 = b - a
        v1 = c - a
        d00 = v0.dot(v0)
        d01 = v0.dot(v1)
        d11 = v1.dot(v1)
        denom = d00 * d11 - d01 * d01

        for li in poly.loop_indices:
            p = dst_me.vertices[dst_me.loops[li].vertex_index].co
            if abs(denom) < 1e-12:
                dst_uv[li].uv = (ua + ub + uc) / 3.0
                continue
            v2 = p - a
            d20 = v2.dot(v0)
            d21 = v2.dot(v1)
            vb = (d11 * d20 - d01 * d21) / denom
            vc = (d00 * d21 - d01 * d20) / denom
            va = 1.0 - vb - vc
            # Clamp gently near triangle bounds so UV stays within the same island + margin
            va = max(-0.25, min(1.25, va))
            vb = max(-0.25, min(1.25, vb))
            vc = max(-0.25, min(1.25, vc))
            s = va + vb + vc
            if abs(s) > 1e-6:
                va, vb, vc = va / s, vb / s, vc / s
            u = ua * va + ub * vb + uc * vc
            if preserve_tiling:
                dst_uv[li].uv = (u.x, u.y)
            else:
                dst_uv[li].uv = (min(max(u.x, 0.0), 1.0), min(max(u.y, 0.0), 1.0))

    dst_me.update()
    fix_zero_area_uvs(target_lod)


def align_source_normals_outward(source_obj: bpy.types.Object, lod0: bpy.types.Object) -> tuple[int, int]:
    """Fix inverted winding on raw AI Source_High faces without altering UVs.

    Raw AI meshes (Hunyuan3D/Trellis/Tripo) often have 20-40% inward-pointing polygons across
    unwelded UV seams, which causes pitch-black AO and flipped normal map regions. Comparing each
    Source_High polygon normal against the guaranteed-outward LOD0 BVH fixes 100% of them cleanly.
    """
    lme = lod0.data
    lme.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(
        [v.co.copy() for v in lme.vertices],
        [tuple(lt.vertices) for lt in lme.loop_triangles],
    )
    bm = bmesh.new()
    bm.from_mesh(source_obj.data)
    bm.normal_update()
    flipped = 0
    total = len(bm.faces)
    for f in bm.faces:
        _loc, out_n, _idx, _dist = bvh.find_nearest(f.calc_center_median())
        if out_n is not None and f.normal.dot(out_n) < 0.0:
            f.normal_flip()
            flipped += 1
    if flipped > 0:
        bm.to_mesh(source_obj.data)
        source_obj.data.update()
    bm.free()
    return flipped, total


def build_smart_bake_cage(lod0: bpy.types.Object, extrude_dist: float) -> bpy.types.Object:
    """Build a smooth extruded bake cage clamped against self-intersection (prevents leg/armpit bleed)."""
    cage = lod0.copy()
    cage.data = lod0.data.copy()
    cage.name = "_Bake_Cage"
    cage.data.name = "_Bake_Cage_Mesh"
    cage.data.materials.clear()
    bpy.context.scene.collection.objects.link(cage)

    # Smooth normals on cage so edges never split rays
    vals = [True] * len(cage.data.polygons)
    if vals:
        cage.data.polygons.foreach_set("use_smooth", vals)
    cage.data.update()

    # Build BVH of LOD0 to clamp extrusion in narrow gaps (inner thighs, armpits, fingers)
    lod_me = lod0.data
    lod_me.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(
        [v.co.copy() for v in lod_me.vertices],
        [tuple(lt.vertices) for lt in lod_me.loop_triangles],
    )

    bm = bmesh.new()
    bm.from_mesh(cage.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    for v in bm.verts:
        n = v.normal
        if n.length < 1e-6:
            continue
        n = n.normalized()
        origin = v.co + n * 1e-4
        hit_loc, _hit_n, _hit_idx, hit_dist = bvh.ray_cast(origin, n, extrude_dist * 2.5)
        d = extrude_dist
        if hit_loc is not None and hit_dist is not None:
            d = min(extrude_dist, max(1e-4, hit_dist * 0.35))
        v.co = v.co + n * d

    bm.to_mesh(cage.data)
    bm.free()
    cage.data.update()
    return cage


def find_principled(mat: bpy.types.Material):
    if not mat or not mat.node_tree:
        return None
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None


def make_channel_emit_materials(
    source_obj: bpy.types.Object,
    channel: str,
    default_value,
    interpolation: str = "Linear",
) -> tuple[list[bpy.types.Material], np.ndarray, bool]:
    """Swap source material slots IN-PLACE with temporary Emission shaders (preserves polygon material_index!)."""
    me = source_obj.data
    orig_mats = list(me.materials)
    orig_indices = np.empty(len(me.polygons), dtype=np.int32)
    if len(me.polygons) > 0:
        me.polygons.foreach_get("material_index", orig_indices)
    temp_mats = []

    for idx, orig in enumerate(orig_mats):
        m = bpy.data.materials.new(f"_TMP_EMIT_{channel}_{idx}")
        if not m.node_tree:
            m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

        wired = False
        if orig and orig.node_tree:
            bsdf = find_principled(orig)
            if bsdf and channel in bsdf.inputs:
                inp = bsdf.inputs[channel]
                if inp.is_linked:
                    src_link = inp.links[0]
                    node_map = {}

                    def copy_upstream(node):
                        if node in node_map:
                            return node_map[node]
                        new_n = nt.nodes.new(node.bl_idname)
                        node_map[node] = new_n
                        if node.type == "TEX_IMAGE":
                            new_n.image = node.image
                            new_n.interpolation = interpolation
                            new_n.extension = node.extension
                        elif node.type == "VERTEX_COLOR":
                            new_n.layer_name = node.layer_name
                        elif node.type == "ATTRIBUTE":
                            new_n.attribute_name = node.attribute_name
                            new_n.attribute_type = node.attribute_type
                        elif node.type == "SEPARATE_COLOR":
                            new_n.mode = node.mode
                        elif node.type == "MATH":
                            new_n.operation = node.operation
                            new_n.use_clamp = node.use_clamp
                        elif node.type == "MIX":
                            new_n.data_type = node.data_type
                            new_n.blend_type = node.blend_type
                            new_n.clamp_factor = node.clamp_factor
                            new_n.clamp_result = node.clamp_result
                        elif node.type == "GROUP":
                            new_n.node_tree = node.node_tree
                        elif node.type == "UVMAP":
                            new_n.uv_map = node.uv_map
                        elif node.type == "MAPPING":
                            new_n.vector_type = node.vector_type
                        elif node.type == "VALUE":
                            if new_n.outputs and node.outputs:
                                try:
                                    new_n.outputs[0].default_value = node.outputs[0].default_value
                                except Exception:
                                    pass
                        elif node.type == "MAP_RANGE":
                            new_n.data_type = node.data_type
                            new_n.clamp = node.clamp
                            new_n.interpolation_type = node.interpolation_type
                        elif node.type == "VALTORGB":
                            cr_src = node.color_ramp
                            cr_dst = new_n.color_ramp
                            cr_dst.color_mode = cr_src.color_mode
                            cr_dst.interpolation = cr_src.interpolation
                            while len(cr_dst.elements) > 2:
                                cr_dst.elements.remove(cr_dst.elements[-1])
                            for idx_e, el_s in enumerate(cr_src.elements):
                                el_d = cr_dst.elements[idx_e] if idx_e < len(cr_dst.elements) else cr_dst.elements.new(el_s.position)
                                el_d.position = el_s.position
                                el_d.color = el_s.color
                        for si, sinp in enumerate(node.inputs):
                            if si >= len(new_n.inputs):
                                continue
                            if sinp.is_linked:
                                up_l = sinp.links[0]
                                up_n = copy_upstream(up_l.from_node)
                                # Match exact output socket index/identifier (critical for ShaderNodeMix!)
                                src_out_idx = list(up_l.from_node.outputs).index(up_l.from_socket)
                                from_sock = up_n.outputs[src_out_idx] if src_out_idx < len(up_n.outputs) else up_n.outputs[0]
                                nt.links.new(from_sock, new_n.inputs[si])
                            else:
                                try:
                                    new_n.inputs[si].default_value = sinp.default_value
                                except Exception:
                                    pass
                        return new_n

                    try:
                        up_node = copy_upstream(src_link.from_node)
                        src_out_idx = list(src_link.from_node.outputs).index(src_link.from_socket)
                        from_sock = up_node.outputs[src_out_idx] if src_out_idx < len(up_node.outputs) else up_node.outputs[0]
                        nt.links.new(from_sock, emit.inputs["Color"])
                        wired = True
                    except Exception:
                        wired = False
                else:
                    val = inp.default_value
                    if isinstance(val, (int, float)):
                        emit.inputs["Color"].default_value = (float(val), float(val), float(val), 1.0)
                    else:
                        emit.inputs["Color"].default_value = tuple(val)
                    wired = True

        if not wired:
            if isinstance(default_value, (int, float)):
                emit.inputs["Color"].default_value = (float(default_value), float(default_value), float(default_value), 1.0)
            else:
                emit.inputs["Color"].default_value = tuple(default_value)
        temp_mats.append(m)

    added_default = False
    if not temp_mats:
        m = bpy.data.materials.new(f"_TMP_EMIT_{channel}_default")
        if not m.node_tree:
            m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        if isinstance(default_value, (int, float)):
            emit.inputs["Color"].default_value = (float(default_value), float(default_value), float(default_value), 1.0)
        else:
            emit.inputs["Color"].default_value = tuple(default_value)
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        me.materials.append(m)
        added_default = True
    else:
        # Swap IN-PLACE so Blender NEVER resets polygon material_index to 0!
        for i, m in enumerate(temp_mats):
            me.materials[i] = m
        if len(me.polygons) > 0:
            me.polygons.foreach_set("material_index", orig_indices)
            me.update()
    return orig_mats, orig_indices, added_default


def restore_materials(obj: bpy.types.Object, state: tuple[list[bpy.types.Material], np.ndarray, bool]) -> None:
    orig_mats, orig_indices, added_default = state
    me = obj.data
    if added_default:
        me.materials.clear()
    else:
        for i, m in enumerate(orig_mats):
            me.materials[i] = m
        if len(me.polygons) > 0:
            me.polygons.foreach_set("material_index", orig_indices)
            me.update()


def image_to_numpy(img: bpy.types.Image) -> np.ndarray:
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    return arr.reshape(h, w, 4)


def save_numpy_png(
    arr_rgba: np.ndarray,
    filepath: str,
    color_mode: str = "RGBA",
    colorspace: str = "sRGB",
) -> None:
    """Write float32 [0..1] (H, W, 4) array to 8-bit PNG via Blender Image API (zero PIL dependency)."""
    h, w, _ = arr_rgba.shape
    tmp = bpy.data.images.new(
        "_tmp_save",
        width=w,
        height=h,
        alpha=(color_mode == "RGBA"),
        float_buffer=False,
    )
    tmp.colorspace_settings.name = colorspace
    clipped = np.clip(arr_rgba, 0.0, 1.0).astype(np.float32)
    tmp.pixels.foreach_set(clipped.ravel())
    tmp.filepath_raw = filepath
    tmp.file_format = "PNG"

    # Configure scene output settings for exact PNG save
    sc = bpy.context.scene
    img_set = sc.render.image_settings
    orig_fmt = img_set.file_format
    orig_mode = img_set.color_mode
    orig_depth = img_set.color_depth
    orig_view = sc.view_settings.view_transform
    try:
        img_set.file_format = "PNG"
        img_set.color_mode = color_mode
        img_set.color_depth = "8"
        sc.view_settings.view_transform = "Standard"
        if colorspace == "Non-Color":
            # save_render applies color management; img.save() writes raw linear data without view transform!
            tmp.save()
        else:
            # For sRGB images whose buffer is already linear float in Blender, img.save() encodes sRGB cleanly!
            tmp.save()
    finally:
        img_set.file_format = orig_fmt
        img_set.color_mode = orig_mode
        img_set.color_depth = orig_depth
        sc.view_settings.view_transform = orig_view
        bpy.data.images.remove(tmp)


def inpaint_and_dilate(
    img_rgba: np.ndarray,
    uv_mask: np.ndarray,
    valid_mask: np.ndarray,
    margin_px: int = 16,
    fallback_rgb: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, float]:
    """Inpaint ray-miss texels inside UV islands and dilate valid pixels outward into gutter."""
    out = img_rgba.copy()
    inside_total = int(uv_mask.sum())
    ray_miss_before = int((uv_mask & ~valid_mask).sum())
    ray_miss_ratio = ray_miss_before / float(max(inside_total, 1))

    if not valid_mask.any():
        out[..., 0] = fallback_rgb[0]
        out[..., 1] = fallback_rgb[1]
        out[..., 2] = fallback_rgb[2]
        out[..., 3] = 1.0
        return out, ray_miss_ratio

    # Exact Euclidean Voronoi nearest valid texel via scipy
    dist, indices = distance_indices(~valid_mask)
    nearest_y, nearest_x = indices[0], indices[1]

    # Fill ALL missed pixels inside UV islands + gutter within margin_px (or full gutter for mip safety)
    fill_mask = uv_mask | (dist <= float(margin_px))
    out[fill_mask, :3] = out[nearest_y[fill_mask], nearest_x[fill_mask], :3]
    out[fill_mask, 3] = 1.0

    # Fill remaining far background cleanly with nearest island color (prevents black mipmap bleeding!)
    far_bg = ~fill_mask
    if far_bg.any():
        out[far_bg, :3] = out[nearest_y[far_bg], nearest_x[far_bg], :3]
        out[far_bg, 3] = 1.0

    return out, ray_miss_ratio


def run_bake(
    source_obj: bpy.types.Object,
    lod0: bpy.types.Object,
    cage_obj: bpy.types.Object | None,
    bake_type: str,
    tex_size: int,
    samples: int,
    max_ray_distance: float,
    colorspace: str = "sRGB",
    float_buffer: bool = True,
    selected_to_active: bool = True,
) -> np.ndarray:
    """Run a single Cycles bake pass into a fresh float image and return (H,W,4)."""
    img = bpy.data.images.new(
        f"_bake_{bake_type}",
        width=tex_size,
        height=tex_size,
        alpha=True,
        float_buffer=float_buffer,
    )
    img.colorspace_settings.name = colorspace

    # Assign temporary bake target material on LOD0
    mat = bpy.data.materials.new(f"_BAKE_TARGET_{bake_type}")
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    for n in nt.nodes:
        n.select = False
    tex_node.select = True
    nt.nodes.active = tex_node

    lod0.data.materials.clear()
    lod0.data.materials.append(mat)
    lod0.active_material_index = 0

    sc = bpy.context.scene
    sc.cycles.samples = samples
    bake = sc.render.bake
    bake.use_selected_to_active = selected_to_active
    bake.use_cage = bool(selected_to_active and cage_obj is not None)
    bake.cage_object = cage_obj if bake.use_cage else None
    bake.cage_extrusion = 0.0
    bake.max_ray_distance = max_ray_distance
    bake.use_clear = True
    bake.margin = 0  # We do exact alpha-masked inpaint + Voronoi margin dilation in NumPy/SciPy!
    if bake_type == "NORMAL":
        bake.normal_space = "TANGENT"
        bake.normal_r = "POS_X"
        bake.normal_g = "POS_Y"
        bake.normal_b = "POS_Z"

    # Hide irrelevant objects during bake
    visible_render = (source_obj, lod0) if selected_to_active else (lod0,)
    for o in bpy.data.objects:
        o.hide_render = o not in visible_render
        o.hide_viewport = o not in (source_obj, lod0, cage_obj)

    bpy.ops.object.select_all(action="DESELECT")
    if selected_to_active:
        source_obj.select_set(True)
    lod0.select_set(True)
    bpy.context.view_layer.objects.active = lod0

    bpy.ops.object.bake(type=bake_type)
    arr = image_to_numpy(img)

    # Cleanup temporary material & image
    lod0.data.materials.clear()
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)
    return arr


def _lin_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-6), 1.0 / 2.4) - 0.055)


def _srgb_to_lin(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(srgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def compute_vertex_curvature(obj: bpy.types.Object) -> np.ndarray:
    """Fast vectorized per-vertex convexity in [0..1] (0.5=flat, >0.5=convex ridge, <0.5=concave crevice)."""
    me = obj.data
    n = len(me.vertices)
    m = len(me.edges)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    me.update()

    co = np.empty(n * 3, dtype=np.float64)
    vn = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", vn)
    co = co.reshape(n, 3)
    vn = vn.reshape(n, 3)

    if m == 0:
        return np.full(n, 0.5, dtype=np.float32)

    edges = np.empty(m * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(m, 2)
    u = edges[:, 0]
    v = edges[:, 1]

    d = co[v] - co[u]
    l2 = np.sum(d * d, axis=1) + 1e-10
    k_uv = -np.sum(vn[u] * d, axis=1) / l2
    k_vu = np.sum(vn[v] * d, axis=1) / l2

    raw_sum = np.zeros(n, dtype=np.float64)
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(raw_sum, u, k_uv)
    np.add.at(raw_sum, v, k_vu)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    raw_k = raw_sum / np.maximum(deg, 1.0)

    # One neighbor smoothing pass
    nb_sum = np.zeros(n, dtype=np.float64)
    np.add.at(nb_sum, u, raw_k[v])
    np.add.at(nb_sum, v, raw_k[u])
    smooth_k = np.where(deg > 0, 0.5 * raw_k + 0.5 * (nb_sum / np.maximum(deg, 1.0)), raw_k)

    scale = max(float(np.percentile(np.abs(smooth_k), 92)), 1e-3)
    norm_k = 0.5 + 0.5 * np.tanh((smooth_k / scale) * 1.4)
    return np.clip(norm_k, 0.0, 1.0).astype(np.float32)


def rasterize_lod_world_and_curv(
    obj: bpy.types.Object,
    curv_per_vert: np.ndarray,
    tex_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize per-texel world Z, curvature [0..1], and world normal across LOD0 UV islands."""
    me = obj.data
    me.calc_loop_triangles()
    uv_layer = me.uv_layers.active
    wz_map = np.zeros((tex_size, tex_size), dtype=np.float32)
    curv_map = np.full((tex_size, tex_size), 0.5, dtype=np.float32)
    nrm_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_map[..., 2] = 1.0
    hit = np.zeros((tex_size, tex_size), dtype=bool)
    if uv_layer is None or len(me.loop_triangles) == 0:
        return wz_map, curv_map, nrm_map

    uv_data = uv_layer.data
    verts = me.vertices
    for lt in me.loop_triangles:
        l0, l1, l2 = lt.loops
        v0, v1, v2 = lt.vertices
        u0, u1, u2 = uv_data[l0].uv, uv_data[l1].uv, uv_data[l2].uv
        p0x, p0y = u0.x * tex_size, u0.y * tex_size
        p1x, p1y = u1.x * tex_size, u1.y * tex_size
        p2x, p2y = u2.x * tex_size, u2.y * tex_size

        x0 = max(0, int(math.floor(min(p0x, p1x, p2x))))
        x1 = min(tex_size - 1, int(math.ceil(max(p0x, p1x, p2x))))
        y0 = max(0, int(math.floor(min(p0y, p1y, p2y))))
        y1 = min(tex_size - 1, int(math.ceil(max(p0y, p1y, p2y))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (p1y - p2y) * (p0x - p2x) + (p2x - p1x) * (p0y - p2y)
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((p1y - p2y) * (gx - p2x) + (p2x - p1x) * (gy - p2y)) / denom
        w1 = ((p2y - p0y) * (gx - p2x) + (p0x - p2x) * (gy - p2y)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        z0, z1, z2 = verts[v0].co.z, verts[v1].co.z, verts[v2].co.z
        c0, c1, c2 = curv_per_vert[v0], curv_per_vert[v1], curv_per_vert[v2]
        n0, n1, n2 = verts[v0].normal, verts[v1].normal, verts[v2].normal
        sub_hit = hit[y0 : y1 + 1, x0 : x1 + 1]
        sub_hit |= inside
        wz_sub = wz_map[y0 : y1 + 1, x0 : x1 + 1]
        cv_sub = curv_map[y0 : y1 + 1, x0 : x1 + 1]
        nrm_sub = nrm_map[y0 : y1 + 1, x0 : x1 + 1]
        wz_sub[inside] = (w0[inside] * z0 + w1[inside] * z1 + w2[inside] * z2).astype(np.float32)
        cv_sub[inside] = (w0[inside] * c0 + w1[inside] * c1 + w2[inside] * c2).astype(np.float32)
        for ax in range(3):
            nrm_sub[inside, ax] = (w0[inside] * n0[ax] + w1[inside] * n1[ax] + w2[inside] * n2[ax]).astype(np.float32)

    n_len = np.linalg.norm(nrm_map, axis=2, keepdims=True)
    nrm_map = nrm_map / np.maximum(n_len, 1e-6)
    if hit.any() and (~hit).any():
        _, idx = distance_indices(~hit)
        wz_map = wz_map[idx[0], idx[1]]
        curv_map = curv_map[idx[0], idx[1]]
        nrm_map = nrm_map[idx[0], idx[1]]
    return wz_map, curv_map, nrm_map


def bake_vertex_color_attribute(
    obj: bpy.types.Object,
    ao_gray: np.ndarray,
    z_min: float,
    z_max: float,
) -> dict:
    """Bake Col_Forge3D (BYTE_COLOR, CORNER): R=AO Cavity, G=Curvature, B=Height(0->1), A=1.0 (or preserved)."""
    me = obj.data
    n_loops = len(me.loops)
    n_verts = len(me.vertices)
    if n_loops == 0 or n_verts == 0:
        return {"baked": False}

    # Preserve existing custom Alpha channel (e.g., wind/glow mask from procedural props) if present
    preserved_alpha = None
    existing_ca = me.color_attributes.get("Col_Forge3D")
    if existing_ca is not None and existing_ca.domain == "CORNER" and len(existing_ca.data) == n_loops:
        tmp_c = np.empty(n_loops * 4, dtype=np.float32)
        existing_ca.data.foreach_get("color", tmp_c)
        alpha_arr = tmp_c.reshape(n_loops, 4)[:, 3]
        if float(alpha_arr.min()) < 0.99:
            preserved_alpha = np.clip(alpha_arr, 0.0, 1.0)

    if "Col_Forge3D" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["Col_Forge3D"])
    ca = me.color_attributes.new(name="Col_Forge3D", type="BYTE_COLOR", domain="CORNER")

    curv_v = compute_vertex_curvature(obj)
    co = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)
    h_span = max(z_max - z_min, 1e-4)
    height_v = np.clip((co[:, 2] - z_min) / h_span, 0.0, 1.0).astype(np.float32)

    loop_vidx = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vidx)

    uv_layer = me.uv_layers.active
    ah, aw = ao_gray.shape[:2]
    if uv_layer is not None:
        uvs = np.empty(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uvs)
        uvs = uvs.reshape(n_loops, 2)
        u_mod = np.mod(uvs[:, 0], 1.0)
        v_mod = np.clip(uvs[:, 1], 0.0, 1.0)
        ux = np.clip((u_mod * (aw - 1)).round().astype(np.int32), 0, aw - 1)
        vy = np.clip((v_mod * (ah - 1)).round().astype(np.int32), 0, ah - 1)
        r_ao = np.clip(ao_gray[vy, ux], 0.0, 1.0).astype(np.float32)
    else:
        r_ao = np.full(n_loops, 0.85, dtype=np.float32)

    rgba = np.empty((n_loops, 4), dtype=np.float32)
    rgba[:, 0] = r_ao
    rgba[:, 1] = curv_v[loop_vidx]
    rgba[:, 2] = height_v[loop_vidx]
    rgba[:, 3] = preserved_alpha if preserved_alpha is not None else 1.0

    ca.data.foreach_set("color", rgba.ravel())
    me.update()
    return {
        "baked": True,
        "attribute": "Col_Forge3D",
        "mean_ao": round(float(rgba[:, 0].mean()), 3),
        "mean_curv": round(float(rgba[:, 1].mean()), 3),
        "preserved_alpha": preserved_alpha is not None,
    }


def bake_source_curvature(
    source_obj: bpy.types.Object,
    lod0: bpy.types.Object,
    cage_obj: bpy.types.Object,
    tex_size: int,
    max_ray: float,
) -> np.ndarray | None:
    """Bake per-vertex convexity of Source_High onto Mesh_LOD0 via Cycles EMIT."""
    me = source_obj.data
    n_verts = len(me.vertices)
    if n_verts < 16 or len(me.polygons) == 0:
        return None

    curv_v = compute_vertex_curvature(source_obj)
    attr_name = "_Forge3D_HighCurv"
    if attr_name in me.color_attributes:
        me.color_attributes.remove(me.color_attributes[attr_name])
    ca = me.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((n_verts, 4), dtype=np.float32)
    rgba[:, 0] = curv_v
    rgba[:, 1] = curv_v
    rgba[:, 2] = curv_v
    ca.data.foreach_set("color", rgba.ravel())
    me.update()

    n_mats = max(len(me.materials), 1)
    orig_mats = list(me.materials)
    orig_indices = np.zeros(len(me.polygons), dtype=np.int32)
    if len(me.polygons) > 0:
        me.polygons.foreach_get("material_index", orig_indices)

    emit_mat = bpy.data.materials.new("_TMP_EMIT_Curvature")
    emit_mat.use_nodes = True
    nt = emit_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_n = nt.nodes.new("ShaderNodeEmission")
    attr_n = nt.nodes.new("ShaderNodeAttribute")
    attr_n.attribute_name = attr_name
    nt.links.new(attr_n.outputs["Color"], emit_n.inputs["Color"])
    nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

    added_default = False
    if not orig_mats:
        me.materials.append(emit_mat)
        added_default = True
    else:
        for i in range(n_mats):
            me.materials[i] = emit_mat
        if len(me.polygons) > 0:
            me.polygons.foreach_set("material_index", orig_indices)
            me.update()

    try:
        curv_raw = run_bake(
            source_obj, lod0, cage_obj, "EMIT", tex_size, samples=2, max_ray_distance=max_ray, colorspace="Non-Color"
        )
    finally:
        if added_default:
            me.materials.clear()
        else:
            for i, m in enumerate(orig_mats):
                me.materials[i] = m
            if len(me.polygons) > 0:
                me.polygons.foreach_set("material_index", orig_indices)
                me.update()
        if attr_name in me.color_attributes:
            me.color_attributes.remove(me.color_attributes[attr_name])
        if emit_mat.name in bpy.data.materials:
            bpy.data.materials.remove(emit_mat)

    return curv_raw


def delight_albedo_generic(
    albedo_lin: np.ndarray,
    uv_mask: np.ndarray,
    ao_gray: np.ndarray,
    nrm_map: np.ndarray,
    tex_size: int,
    strength: float = 0.65,
) -> tuple[np.ndarray, dict]:
    """Generic frequency-separated albedo delighting that preserves 100% of high-frequency texture details.

    1. Separates log-luminance into smooth illumination L_low and sharp detail H_detail = log_Y - L_low.
    2. Fits a global 4-term Lambertian directional model L_low ~ c0 + c1*nx + c2*ny + c3*nz via least squares.
    3. Subtracts a bounded fraction of directional lighting + lifts baked AO crevices in L_low ONLY.
    4. Reconstructs Y_delit = exp(L_delit + H_detail) while preserving original chromaticity.
    """
    if not uv_mask.any() or strength <= 0.0:
        return albedo_lin, {"applied": False}

    lin_rgb = np.clip(albedo_lin[..., :3], 1e-4, 4.0).astype(np.float32)
    y_lum = 0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]
    y_safe = np.maximum(y_lum, 1e-3)
    chroma = lin_rgb / y_safe[..., None]

    log_y = np.log(y_safe)
    mask_f = uv_mask.astype(np.float32)
    sigma = max(12.0, float(tex_size) / 48.0)

    # Normalized Gaussian convolution inside uv_mask so UV gutters never bleed into albedo
    num = gaussian_filter(log_y * mask_f, sigma=sigma)
    den = gaussian_filter(mask_f, sigma=sigma)
    l_low = np.where(uv_mask & (den > 1e-4), num / np.maximum(den, 1e-4), log_y)
    h_detail = log_y - l_low

    ys, xs = np.nonzero(uv_mask)
    if len(ys) < 64:
        return albedo_lin, {"applied": False, "reason": "too_few_texels"}

    stride = max(1, len(ys) // 20000)
    sy, sx = ys[::stride], xs[::stride]
    n_s = nrm_map[sy, sx]
    l_s = l_low[sy, sx]
    design = np.column_stack([np.ones(len(sy), dtype=np.float64), n_s[:, 0], n_s[:, 1], n_s[:, 2]])
    coeffs, _, _, _ = np.linalg.lstsq(design, l_s.astype(np.float64), rcond=None)

    dir_est = coeffs[1] * nrm_map[..., 0] + coeffs[2] * nrm_map[..., 1] + coeffs[3] * nrm_map[..., 2]
    dir_corr = np.clip(float(strength) * dir_est, -0.35, 0.35).astype(np.float32)

    ao_safe = np.clip(ao_gray, 0.30, 1.0).astype(np.float32)
    ao_lift = np.clip(-0.35 * np.log(ao_safe), 0.0, 0.35)

    l_delit = np.where(uv_mask, l_low - dir_corr + ao_lift, l_low)
    y_delit = np.exp(l_delit + h_detail)

    # Blend safely and clamp within physically plausible PBR albedo range
    delit_lin = np.clip(chroma * y_delit[..., None], 0.015, 0.96).astype(np.float32)
    out = albedo_lin.copy()
    out[..., :3] = np.where(uv_mask[..., None], delit_lin, lin_rgb)

    mean_shift_srgb_u8 = float(
        np.mean(np.abs(_lin_to_srgb(out[uv_mask, :3]) - _lin_to_srgb(lin_rgb[uv_mask]))) * 255.0
    )
    return out, {
        "applied": True,
        "dir_coeffs": [round(float(c), 4) for c in coeffs[1:]],
        "mean_dir_corr": round(float(np.mean(np.abs(dir_corr[uv_mask]))), 4),
        "mean_ao_lift": round(float(np.mean(ao_lift[uv_mask])), 4),
        "mean_srgb_shift_u8": round(mean_shift_srgb_u8, 2),
    }


def clean_stylized_albedo_bilateral(
    albedo_lin: np.ndarray,
    uv_mask: np.ndarray,
    passes: int = 2,
    radius: int = 2,
    sigma_s: float = 1.5,
    sigma_r: float = 0.075,
) -> tuple[np.ndarray, dict]:
    """Edge-preserving bilateral cleanup on baked AI albedo maps to smooth blotchy noise
    while keeping crisp material borders, facial features, laces, and glowing accents sharp.
    """
    if not uv_mask.any() or passes <= 0:
        return albedo_lin, {"applied": False}

    srgb = _lin_to_srgb(albedo_lin[..., :3]).astype(np.float32)
    h, w, _ = srgb.shape
    mask_f = uv_mask.astype(np.float32)
    inv_2s2 = 1.0 / max(2.0 * sigma_s * sigma_s, 1e-6)
    inv_2r2 = 1.0 / max(2.0 * sigma_r * sigma_r, 1e-6)

    cur = srgb.copy()
    for _ in range(passes):
        pad_c = np.pad(cur, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
        pad_m = np.pad(mask_f, ((radius, radius), (radius, radius)), mode="constant", constant_values=0.0)
        acc_rgb = np.zeros_like(cur)
        acc_w = np.zeros((h, w), dtype=np.float32)
        for dy in range(-radius, radius + 1):
            y0 = radius + dy
            for dx in range(-radius, radius + 1):
                x0 = radius + dx
                sp_w = math.exp(-(dx * dx + dy * dy) * inv_2s2)
                nb = pad_c[y0 : y0 + h, x0 : x0 + w]
                nb_m = pad_m[y0 : y0 + h, x0 : x0 + w]
                d2 = np.sum((nb - cur) ** 2, axis=2)
                wt = sp_w * np.exp(-d2 * inv_2r2) * nb_m
                acc_rgb += nb * wt[..., None]
                acc_w += wt
        valid_w = uv_mask & (acc_w > 1e-6)
        cur[valid_w] = acc_rgb[valid_w] / acc_w[valid_w, None]

    delta_u8 = float(np.mean(np.abs(cur[uv_mask] - srgb[uv_mask])) * 255.0)
    out = albedo_lin.copy()
    out[..., :3] = np.maximum(_srgb_to_lin(np.clip(cur, 0.0, 1.0)), 0.002)
    return out, {"applied": True, "mean_srgb_delta_u8": round(delta_u8, 2)}


def apply_stylized_lookdev_bake(
    albedo_lin: np.ndarray,
    uv_mask: np.ndarray,
    ao_gray: np.ndarray,
    curv_map: np.ndarray,
    wz_map: np.ndarray,
    z_min: float,
    height: float,
    neck_z: float | None = None,
    asset_type: str = "humanoid",
) -> tuple[np.ndarray, dict]:
    """Bake subtle warm crevice AO (<=10% on cloth below neck), convex ridge lift, and vertical gradient."""
    srgb = _lin_to_srgb(albedo_lin[..., :3])

    ao_inv = np.clip(1.0 - ao_gray, 0.0, 1.0)
    if is_humanoid_type(asset_type) and neck_z is not None:
        below_neck = wz_map < neck_z
        ao_r = np.where(below_neck, 0.08, 0.14)
        ao_g = np.where(below_neck, 0.09, 0.17)
        ao_b = np.where(below_neck, 0.10, 0.19)
        ao_tint = np.stack([1.0 - ao_r * ao_inv, 1.0 - ao_g * ao_inv, 1.0 - ao_b * ao_inv], axis=2)
    else:
        ao_tint = np.stack([1.0 - 0.14 * ao_inv, 1.0 - 0.17 * ao_inv, 1.0 - 0.19 * ao_inv], axis=2)

    ridge = np.clip((curv_map - 0.54) / 0.40, 0.0, 1.0)
    ridge_lift = np.stack([0.055 * ridge, 0.048 * ridge, 0.034 * ridge], axis=2)

    h_norm = np.clip((wz_map - z_min) / max(height * 0.85, 1e-4), 0.0, 1.0)
    v_grad = (0.96 + 0.06 * h_norm)[..., None] if is_humanoid_type(asset_type) else (0.94 + 0.10 * h_norm)[..., None]

    styled_srgb = np.clip(srgb * ao_tint * v_grad + ridge_lift, 0.0, 1.0)
    # Apply only inside/near UV islands cleanly (gutters follow nearest via inpaint already, keep consistent)
    delta_u8 = float(np.max(np.abs(np.median(styled_srgb[uv_mask], axis=0) - np.median(srgb[uv_mask], axis=0))) * 255.0) if uv_mask.any() else 0.0

    out = albedo_lin.copy()
    out[..., :3] = np.maximum(_srgb_to_lin(styled_srgb), 0.002)
    return out, {"applied": True, "median_srgb_shift_u8": round(delta_u8, 2)}


def reapply_weighted_normals_if_needed(
    obj: bpy.types.Object,
    sharp_deg: float = 38.0,
    restrict_to_uv_seams: bool = False,
) -> None:
    me = obj.data
    if not restrict_to_uv_seams and getattr(me, "has_custom_normals", False):
        return
    n_polys = len(me.polygons)
    n_edges = len(me.edges)
    if n_polys == 0:
        return
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if restrict_to_uv_seams and getattr(me, "has_custom_normals", False):
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
        me.update()

    pre_sharp = None
    if not restrict_to_uv_seams and n_edges > 0 and "sharp_edge" in me.attributes:
        attr = me.attributes["sharp_edge"]
        if attr.domain == "EDGE" and attr.data_type == "BOOLEAN" and len(attr.data) == n_edges:
            pre_sharp = np.empty(n_edges, dtype=bool)
            attr.data.foreach_get("value", pre_sharp)

    eff_sharp_deg = max(float(sharp_deg), 65.0) if restrict_to_uv_seams else float(sharp_deg)
    me.polygons.foreach_set("use_smooth", [True] * n_polys)
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(eff_sharp_deg))
    if n_edges > 0 and "sharp_edge" in me.attributes:
        attr = me.attributes["sharp_edge"]
        if len(attr.data) == n_edges:
            ang_sharp = np.empty(n_edges, dtype=bool)
            attr.data.foreach_get("value", ang_sharp)
            if restrict_to_uv_seams:
                seam_mask = np.array([e.use_seam for e in me.edges], dtype=bool)
                attr.data.foreach_set("value", (ang_sharp & seam_mask).tolist())
            elif pre_sharp is not None and pre_sharp.any():
                attr.data.foreach_set("value", (pre_sharp | ang_sharp).tolist())
    me.update()
    mod = obj.modifiers.new("Forge3D_WeightedNormal", "WEIGHTED_NORMAL")
    mod.weight = 50
    mod.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    me.update()


def source_has_normal_map(source_obj: bpy.types.Object) -> bool:
    for m in source_obj.data.materials:
        bsdf = find_principled(m)
        if bsdf and "Normal" in bsdf.inputs and bsdf.inputs["Normal"].is_linked:
            return True
    return False


def source_has_pbr_maps(source_obj: bpy.types.Object) -> bool:
    """Return True if Source_High has authored normal/roughness/metallic maps (calibrated PBR asset)."""
    if source_has_normal_map(source_obj):
        return True
    for m in source_obj.data.materials:
        bsdf = find_principled(m)
        if not bsdf:
            continue
        for ch in ("Roughness", "Metallic"):
            if ch in bsdf.inputs and bsdf.inputs[ch].is_linked:
                return True
    return False


def source_has_emission(source_obj: bpy.types.Object) -> bool:
    """Return True if Source_High uses non-zero Principled BSDF emission."""
    for m in source_obj.data.materials:
        bsdf = find_principled(m)
        if not bsdf or "Emission Color" not in bsdf.inputs:
            continue
        ec = bsdf.inputs["Emission Color"]
        es = bsdf.inputs.get("Emission Strength")
        strength = float(es.default_value) if (es and not es.is_linked) else 1.0
        if strength <= 0.01 and not (es and es.is_linked):
            continue
        if ec.is_linked:
            return True
        col = ec.default_value
        if max(float(col[0]), float(col[1]), float(col[2])) > 0.02:
            return True
    return False


def build_mobile_pbr_material(
    tex_dir: str,
    albedo_path: str,
    normal_path: str | None,
    ao_path: str,
    mask_orm_path: str,
    style: str,
    stylized_baked: bool = False,
    emission_path: str | None = None,
) -> bpy.types.Material:
    """Build single clean Unity-URP-aligned mobile PBR material referencing external textures."""
    mat = bpy.data.materials.new("Forge3D_Mobile_PBR")
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Albedo + subtle AO crevice multiply (keeps pure unlit albedo.png on disk while giving crisp Blender depth)
    img_albedo = bpy.data.images.load(albedo_path, check_existing=True)
    img_albedo.colorspace_settings.name = "sRGB"
    n_alb = nt.nodes.new("ShaderNodeTexImage")
    n_alb.image = img_albedo
    n_alb.location = (-400, 300)

    img_ao = bpy.data.images.load(ao_path, check_existing=True)
    img_ao.colorspace_settings.name = "Non-Color"
    n_ao = nt.nodes.new("ShaderNodeTexImage")
    n_ao.image = img_ao
    n_ao.label = "AO_Reference"
    n_ao.location = (-400, 580)

    ao_mul = nt.nodes.new("ShaderNodeMix")
    ao_mul.data_type = "RGBA"
    ao_mul.blend_type = "MULTIPLY"
    ao_mul.clamp_result = True
    ao_mul.inputs[0].default_value = (
        0.04 if (stylized_baked and style == "faceted")
        else (0.05 if (stylized_baked or style != "faceted") else 0.05)
    )
    ao_mul.location = (-80, 320)
    nt.links.new(n_alb.outputs["Color"], ao_mul.inputs[6])
    nt.links.new(n_ao.outputs["Color"], ao_mul.inputs[7])
    nt.links.new(ao_mul.outputs[2], bsdf.inputs["Base Color"])

    # Normal (OpenGL +Y Tangent Space)
    if normal_path and os.path.isfile(normal_path):
        img_norm = bpy.data.images.load(normal_path, check_existing=True)
        img_norm.colorspace_settings.name = "Non-Color"
        n_norm = nt.nodes.new("ShaderNodeTexImage")
        n_norm.image = img_norm
        n_norm.location = (-400, -300)
        norm_map = nt.nodes.new("ShaderNodeNormalMap")
        norm_map.space = "TANGENT"
        norm_map.inputs["Strength"].default_value = 1.0
        norm_map.location = (-80, -300)
        nt.links.new(n_norm.outputs["Color"], norm_map.inputs["Color"])
        nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    if style in ("faceted", "stylized_quad") and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05 if style == "faceted" else 0.26

    # Unity URP Mask ORM (R=Metallic, G=AO, B=0, A=Smoothness)
    img_orm = bpy.data.images.load(mask_orm_path, check_existing=True)
    img_orm.colorspace_settings.name = "Non-Color"
    n_orm = nt.nodes.new("ShaderNodeTexImage")
    n_orm.image = img_orm
    n_orm.location = (-400, 0)

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-120, 40)
    nt.links.new(n_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])

    inv_smooth = nt.nodes.new("ShaderNodeMath")
    inv_smooth.operation = "SUBTRACT"
    inv_smooth.use_clamp = True
    inv_smooth.inputs[0].default_value = 1.0
    inv_smooth.location = (-120, -110)
    nt.links.new(n_orm.outputs["Alpha"], inv_smooth.inputs[1])
    nt.links.new(inv_smooth.outputs["Value"], bsdf.inputs["Roughness"])

    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.45

    if emission_path and os.path.isfile(emission_path) and "Emission Color" in bsdf.inputs:
        img_em = bpy.data.images.load(emission_path, check_existing=True)
        img_em.colorspace_settings.name = "sRGB"
        n_em = nt.nodes.new("ShaderNodeTexImage")
        n_em.image = img_em
        n_em.location = (-400, -560)
        nt.links.new(n_em.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def resolve_trim_sheet_dir(source_obj: bpy.types.Object, tex_dir: str, explicit_dir: str = "") -> str | None:
    """Locate shared Trim Sheet or clean Character Atlas directory."""
    candidates: list[str] = []
    if explicit_dir:
        candidates.append(explicit_dir)
    for m in source_obj.data.materials:
        if not m or not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None and n.image.filepath:
                p = bpy.path.abspath(n.image.filepath)
                if p:
                    candidates.append(os.path.dirname(p))
    # Fallback standard trim sheet locations
    asset_root = os.path.dirname(tex_dir)
    candidates.extend([
        os.path.join(asset_root, "trim_sheet"),
        os.path.join(asset_root, "atlas"),
    ])
    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        for fname in ("trim_albedo.png", "char_albedo.png", "albedo.png"):
            if os.path.isfile(os.path.join(d, fname)):
                return os.path.abspath(d)
    return None


def _has_authored_col_forge3d(obj: bpy.types.Object) -> bool:
    """Return True if Mesh already carries a populated Col_Forge3D CORNER BYTE_COLOR attribute."""
    me = obj.data
    ca = me.color_attributes.get("Col_Forge3D")
    if ca is None or ca.domain != "CORNER" or len(ca.data) != len(me.loops) or len(me.loops) == 0:
        return False
    arr = np.empty(len(me.loops) * 4, dtype=np.float32)
    ca.data.foreach_get("color", arr)
    arr = arr.reshape(-1, 4)
    # Check that RGB isn't completely uninitialized/zero
    return float(arr[:, :3].std()) > 1e-3 or float(arr[:, :3].mean()) > 0.05


def build_trim_sheet_material(
    albedo_path: str,
    normal_path: str | None,
    orm_path: str | None,
    emission_path: str | None,
    is_unity_mask_orm: bool = False,
    style: str = "stylized_quad",
) -> bpy.types.Material:
    """Build mobile PBR material referencing Trim Sheet or clean Character Atlas textures."""
    mat_name = "Mat_Forge3D_CharAtlas" if is_unity_mask_orm else "Mat_Forge3D_TrimSheet"
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (360, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if albedo_path and os.path.isfile(albedo_path):
        img_a = bpy.data.images.load(albedo_path, check_existing=True)
        img_a.colorspace_settings.name = "sRGB"
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.image = img_a
        tex_a.location = (-480, 140)
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

    if orm_path and os.path.isfile(orm_path):
        img_o = bpy.data.images.load(orm_path, check_existing=True)
        img_o.colorspace_settings.name = "Non-Color"
        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.image = img_o
        tex_o.location = (-480, -140)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-160, -140)
        nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
        if is_unity_mask_orm:
            # Unity mask_orm: R=Metallic, G=AO, B=0, A=Smoothness
            nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
            inv_smooth = nt.nodes.new("ShaderNodeMath")
            inv_smooth.operation = "SUBTRACT"
            inv_smooth.use_clamp = True
            inv_smooth.inputs[0].default_value = 1.0
            inv_smooth.location = (60, -160)
            nt.links.new(tex_o.outputs["Alpha"], inv_smooth.inputs[1])
            nt.links.new(inv_smooth.outputs["Value"], bsdf.inputs["Roughness"])
        else:
            # trim_orm.png: R=AO, G=Roughness, B=Metallic
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if normal_path and os.path.isfile(normal_path):
        img_n = bpy.data.images.load(normal_path, check_existing=True)
        img_n.colorspace_settings.name = "Non-Color"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = img_n
        tex_n.location = (-480, -380)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (80, -340)
        nmap.inputs["Strength"].default_value = 0.85
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emission_path and os.path.isfile(emission_path):
        img_e = bpy.data.images.load(emission_path, check_existing=True)
        img_e.colorspace_settings.name = "sRGB"
        tex_e = nt.nodes.new("ShaderNodeTexImage")
        tex_e.image = img_e
        tex_e.location = (-480, -620)
        nt.links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 2.8

    if style in ("faceted", "stylized_quad") and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05 if style == "faceted" else 0.26

    return mat


def _find_first_file(directory: str, names: tuple[str, ...]) -> tuple[str | None, str | None]:
    for fn in names:
        p = os.path.join(directory, fn)
        if os.path.isfile(p):
            return p, fn
    return None, None


def run_preserve_trim_uvs(
    args: argparse.Namespace,
    source_obj: bpy.types.Object,
    lod_objs: list[bpy.types.Object],
    tex_dir: str,
    out_blend: str,
    report_path: str,
    profile_name: str,
    resolved_style: str,
    t0: float,
) -> int:
    """Keep Source_High/LOD0 trim-sheet or character-atlas UVs untouched, transfer to lower LODs, load maps & preserve Col_Forge3D."""
    lod0 = lod_objs[0]
    import shutil
    sc = bpy.context.scene
    sc["forge3d_preserved_trim_uvs"] = True

    if lod0.data.uv_layers.active is None and source_obj.data.uv_layers.active is not None:
        project_uvs_from_lod0(source_obj, lod0, preserve_tiling=True)
    if lod0.data.uv_layers.active is None:
        raise RuntimeError("--preserve-trim-uvs requested, but neither Mesh_LOD0 nor Source_High has UVs")

    fix_zero_area_uvs(lod0)
    for lod in lod_objs[1:]:
        project_uvs_from_lod0(lod0, lod, preserve_tiling=True)

    neck_z = detect_neck_z(lod0)
    uv_metrics = measure_uv_metrics(lod0, args.asset_type, neck_z, raster_size=512)
    uv_metrics["strategy"] = "preserved_trim_uvs"

    trim_src_dir = resolve_trim_sheet_dir(source_obj, tex_dir, args.trim_dir)
    if trim_src_dir is None:
        raise RuntimeError("--preserve-trim-uvs could not locate trim_albedo.png or albedo.png/char_albedo.png")

    src_alb, alb_name = _find_first_file(trim_src_dir, ("trim_albedo.png", "char_albedo.png", "albedo.png"))
    src_nrm, nrm_name = _find_first_file(trim_src_dir, ("trim_normal.png", "char_normal.png", "normal.png"))
    src_emi, emi_name = _find_first_file(trim_src_dir, ("trim_emission.png", "char_emission.png", "emission.png"))
    src_mask_orm, _ = _find_first_file(trim_src_dir, ("mask_orm.png",))
    src_trim_orm, orm_name = _find_first_file(trim_src_dir, ("trim_orm.png", "char_orm.png"))

    if src_alb is None:
        raise RuntimeError(f"No albedo map found in {trim_src_dir}")

    def _copy_if_diff(src_p: str | None, dst_p: str) -> str | None:
        if not src_p or not os.path.isfile(src_p):
            return None
        if os.path.abspath(src_p) != os.path.abspath(dst_p):
            shutil.copy2(src_p, dst_p)
        return dst_p

    albedo_path = _copy_if_diff(src_alb, os.path.join(tex_dir, "albedo.png"))
    normal_path = _copy_if_diff(src_nrm, os.path.join(tex_dir, "normal.png")) if src_nrm else None
    emission_path = _copy_if_diff(src_emi, os.path.join(tex_dir, "emission.png")) if src_emi else None

    copied_trim = {}
    if alb_name and alb_name.startswith("trim_"):
        copied_trim["trim_albedo.png"] = _copy_if_diff(src_alb, os.path.join(tex_dir, "trim_albedo.png"))
    if nrm_name and nrm_name.startswith("trim_"):
        copied_trim["trim_normal.png"] = _copy_if_diff(src_nrm, os.path.join(tex_dir, "trim_normal.png"))
    if emi_name and emi_name.startswith("trim_"):
        copied_trim["trim_emission.png"] = _copy_if_diff(src_emi, os.path.join(tex_dir, "trim_emission.png"))
    if orm_name and orm_name.startswith("trim_"):
        copied_trim["trim_orm.png"] = _copy_if_diff(src_trim_orm, os.path.join(tex_dir, "trim_orm.png"))

    ao_path = os.path.join(tex_dir, "ao.png")
    mask_orm_path = os.path.join(tex_dir, "mask_orm.png")
    is_char_unity_orm = False

    if src_mask_orm is not None and (src_trim_orm is None or alb_name in ("char_albedo.png", "albedo.png")):
        # Character atlas already provides Unity URP mask_orm.png (R=Metallic, G=AO, B=0, A=Smoothness) — do NOT re-swizzle!
        is_char_unity_orm = True
        _copy_if_diff(src_mask_orm, mask_orm_path)
        img_orm_src = bpy.data.images.load(mask_orm_path, check_existing=False)
        img_orm_src.colorspace_settings.name = "Non-Color"
        orm_arr = image_to_numpy(img_orm_src)
        bpy.data.images.remove(img_orm_src)
        ao_gray = np.clip(orm_arr[..., 1], 0.0, 1.0)
        ao_out = np.stack([ao_gray, ao_gray, ao_gray, np.ones_like(ao_gray)], axis=2)
        save_numpy_png(ao_out, ao_path, color_mode="RGB", colorspace="Non-Color")
        tex_size = int(ao_gray.shape[0])
    elif src_trim_orm is not None:
        img_orm_src = bpy.data.images.load(src_trim_orm, check_existing=False)
        img_orm_src.colorspace_settings.name = "Non-Color"
        orm_arr = image_to_numpy(img_orm_src)
        bpy.data.images.remove(img_orm_src)
        # trim_orm/char_orm: R=AO, G=Roughness, B=Metallic -> Unity mask_orm: R=Metallic, G=AO, B=0, A=Smoothness
        ao_ch = np.clip(orm_arr[..., 0], 0.0, 1.0)
        rough_ch = np.clip(orm_arr[..., 1], 0.0, 1.0)
        met_ch = np.clip(orm_arr[..., 2], 0.0, 1.0)
        ao_gray = ao_ch
        ao_out = np.stack([ao_ch, ao_ch, ao_ch, np.ones_like(ao_ch)], axis=2)
        mask_out = np.stack([met_ch, ao_ch, np.zeros_like(ao_ch), np.clip(1.0 - rough_ch, 0.0, 0.95)], axis=2)
        save_numpy_png(ao_out, ao_path, color_mode="RGB", colorspace="Non-Color")
        save_numpy_png(mask_out, mask_orm_path, color_mode="RGBA", colorspace="Non-Color")
        tex_size = int(ao_ch.shape[0])
    else:
        tex_size = 1024
        ao_gray = np.full((tex_size, tex_size), 0.9, dtype=np.float32)
        ao_out = np.full((tex_size, tex_size, 4), [0.9, 0.9, 0.9, 1.0], dtype=np.float32)
        mask_out = np.full((tex_size, tex_size, 4), [0.0, 0.9, 0.0, 0.35], dtype=np.float32)
        save_numpy_png(ao_out, ao_path, color_mode="RGB", colorspace="Non-Color")
        save_numpy_png(mask_out, mask_orm_path, color_mode="RGBA", colorspace="Non-Color")

    mat = build_trim_sheet_material(
        albedo_path,
        normal_path,
        mask_orm_path if is_char_unity_orm else copied_trim.get("trim_orm.png", mask_orm_path),
        emission_path,
        is_unity_mask_orm=(is_char_unity_orm or src_trim_orm is None),
        style=resolved_style,
    )

    zs_lod0 = [v.co.z for v in lod0.data.vertices]
    z_min_lod0 = float(min(zs_lod0)) if zs_lod0 else 0.0
    z_max_lod0 = float(max(zs_lod0)) if zs_lod0 else 1.0

    vcol_stats = {}
    for lod in lod_objs:
        lod.hide_render = False
        lod.hide_viewport = False
        lod.data.materials.clear()
        lod.data.materials.append(mat)
        if _has_authored_col_forge3d(lod):
            vcol_stats[lod.name] = {"baked": False, "preserved_existing": True, "attribute": "Col_Forge3D"}
        else:
            vcol_stats[lod.name] = bake_vertex_color_attribute(lod, ao_gray, z_min_lod0, z_max_lod0)
        if resolved_style == "stylized_quad":
            reapply_weighted_normals_if_needed(lod, sharp_deg=float(args.sharp_angle))

    if source_obj and source_obj.name in bpy.data.objects:
        bpy.data.objects.remove(source_obj, do_unlink=True)
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)

    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    report = {
        "stage": "03_uv_and_bake",
        "out_blend": out_blend,
        "tex_dir": tex_dir,
        "asset_type": args.asset_type,
        "budget_profile": profile_name,
        "resolved_style": resolved_style,
        "preserved_trim_uvs": True,
        "trim_source_dir": trim_src_dir,
        "material_name": mat.name,
        "texture_size": tex_size,
        "vertex_colors": vcol_stats,
        "uv_metrics": uv_metrics,
        "textures": {
            "albedo": albedo_path,
            "normal": normal_path,
            "ao": ao_path,
            "mask_orm": mask_orm_path,
            "emission": emission_path,
            "trim_albedo": copied_trim.get("trim_albedo.png"),
            "trim_normal": copied_trim.get("trim_normal.png"),
            "trim_orm": copied_trim.get("trim_orm.png"),
            "trim_emission": copied_trim.get("trim_emission.png"),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[stage3] OK (preserved_trim_uvs=True) in {report['elapsed_sec']}s | trim={trim_src_dir}")
    return 0


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args(list(sys.argv))

    out_blend = str(Path(args.out_blend).resolve())
    tex_dir = str(Path(args.tex_dir).resolve())
    report_path = str(Path(args.report).resolve())
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    profile_name, profile, qa_cfg, pipe_cfg = load_config(args.budgets, args.asset_type, args.role)
    tex_size = int(args.tex_size) if int(args.tex_size) > 0 else int(profile.get("texture_size", 1024))
    head_boost = float(profile.get("head_texel_boost", 2.5))
    min_uv_cov = float(qa_cfg.get("uv_cov", 0.65))
    min_head_ratio = float(qa_cfg.get("head_texel_ratio", 1.8))
    pref_margin = float(pipe_cfg.get("uv_island_margin", 0.02))
    delight_strength = float(pipe_cfg.get("delight_strength", 0.65))

    sc = bpy.context.scene
    resolved_style = args.style if args.style != "auto" else str(sc.get("forge3d_style", "detailed"))
    sharp_angle = float(args.sharp_angle if args.sharp_angle > 0 else sc.get("forge3d_sharp_angle", 38.0))

    source_obj = bpy.data.objects.get("Source_High")
    lod_objs = []
    for k in range(4):
        obj_k = bpy.data.objects.get(f"Mesh_LOD{k}")
        if obj_k is not None:
            lod_objs.append(obj_k)
    if source_obj is None or not lod_objs:
        raise RuntimeError("Stage 2 blend must contain Source_High and Mesh_LOD0")
    lod0 = lod_objs[0]

    if args.preserve_trim_uvs:
        return run_preserve_trim_uvs(
            args, source_obj, lod_objs, tex_dir, out_blend, report_path, profile_name, resolved_style, t0
        )

    sc["forge3d_preserved_trim_uvs"] = False

    # 1. Clean UV unwrap on LOD0 with head texel priority
    neck_z = detect_neck_z(lod0)
    uv_metrics = unwrap_lod0(
        lod0,
        asset_type=args.asset_type,
        neck_z=neck_z,
        head_boost=head_boost,
        preferred_margin=pref_margin,
        min_uv_cov=min_uv_cov,
        min_head_ratio=min_head_ratio,
    )

    # 2. Project clean matching UVs onto all remaining LODs so every LOD shares one PBR atlas
    for lod_k in lod_objs[1:]:
        if args.share_lod_uvs:
            project_mobile_uvs(lod0, lod_k)
        else:
            project_uvs_from_lod0(lod0, lod_k)

    # 2b. Reapply weighted/sharp normals BEFORE normal-map baking so tangent-space normal.png
    # matches the final Mesh_LOD* shading tangent basis 100% (unwrap_lod0 clears split normals via bmesh)
    use_weighted = bool(sc.get("forge3d_weighted_normals", True))
    for lod in lod_objs:
        if use_weighted:
            reapply_weighted_normals_if_needed(
                lod,
                sharp_deg=sharp_angle,
                restrict_to_uv_seams=(lod is lod0 and resolved_style == "detailed"),
            )
        else:
            lod.data.polygons.foreach_set("use_smooth", [False] * len(lod.data.polygons))
            lod.data.update()

    # 3. Rasterize full-resolution UV coverage mask + world Z / curvature / world normal maps
    uv_tris, _, _ = extract_uv_triangles(lod0)
    hit_full, _ = rasterize_uv_triangles(uv_tris, tex_size)
    uv_mask = hit_full > 0
    curv_lod0 = compute_vertex_curvature(lod0)
    wz_map, curv_map, nrm_map = rasterize_lod_world_and_curv(lod0, curv_lod0, tex_size)
    zs_lod0 = [v.co.z for v in lod0.data.vertices]
    z_min_lod0 = float(min(zs_lod0)) if zs_lod0 else 0.0
    z_max_lod0 = float(max(zs_lod0)) if zs_lod0 else 1.0
    height_lod0 = max(z_max_lod0 - z_min_lod0, 1e-4)

    # 4. Configure Cycles GPU (OPTIX -> CUDA -> CPU)
    device_used = configure_cycles_gpu(sc)

    # Ensure World exists for clean AO baking
    if sc.world is None:
        sc.world = bpy.data.worlds.new("Forge3D_BakeWorld")
    if not sc.world.node_tree:
        sc.world.use_nodes = True
    w_nt = sc.world.node_tree
    bg = next((n for n in w_nt.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # 5. Build smart smooth extruded bake cage (tightly fitted to actual LOD0<->Source_High deviation)
    height = max(float(max(lod0.dimensions)), 1e-3)
    if args.cage_extrude > 0.0:
        cage_extrude = args.cage_extrude
    else:
        sme = source_obj.data
        sme.calc_loop_triangles()
        src_bvh = BVHTree.FromPolygons(
            [v.co.copy() for v in sme.vertices],
            [tuple(lt.vertices) for lt in sme.loop_triangles],
        )
        verts_l = lod0.data.vertices
        step_v = max(1, len(verts_l) // 1500)
        dists = []
        for vi in range(0, len(verts_l), step_v):
            _loc, _nrm, _idx, dd = src_bvh.find_nearest(verts_l[vi].co)
            if dd is not None:
                dists.append(float(dd))
        d_p95 = float(np.percentile(dists, 95.0)) if dists else height * 0.008
        cage_extrude = min(max(d_p95 * 2.2, height * 0.008, 0.0005), max(height * 0.015, 0.010))
    max_ray = cage_extrude * 2.5
    cage_obj = build_smart_bake_cage(lod0, extrude_dist=cage_extrude)

    # In faceted/stylized_quad mode, use Closest interpolation for crisp features
    interp = "Closest" if resolved_style in ("faceted", "stylized_quad") else "Linear"

    # 6a. Bake ALBEDO (unlit diffuse via Emission shader)
    orig_mats = make_channel_emit_materials(
        source_obj, "Base Color", default_value=(0.75, 0.75, 0.75, 1.0), interpolation=interp
    )
    albedo_raw = run_bake(
        source_obj, lod0, cage_obj, "EMIT", tex_size, samples=4, max_ray_distance=max_ray, colorspace="sRGB"
    )
    restore_materials(source_obj, orig_mats)

    # 6b. Bake METALLIC (via Emission shader)
    orig_mats = make_channel_emit_materials(
        source_obj, "Metallic", default_value=0.0, interpolation="Linear"
    )
    metallic_raw = run_bake(
        source_obj, lod0, cage_obj, "EMIT", tex_size, samples=2, max_ray_distance=max_ray, colorspace="Non-Color"
    )
    restore_materials(source_obj, orig_mats)

    # 6c. Bake ROUGHNESS (via Emission shader)
    default_rough = 0.90 if resolved_style == "faceted" else (0.70 if resolved_style == "stylized_quad" else 0.72)
    orig_mats = make_channel_emit_materials(
        source_obj, "Roughness", default_value=default_rough, interpolation="Linear"
    )
    roughness_raw = run_bake(
        source_obj, lod0, cage_obj, "EMIT", tex_size, samples=2, max_ray_distance=max_ray, colorspace="Non-Color"
    )
    restore_materials(source_obj, orig_mats)

    # 6d. Bake NORMAL (Tangent Space OpenGL +Y) from Source_High
    normal_raw = run_bake(
        source_obj, lod0, cage_obj, "NORMAL", tex_size, samples=16, max_ray_distance=max_ray, colorspace="Non-Color"
    )

    # 6d2. Optional EMISSION bake when source uses emissive surfaces (e.g. glowing visors/screens)
    emission_raw = None
    if source_has_emission(source_obj):
        orig_mats = make_channel_emit_materials(
            source_obj, "Emission Color", default_value=(0.0, 0.0, 0.0, 1.0), interpolation=interp
        )
        emission_raw = run_bake(
            source_obj, lod0, cage_obj, "EMIT", tex_size, samples=4, max_ray_distance=max_ray, colorspace="sRGB"
        )
        restore_materials(source_obj, orig_mats)

    # 6e. Bake CURVATURE from Source_High (captures fine ridges & crevices lost by decimation)
    curv_raw = bake_source_curvature(source_obj, lod0, cage_obj, tex_size, max_ray)

    # 6f. Bake AO directly on watertight single-shell Mesh_LOD0 (eliminates black internal-shell AI artifacts!)
    ao_raw = run_bake(
        source_obj,
        lod0,
        None,
        "AO",
        tex_size,
        samples=32,
        max_ray_distance=max_ray,
        colorspace="Non-Color",
        selected_to_active=False,
    )

    # 7. Post-process: ray-miss inpainting + margin dilation
    margin_px = max(4, int(args.bake_margin))

    # Valid masks (Cycles writes alpha=1 on ray hit, alpha=0 on ray miss)
    alb_valid = uv_mask & (albedo_raw[..., 3] > 0.5)
    albedo_clean, alb_miss_before = inpaint_and_dilate(
        albedo_raw, uv_mask, alb_valid, margin_px=margin_px, fallback_rgb=(0.7, 0.7, 0.7)
    )
    near_zero_alb = uv_mask & (albedo_clean[..., :3].max(axis=2) < 0.012)
    if near_zero_alb.any() and (uv_mask & ~near_zero_alb).any():
        bad_nrm = (normal_raw[..., 2] < 0.25) if normal_raw is not None else False
        bad_black = near_zero_alb & ((albedo_raw[..., 3] < 0.9) | bad_nrm)
        if bad_black.any():
            albedo_clean, _ = inpaint_and_dilate(
                albedo_clean, uv_mask, uv_mask & ~bad_black, margin_px=margin_px
            )
    albedo_clean[..., :3] = np.maximum(albedo_clean[..., :3], 0.002)

    # Curvature post-processing (high-poly curvature map, falling back to LOD0 rasterized curvature)
    if curv_raw is not None:
        curv_valid = uv_mask & (curv_raw[..., 3] > 0.5)
        curv_clean, _ = inpaint_and_dilate(
            curv_raw, uv_mask, curv_valid, margin_px=margin_px, fallback_rgb=(0.5, 0.5, 0.5)
        )
        curv_gray = np.clip(curv_clean[..., 0], 0.0, 1.0)
    else:
        curv_gray = np.clip(curv_map, 0.0, 1.0)
    curv_out = np.stack([curv_gray, curv_gray, curv_gray, np.ones_like(curv_gray)], axis=2)

    # Normal post-processing: require alpha > 0.5 AND B > 0.25 (valid outward tangent normal)
    normal_clean = None
    norm_miss_before = 0.0
    if normal_raw is not None:
        norm_valid = uv_mask & (normal_raw[..., 3] > 0.5) & (normal_raw[..., 2] > 0.25)
        normal_clean, norm_miss_before = inpaint_and_dilate(
            normal_raw, uv_mask, norm_valid, margin_px=margin_px, fallback_rgb=(0.5, 0.5, 1.0)
        )
        n_vec = normal_clean[..., :3] * 2.0 - 1.0
        n_vec[..., 2] = np.maximum(n_vec[..., 2], 0.15)
        n_len = np.linalg.norm(n_vec, axis=2, keepdims=True)
        n_vec = n_vec / np.maximum(n_len, 1e-6)
        normal_clean[..., :3] = np.clip(n_vec * 0.5 + 0.5, 0.0, 1.0)
        normal_clean[..., 3] = 1.0

    # AO post-processing + subtle high-poly curvature crevice fold darkening
    ao_valid = uv_mask & (ao_raw[..., 3] > 0.5)
    ao_clean, ao_miss_before = inpaint_and_dilate(
        ao_raw, uv_mask, ao_valid, margin_px=margin_px, fallback_rgb=(1.0, 1.0, 1.0)
    )
    ao_base = np.clip(ao_clean[..., 0] * 0.85 + 0.15, 0.0, 1.0)
    crevice_factor = 1.0 - 0.30 * np.clip((0.48 - curv_gray) / 0.35, 0.0, 1.0)
    ao_gray = np.clip(ao_base * crevice_factor, 0.12, 1.0)
    ao_out = np.stack([ao_gray, ao_gray, ao_gray, np.ones_like(ao_gray)], axis=2)

    # 7b. Generic Frequency-Separated Albedo Delighting (for raw AI meshes; skip on calibrated PBR assets)
    delight_stats = {"applied": False}
    if not args.no_delight:
        if source_has_pbr_maps(source_obj):
            delight_stats = {"applied": False, "skipped_reason": "source_has_pbr_maps"}
        else:
            albedo_clean, delight_stats = delight_albedo_generic(
                albedo_clean, uv_mask, ao_gray, nrm_map, tex_size, strength=delight_strength
            )
            if delight_stats.get("applied"):
                albedo_clean, _ = inpaint_and_dilate(
                    albedo_clean, uv_mask, uv_mask, margin_px=margin_px, fallback_rgb=(0.7, 0.7, 0.7)
                )

    # 7c. Optional Stylized Look-Dev Bake (strictly opt-in via --stylize-bake)
    albedo_denoise_stats = {"applied": False}
    stylize_stats = {"applied": False, "median_srgb_shift_u8": 0.0}
    if args.stylize_bake and not args.no_stylize_bake:
        albedo_clean, albedo_denoise_stats = clean_stylized_albedo_bilateral(
            albedo_clean, uv_mask, passes=2, radius=2, sigma_s=1.5, sigma_r=0.075
        )
        albedo_clean, stylize_stats = apply_stylized_lookdev_bake(
            albedo_clean, uv_mask, ao_gray, curv_gray, wz_map, z_min_lod0, height_lod0,
            neck_z=neck_z, asset_type=args.asset_type,
        )
        albedo_clean, _ = inpaint_and_dilate(
            albedo_clean, uv_mask, uv_mask, margin_px=margin_px, fallback_rgb=(0.7, 0.7, 0.7)
        )

    # Metallic & Roughness post-processing -> Unity URP Mask ORM (R=Metallic, G=AO, B=0, A=Smoothness)
    met_valid = uv_mask & (metallic_raw[..., 3] > 0.5)
    met_clean, _ = inpaint_and_dilate(
        metallic_raw, uv_mask, met_valid, margin_px=margin_px, fallback_rgb=(0.0, 0.0, 0.0)
    )
    rough_valid = uv_mask & (roughness_raw[..., 3] > 0.5)
    rough_clean, _ = inpaint_and_dilate(
        roughness_raw, uv_mask, rough_valid, margin_px=margin_px, fallback_rgb=(default_rough,) * 3
    )

    metallic_ch = np.clip(met_clean[..., 0], 0.0, 1.0)
    rough_floor = 0.88 if resolved_style == "faceted" else (0.45 if resolved_style == "stylized_quad" else 0.05)
    roughness_ch = np.clip(rough_clean[..., 0], rough_floor, 1.0)
    smoothness_ch = np.clip(1.0 - roughness_ch, 0.0, 0.95)
    orm_out = np.stack(
        [metallic_ch, ao_gray, np.zeros_like(ao_gray), smoothness_ch],
        axis=2,
    )

    # 8. Save production PNG maps (albedo, normal, ao, curvature, mask_orm[, emission])
    albedo_path = os.path.join(tex_dir, "albedo.png")
    normal_path = os.path.join(tex_dir, "normal.png") if normal_clean is not None else None
    ao_path = os.path.join(tex_dir, "ao.png")
    curvature_path = os.path.join(tex_dir, "curvature.png")
    mask_orm_path = os.path.join(tex_dir, "mask_orm.png")
    emission_path = None
    if emission_raw is not None:
        em_valid = uv_mask & (emission_raw[..., 3] > 0.5)
        em_clean, _ = inpaint_and_dilate(
            emission_raw, uv_mask, em_valid, margin_px=margin_px, fallback_rgb=(0.0, 0.0, 0.0)
        )
        if float(em_clean[..., :3].max()) > 0.02:
            emission_path = os.path.join(tex_dir, "emission.png")
            save_numpy_png(em_clean, emission_path, color_mode="RGB", colorspace="sRGB")

    save_numpy_png(albedo_clean, albedo_path, color_mode="RGB", colorspace="sRGB")
    if normal_clean is not None and normal_path is not None:
        save_numpy_png(normal_clean, normal_path, color_mode="RGB", colorspace="Non-Color")
    save_numpy_png(ao_out, ao_path, color_mode="RGB", colorspace="Non-Color")
    save_numpy_png(curv_out, curvature_path, color_mode="RGB", colorspace="Non-Color")
    save_numpy_png(orm_out, mask_orm_path, color_mode="RGBA", colorspace="Non-Color")

    # Compute final post-inpaint texture quality diagnostics
    inside_n = max(int(uv_mask.sum()), 1)
    albedo_black_after = int((uv_mask & (albedo_clean[..., :3].max(axis=2) < 0.004)).sum()) / inside_n
    if normal_clean is not None:
        normal_bad_after = int((uv_mask & (normal_clean[..., 2] < 0.25)).sum()) / inside_n
        normal_b_mean = float(normal_clean[uv_mask, 2].mean()) if uv_mask.any() else 1.0
        normal_std = float(normal_clean[uv_mask, :2].std()) if uv_mask.any() else 0.0
    else:
        normal_bad_after = 0.0
        normal_b_mean = 1.0
        normal_std = 0.0

    # 9. Bake Vertex Color Attribute Col_Forge3D onto all LODs & assign single mobile PBR material
    vcol_stats = {}
    mat = build_mobile_pbr_material(
        tex_dir, albedo_path, normal_path, ao_path, mask_orm_path, resolved_style,
        stylized_baked=bool(stylize_stats["applied"]),
        emission_path=emission_path,
    )
    for lod in lod_objs:
        lod.hide_render = False
        lod.hide_viewport = False
        lod.data.materials.clear()
        lod.data.materials.append(mat)
        vcol_stats[lod.name] = bake_vertex_color_attribute(lod, ao_gray, z_min_lod0, z_max_lod0)

    # Remove Source_High and Bake_Cage so Stage 4 (rigging) gets a clean, lightweight LOD blend
    for obj in (source_obj, cage_obj):
        if obj and obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Purge unused orphan datablocks cleanly
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)

    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    report = {
        "stage": "03_uv_and_bake",
        "out_blend": out_blend,
        "tex_dir": tex_dir,
        "asset_type": args.asset_type,
        "budget_profile": profile_name,
        "resolved_style": resolved_style,
        "cycles_device": device_used,
        "texture_size": tex_size,
        "cage_extrude_m": round(float(cage_extrude), 5),
        "bake_margin_px": margin_px,
        "preserved_trim_uvs": False,
        "delight": delight_stats,
        "albedo_bilateral_cleanup": albedo_denoise_stats,
        "stylized_lookdev_bake": stylize_stats,
        "vertex_colors": vcol_stats,
        "uv_metrics": uv_metrics,
        "bake_metrics": {
            "albedo_ray_miss_before_inpaint": round(alb_miss_before, 5),
            "normal_ray_miss_before_inpaint": round(norm_miss_before, 5),
            "ao_ray_miss_before_inpaint": round(ao_miss_before, 5),
            "albedo_black_after_inpaint": round(albedo_black_after, 6),
            "normal_bad_after_inpaint": round(normal_bad_after, 6),
            "normal_blue_mean": round(normal_b_mean, 4),
            "normal_rg_std": round(normal_std, 4),
        },
        "textures": {
            "albedo": albedo_path,
            "normal": normal_path,
            "ao": ao_path,
            "curvature": curvature_path,
            "mask_orm": mask_orm_path,
            "emission": emission_path,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[stage3] OK in {report['elapsed_sec']}s | device={device_used} | "
        f"UV cov={uv_metrics['uv_coverage']:.3f} (strict={uv_metrics['uv_coverage_strict']:.3f}) "
        f"ovlp={uv_metrics['uv_overlap']:.4f} head_ratio={uv_metrics['head_texel_ratio']:.2f}x "
        f"zero_uv={uv_metrics['zero_area_uv_tris']} | "
        f"normB={normal_b_mean:.3f} miss_pre={alb_miss_before:.4f} bad_post={normal_bad_after:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
