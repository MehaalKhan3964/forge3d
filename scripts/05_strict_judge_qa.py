"""
Stage 5: Forge3D Strict Judge QA & Visual Contact Sheet Generator
=================================================================
Evaluates ALL 15 hard assertions on a rigged/finalized mobile 3D asset (.blend)
and renders a crisp visual contact sheet (<out_dir>/<name>_strict_judge.png)
plus structured report (<out_dir>/qa_report.json).

CLI:
  blender -b <stage4_blend> -P 05_strict_judge_qa.py -- <out_dir> <name> \
      --type <humanoid|creature|prop> --style <detailed|faceted|auto> \
      --budgets <budgets.json> --tex-dir <tex_dir> [--profile <hero|npc|creature|prop>]

Exit codes:
  0 = PASSED (all applicable hard gates passed)
  2 = REJECTED (one or more hard gates failed)
  1 = Fatal script/CLI error
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

MANDATORY_HUMANOID_BONES = [
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "LeftUpperArm",
    "LeftLowerArm",
    "LeftHand",
    "RightUpperArm",
    "RightLowerArm",
    "RightHand",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "LeftFoot",
    "RightUpperLeg",
    "RightLowerLeg",
    "RightFoot",
]

# Required ancestor chains (child -> list of valid direct-or-ancestor parents in order)
HUMANOID_ANCESTOR_RULES = {
    "Spine": "Hips",
    "Chest": "Spine",
    "Neck": "Chest",
    "Head": "Neck",
    "LeftUpperArm": "Chest",
    "LeftLowerArm": "LeftUpperArm",
    "LeftHand": "LeftLowerArm",
    "RightUpperArm": "Chest",
    "RightLowerArm": "RightUpperArm",
    "RightHand": "RightLowerArm",
    "LeftUpperLeg": "Hips",
    "LeftLowerLeg": "LeftUpperLeg",
    "LeftFoot": "LeftLowerLeg",
    "RightUpperLeg": "Hips",
    "RightLowerLeg": "RightUpperLeg",
    "RightFoot": "RightLowerLeg",
}

DEFAULT_BUDGETS = {
    "profiles": {
        "hero": {"lod0_tris": 5000, "lod1_tris": 2500, "lod2_tris": 1200, "texture_size": 1024},
        "npc": {"lod0_tris": 3500, "lod1_tris": 1800, "lod2_tris": 800, "texture_size": 1024},
        "clothes": {"lod0_tris": 2000, "lod1_tris": 1000, "lod2_tris": 500, "texture_size": 1024},
        "creature": {"lod0_tris": 4000, "lod1_tris": 2000, "lod2_tris": 800, "texture_size": 1024},
        "prop": {"lod0_tris": 4500, "lod1_tris": 2000, "lod2_tris": 800, "texture_size": 1024},
    },
    "qa_thresholds": {
        "non_manifold_max": 0,
        "loose_verts_max": 0,
        "zero_area_faces_max": 0,
        "outward_normals_min": 0.995,
        "grounding_tolerance_m": 0.002,
        "center_tolerance_m": 0.010,
        "uv_coverage_min": 0.65,
        "uv_overlap_max": 0.02,
        "zero_area_uv_tris_max": 0,
        "head_texel_ratio_min": 1.8,
        "ray_miss_max": 0.001,
        "normal_mean_b_min": 0.75,
        "normal_variance_min": 0.004,
        "max_bones_stylized": 28,
        "max_bones_fingers": 55,
        "max_weights_per_vert": 4,
        "weight_sum_tolerance": 0.001,
        "tpose_arm_angle_max_deg": 8.0,
        "max_edge_stretch": 2.2,
        "cross_leg_bleed_max_mm": 5.0,
        "joint_volume_retention_min": 0.55,
        "prop_collider_max_tris": 128,
        "surface_p95_max_ratio": 0.015,
        "silhouette_iou_min": 0.94,
        "color_delta_max_u8": 18.0,
        "uv_aspect_stretch_max_log2": 0.85,
    },
}


# ---------------------------------------------------------------------------
# Budget Loader (Flexible across schemas from mesh-pipeline)
# ---------------------------------------------------------------------------

def is_humanoid_type(asset_type):
    return asset_type in ("humanoid", "hero", "npc")


def has_humanoid_rig(arm):
    return arm is not None and arm.type == "ARMATURE" and ("Hips" in arm.data.bones and "Head" in arm.data.bones)


def load_budgets(budgets_path, asset_type, profile_override=None):
    cfg = json.loads(json.dumps(DEFAULT_BUDGETS))
    raw = {}
    if budgets_path and os.path.isfile(budgets_path):
        with open(budgets_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

    profile_name = profile_override
    if not profile_name:
        t2p = raw.get("type_to_profile", {})
        if isinstance(t2p, dict) and asset_type in t2p:
            profile_name = t2p[asset_type]
        else:
            profile_name = {"humanoid": "hero", "hero": "hero", "npc": "npc", "clothes": "clothes", "creature": "creature", "prop": "prop"}.get(asset_type, "hero")

    # Resolve profile budgets from either raw["profiles"][p], raw["budgets"][p], or top-level raw[p]
    prof_src = {}
    for container_key in ("profiles", "budgets", "asset_budgets"):
        if isinstance(raw.get(container_key), dict) and profile_name in raw[container_key]:
            prof_src = raw[container_key][profile_name]
            break
    if not prof_src and isinstance(raw.get(profile_name), dict):
        prof_src = raw[profile_name]

    prof = dict(cfg["profiles"].get(profile_name, cfg["profiles"]["hero"]))
    # Normalize common key aliases
    key_map = {
        "lod0": "lod0_tris", "lod0_max": "lod0_tris", "lod0_tris": "lod0_tris", "lod0_max_tris": "lod0_tris", "max_tris_lod0": "lod0_tris",
        "lod1": "lod1_tris", "lod1_max": "lod1_tris", "lod1_tris": "lod1_tris", "lod1_max_tris": "lod1_tris", "max_tris_lod1": "lod1_tris",
        "lod2": "lod2_tris", "lod2_max": "lod2_tris", "lod2_tris": "lod2_tris", "lod2_max_tris": "lod2_tris", "max_tris_lod2": "lod2_tris",
        "tex_size": "texture_size", "texture_size": "texture_size", "tex": "texture_size",
    }
    for k, v in prof_src.items():
        if k in key_map and isinstance(v, (int, float)):
            prof[key_map[k]] = int(v)
        elif k == "lods" and isinstance(v, (list, tuple)) and len(v) >= 3:
            prof["lod0_tris"], prof["lod1_tris"], prof["lod2_tris"] = int(v[0]), int(v[1]), int(v[2])

    # Resolve QA thresholds from raw["qa_thresholds"], raw["qa"], raw["strict_qa"], or top-level
    qa_src = {}
    for qk in ("qa_thresholds", "qa", "strict_qa", "thresholds"):
        if isinstance(raw.get(qk), dict):
            qa_src.update(raw[qk])
    qa = dict(cfg["qa_thresholds"])
    qa_alias = {
        "non_manifold": "non_manifold_max", "non_manifold_max": "non_manifold_max",
        "loose_verts_max": "loose_verts_max",
        "zero_area_faces_max": "zero_area_faces_max",
        "max_weights": "max_weights_per_vert", "max_weights_per_vert": "max_weights_per_vert",
        "weight_sum_tolerance": "weight_sum_tolerance",
        "max_edge_stretch": "max_edge_stretch",
        "cross_leg_mm": "cross_leg_bleed_max_mm", "cross_leg_bleed_max_mm": "cross_leg_bleed_max_mm",
        "uv_cov": "uv_coverage_min", "uv_coverage_min": "uv_coverage_min",
        "uv_overlap": "uv_overlap_max", "uv_overlap_max": "uv_overlap_max",
        "zero_area_uv_tris_max": "zero_area_uv_tris_max",
        "ray_miss": "ray_miss_max", "ray_miss_max": "ray_miss_max",
        "head_texel_ratio": "head_texel_ratio_min", "head_texel_ratio_min": "head_texel_ratio_min",
        "outward_normals_min": "outward_normals_min",
        "normal_mean_b_min": "normal_mean_b_min", "normal_blue_mean_min": "normal_mean_b_min",
        "joint_volume_retention_min": "joint_volume_retention_min", "joint_volume_min_ratio": "joint_volume_retention_min",
        "tpose_arm_angle_max_deg": "tpose_arm_angle_max_deg",
        "max_bones_stylized": "max_bones_stylized",
        "max_bones_fingers": "max_bones_fingers", "max_bones_humanoid": "max_bones_fingers",
        "grounding_tolerance_m": "grounding_tolerance_m", "ground_tolerance_m": "grounding_tolerance_m",
        "center_tolerance_m": "center_tolerance_m",
        "surface_p95_max_ratio": "surface_p95_max_ratio",
        "silhouette_iou_min": "silhouette_iou_min",
        "color_delta_max_u8": "color_delta_max_u8",
    }
    for k, v in qa_src.items():
        if k in qa_alias and isinstance(v, (int, float)):
            qa[qa_alias[k]] = float(v)

    # Profile-specific overrides take precedence over global qa defaults
    if isinstance(prof_src.get("collider_max_tris"), (int, float)):
        qa["prop_collider_max_tris"] = int(prof_src["collider_max_tris"])
    if isinstance(prof_src.get("stylized_max_bones"), (int, float)):
        qa["max_bones_stylized"] = int(prof_src["stylized_max_bones"])
    if isinstance(prof_src.get("max_bones"), (int, float)):
        qa["max_bones_fingers"] = int(prof_src["max_bones"])

    return profile_name, prof, qa


# ---------------------------------------------------------------------------
# Scene Discovery Helpers
# ---------------------------------------------------------------------------

def find_scene_objects():
    lod0 = bpy.data.objects.get("Mesh_LOD0")
    lod1 = bpy.data.objects.get("Mesh_LOD1")
    lod2 = bpy.data.objects.get("Mesh_LOD2")

    # Fallback name search (case-insensitive)
    if lod0 is None:
        for o in bpy.data.objects:
            if o.type == "MESH" and o.name.lower().endswith("lod0"):
                lod0 = o
                break
    if lod1 is None:
        for o in bpy.data.objects:
            if o.type == "MESH" and o.name.lower().endswith("lod1"):
                lod1 = o
                break
    if lod2 is None:
        for o in bpy.data.objects:
            if o.type == "MESH" and o.name.lower().endswith("lod2"):
                lod2 = o
                break

    arm = bpy.data.objects.get("Armature")
    if arm is None or arm.type != "ARMATURE":
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        arm = arms[0] if arms else None

    collider = None
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.upper().endswith("_COL"):
            collider = o
            break

    return lod0, lod1, lod2, arm, collider


def count_tris(mesh_obj):
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    return sum(max(0, len(p.vertices) - 2) for p in mesh_obj.data.polygons)


def world_bbox(mesh_obj):
    mat = mesh_obj.matrix_world
    pts = [mat @ Vector(v.co) for v in mesh_obj.data.vertices]
    if not pts:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def find_texture_file(tex_dir, candidates):
    if not tex_dir or not os.path.isdir(tex_dir):
        return None
    for c in candidates:
        p = os.path.join(tex_dir, c)
        if os.path.isfile(p):
            return p
    # Case-insensitive fallback scan
    files = os.listdir(tex_dir)
    low_map = {f.lower(): f for f in files}
    for c in candidates:
        if c.lower() in low_map:
            return os.path.join(tex_dir, low_map[c.lower()])
    return None


# ---------------------------------------------------------------------------
# Fast Vectorized UV Rasterizer (NumPy)
# ---------------------------------------------------------------------------

def rasterize_uv_triangles(uv_tris, res=512, inset_px=0.35, wrap_u=False):
    """
    Rasterizes an array of UV triangles of shape (N, 3, 2) in [0, 1] onto an
    int32 grid of shape (res, res) counting how many triangles cover each pixel center.
    Slight inset_px prevents shared edges between adjacent triangles from double-counting
    as UV overlap. When wrap_u=True, horizontal tiling (u outside [0,1]) wraps modulo res.
    """
    grid = np.zeros((res, res), dtype=np.int32)
    if len(uv_tris) == 0:
        return grid

    pts = uv_tris * float(res)
    if wrap_u:
        u_shift = np.floor(pts[:, :, 0].min(axis=1, keepdims=True) / float(res)) * float(res)
        pts[:, :, 0] -= u_shift

    # Inset each triangle slightly toward its centroid to avoid shared-edge overlap artifacts
    if inset_px > 0.0:
        centroids = pts.mean(axis=1, keepdims=True)
        vecs = pts - centroids
        lens = np.linalg.norm(vecs, axis=2, keepdims=True)
        shrink = np.clip((lens - inset_px) / np.maximum(lens, 1e-8), 0.0, 1.0)
        pts = centroids + vecs * shrink

    # Precompute triangle bounding boxes in pixel coords
    mins = np.floor(pts.min(axis=1)).astype(np.int32)
    maxs = np.ceil(pts.max(axis=1)).astype(np.int32)

    for i in range(len(pts)):
        x0 = int(mins[i, 0]) if wrap_u else max(0, int(mins[i, 0]))
        y0 = max(0, int(mins[i, 1]))
        x1 = min(x0 + res - 1, int(maxs[i, 0])) if wrap_u else min(res - 1, int(maxs[i, 0]))
        y1 = min(res - 1, int(maxs[i, 1]))
        if x1 < x0 or y1 < y0:
            continue

        ax, ay = pts[i, 0, 0], pts[i, 0, 1]
        bx, by = pts[i, 1, 0], pts[i, 1, 1]
        cx, cy = pts[i, 2, 0], pts[i, 2, 1]

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        px, py = np.meshgrid(xs, ys)

        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if np.any(inside):
            if wrap_u:
                xs_mod = np.arange(x0, x1 + 1, dtype=np.int32) % res
                grid[y0:y1 + 1, xs_mod] += inside.astype(np.int32)
            else:
                grid[y0:y1 + 1, x0:x1 + 1] += inside.astype(np.int32)

    return grid


# ---------------------------------------------------------------------------
# Cross-Section Contour Extraction Helper
# ---------------------------------------------------------------------------

def slice_mesh_plane_components(mesh_obj, plane_co, plane_no, radius_limit=None):
    """
    Intersects world-space triangulated mesh with plane (plane_co, plane_no).
    Returns a list of connected polyline/loop components, each a list of 3D Vector points.
    Optionally filters triangles whose vertices are all outside `radius_limit` from `plane_co`.
    """
    plane_co = Vector(plane_co)
    plane_no = Vector(plane_no).normalized()

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mesh_obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    segments = []
    eps = 1e-7
    for f in bm.faces:
        vs = [v.co for v in f.verts]
        if radius_limit is not None:
            if all((v - plane_co).length > radius_limit for v in vs):
                continue
        ds = [(v - plane_co).dot(plane_no) for v in vs]
        if (ds[0] > eps and ds[1] > eps and ds[2] > eps) or (ds[0] < -eps and ds[1] < -eps and ds[2] < -eps):
            continue
        pts = []
        for idx0, idx1 in ((0, 1), (1, 2), (2, 0)):
            d0, d1 = ds[idx0], ds[idx1]
            if (d0 >= 0 and d1 < 0) or (d0 < 0 and d1 >= 0):
                t = d0 / (d0 - d1)
                pts.append(vs[idx0].lerp(vs[idx1], t))
        if len(pts) == 2 and (pts[0] - pts[1]).length > 1e-6:
            segments.append((pts[0], pts[1]))

    bm.free()
    if not segments:
        return []

    # Quantize endpoints into vertex graph to form connected components
    q = 10000.0
    def key_of(p):
        return (int(round(p.x * q)), int(round(p.y * q)), int(round(p.z * q)))

    adj = {}
    pos_map = {}
    for a, b in segments:
        ka, kb = key_of(a), key_of(b)
        if ka == kb:
            continue
        pos_map[ka] = a
        pos_map[kb] = b
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)

    visited = set()
    components = []
    for start in adj:
        if start in visited:
            continue
        # Walk component in order if possible
        comp_keys = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp_keys.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        # Re-order into a clean loop for accurate shoelace area if closed
        ordered = [start]
        seen = {start}
        cur = start
        while True:
            nbs = [n for n in adj.get(cur, ()) if n not in seen]
            if not nbs:
                break
            cur = nbs[0]
            seen.add(cur)
            ordered.append(cur)
        if len(ordered) >= 3:
            components.append([pos_map[k] for k in ordered])
        elif len(comp_keys) >= 2:
            components.append([pos_map[k] for k in comp_keys])

    return components


def polygon_area_in_plane(points_3d, plane_co, plane_no):
    if len(points_3d) < 3:
        return 0.0
    n = Vector(plane_no).normalized()
    ref = Vector((1, 0, 0)) if abs(n.x) < 0.9 else Vector((0, 1, 0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    pts2 = [((p - plane_co).dot(u), (p - plane_co).dot(v)) for p in points_3d]
    area2 = 0.0
    m = len(pts2)
    for i in range(m):
        x0, y0 = pts2[i]
        x1, y1 = pts2[(i + 1) % m]
        area2 += x0 * y1 - x1 * y0
    return abs(area2) * 0.5


# ---------------------------------------------------------------------------
# Gate Evaluations (1 .. 15)
# ---------------------------------------------------------------------------

def gate_01_tri_budget(lod0, lod1, lod2, collider, asset_type, prof, qa):
    t0 = count_tris(lod0)
    t1 = count_tris(lod1)
    t2 = count_tris(lod2)
    b0 = prof["lod0_tris"]
    b1 = prof["lod1_tris"]
    b2 = prof["lod2_tris"]

    issues = []
    if lod0 is None:
        issues.append("Mesh_LOD0 missing")
    if lod1 is None:
        issues.append("Mesh_LOD1 missing")
    if lod2 is None:
        issues.append("Mesh_LOD2 missing")

    if lod0 is not None and t0 > b0:
        issues.append(f"LOD0 {t0} tris > budget {b0}")
    if lod1 is not None and t1 > b1:
        issues.append(f"LOD1 {t1} tris > budget {b1}")
    if lod2 is not None and t2 > b2:
        issues.append(f"LOD2 {t2} tris > budget {b2}")
    if lod0 and lod1 and lod2 and not (t2 < t1 < t0):
        issues.append(f"LODs not strictly decreasing: LOD2={t2}, LOD1={t1}, LOD0={t0}")

    col_tris = count_tris(collider) if collider else None
    col_cap = int(qa.get("prop_collider_max_tris", 128))
    if asset_type == "prop" and collider is not None and col_tris > col_cap:
        issues.append(f"Collider {collider.name} has {col_tris} tris > {col_cap}")

    passed = len(issues) == 0
    return {
        "id": 1,
        "name": "tri_budget",
        "title": "Triangle Budgets & LOD Ladder",
        "applicable": True,
        "passed": passed,
        "metrics": {
            "lod0_tris": t0,
            "lod1_tris": t1,
            "lod2_tris": t2,
            "budget_lod0": b0,
            "budget_lod1": b1,
            "budget_lod2": b2,
            "collider_name": collider.name if collider else None,
            "collider_tris": col_tris,
        },
        "threshold": f"LOD0<={b0}, LOD1<={b1}, LOD2<={b2}, LOD2<LOD1<LOD0",
        "summary": f"LOD0={t0}/{b0}, LOD1={t1}/{b1}, LOD2={t2}/{b2}",
        "issues": issues,
    }


def gate_02_manifold(lod0, lod1, lod2, qa, style="detailed"):
    max_nm = int(qa.get("non_manifold_max", 0))
    max_loose = int(qa.get("loose_verts_max", 0))
    per_lod = {}
    issues = []

    for label, obj in (("LOD0", lod0), ("LOD1", lod1), ("LOD2", lod2)):
        if obj is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
        loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
        wire_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        q_ratio = round(quads / max(len(bm.faces), 1), 4)
        bm.free()
        per_lod[label] = {
            "non_manifold_edges": nm_edges,
            "loose_verts": loose_verts,
            "wire_edges": wire_edges,
            "quad_ratio": q_ratio,
        }
        if nm_edges > max_nm:
            issues.append(f"{label} has {nm_edges} non-manifold edges (max {max_nm})")
        if loose_verts > max_loose:
            issues.append(f"{label} has {loose_verts} loose verts (max {max_loose})")
        if wire_edges > 0:
            issues.append(f"{label} has {wire_edges} wire edges")

    if lod0 is None:
        issues.append("Mesh_LOD0 missing")
    elif style == "stylized_quad":
        q0 = per_lod.get("LOD0", {}).get("quad_ratio", 0.0)
        if q0 < 0.90:
            issues.append(f"stylized_quad requires LOD0 quad_ratio >= 90.0%, got {q0*100:.1f}%")

    l0 = per_lod.get("LOD0", {"non_manifold_edges": -1, "loose_verts": -1, "quad_ratio": 0.0})
    thresh_str = f"nm<={max_nm}, loose<={max_loose}" + (", quad>=90%" if style == "stylized_quad" else "")
    return {
        "id": 2,
        "name": "manifold_geometry",
        "title": "Manifold Geometry & Quad Ratio",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": per_lod,
        "threshold": thresh_str,
        "summary": f"LOD0 nm={l0['non_manifold_edges']}, loose={l0['loose_verts']}, q={l0['quad_ratio']*100:.1f}%",
        "issues": issues,
    }


def gate_03_face_integrity(lod0, qa):
    min_outward = float(qa.get("outward_normals_min", 0.995))
    max_zero = int(qa.get("zero_area_faces_max", 0))
    if lod0 is None:
        return {
            "id": 3, "name": "face_integrity", "title": "Face Integrity & Outward Normals",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"zero_area<={max_zero}, outward>={min_outward*100:.1f}%",
            "summary": "Mesh_LOD0 missing", "issues": ["Mesh_LOD0 missing"],
        }

    bm = bmesh.new()
    bm.from_mesh(lod0.data)
    bm.transform(lod0.matrix_world)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    zero_area = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    non_contig_edges = sum(1 for e in bm.edges if e.is_manifold and not e.is_contiguous)

    # Triangulate copy for exact signed volume & BVH outward raycast
    bm_tri = bm.copy()
    bmesh.ops.triangulate(bm_tri, faces=bm_tri.faces[:])
    bm_tri.faces.ensure_lookup_table()
    bm_tri.edges.ensure_lookup_table()
    bm_tri.normal_update()

    total_tris = len(bm_tri.faces)
    outward_tris = 0

    # Partition into connected face components
    visited = set()
    components = []
    for f in bm_tri.faces:
        if f.index in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        q.append(nf)
        components.append(comp)

    bvh = None
    for comp in components:
        comp_edges = set()
        for f in comp:
            for e in f.edges:
                comp_edges.add(e)
        is_closed_contig = all(e.is_manifold and e.is_contiguous for e in comp_edges)

        if is_closed_contig:
            # Exact signed volume formula on closed contiguous manifold shell
            signed_vol = 0.0
            for f in comp:
                v0, v1, v2 = f.verts[0].co, f.verts[1].co, f.verts[2].co
                signed_vol += v0.dot(v1.cross(v2)) / 6.0
            if signed_vol > 0.0:
                outward_tris += len(comp)
            # else: all faces in this shell point inward (0 outward)
        else:
            # Non-contiguous or open shell: raycast parity test per face
            if bvh is None:
                bvh = BVHTree.FromBMesh(bm_tri)
            for f in comp:
                center = f.calc_center_median()
                n = f.normal.normalized()
                if n.length < 1e-6:
                    continue
                # Cast 3 slightly jittered rays in hemisphere of n and take majority vote
                ref = Vector((1, 0, 0)) if abs(n.x) < 0.9 else Vector((0, 1, 0))
                t1 = n.cross(ref).normalized()
                t2 = n.cross(t1).normalized()
                dirs = [
                    n,
                    (n + 0.03 * t1 + 0.02 * t2).normalized(),
                    (n - 0.02 * t1 + 0.03 * t2).normalized(),
                ]
                out_votes = 0
                for d in dirs:
                    hits = 0
                    origin = center + d * 1e-4
                    for _ in range(32):
                        loc, _norm, idx, _dist = bvh.ray_cast(origin, d)
                        if loc is None:
                            break
                        hits += 1
                        origin = loc + d * 1e-4
                    if hits % 2 == 0:
                        out_votes += 1
                if out_votes >= 2:
                    outward_tris += 1

    bm.free()
    bm_tri.free()

    outward_ratio = (outward_tris / total_tris) if total_tris > 0 else 0.0
    issues = []
    if zero_area > max_zero:
        issues.append(f"{zero_area} zero-area faces (max {max_zero})")
    if outward_ratio < min_outward:
        issues.append(f"Outward normals {outward_ratio*100:.2f}% < {min_outward*100:.1f}%")
    if non_contig_edges > 0 and outward_ratio < min_outward:
        issues.append(f"{non_contig_edges} non-contiguous winding edges")

    return {
        "id": 3,
        "name": "face_integrity",
        "title": "Face Integrity & Outward Normals",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "zero_area_faces": zero_area,
            "non_contiguous_edges": non_contig_edges,
            "total_tris": total_tris,
            "outward_tris": outward_tris,
            "outward_ratio": round(outward_ratio, 5),
        },
        "threshold": f"zero_area<={max_zero}, outward>={min_outward*100:.1f}%",
        "summary": f"zero_area={zero_area}, outward={outward_ratio*100:.2f}%",
        "issues": issues,
    }


def gate_04_scale_grounding(lod0, lod1, lod2, arm, asset_type, qa):
    tol_z = float(qa.get("grounding_tolerance_m", 0.002))
    tol_xy = float(qa.get("center_tolerance_m", 0.010))
    issues = []

    if lod0 is None:
        return {
            "id": 4, "name": "scale_and_grounding", "title": "Scale, Centering & Grounding",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"minZ ±{tol_z*1000:.0f}mm, centerXY ±{tol_xy*100:.0f}cm, scale (1,1,1)",
            "summary": "Mesh_LOD0 missing", "issues": ["Mesh_LOD0 missing"],
        }

    bmin, bmax = world_bbox(lod0)
    height = bmax.z - bmin.z
    cx = (bmin.x + bmax.x) * 0.5
    cy = (bmin.y + bmax.y) * 0.5
    cz = (bmin.z + bmax.z) * 0.5

    sc = bpy.context.scene
    preserve_origin = bool(sc.get("forge3d_preserve_origin", False))
    pivot_mode = str(sc.get("forge3d_pivot_mode", "bottom"))

    if not preserve_origin:
        if pivot_mode == "center":
            if abs(cz) > tol_xy:
                issues.append(f"center Z = {cz*100:.2f}cm (tolerance ±{tol_xy*100:.1f}cm for center pivot)")
        else:
            if abs(bmin.z) > tol_z:
                issues.append(f"min Z = {bmin.z*1000:.2f}mm (tolerance ±{tol_z*1000:.1f}mm)")
        if abs(cx) > tol_xy or abs(cy) > tol_xy:
            issues.append(f"XY center = ({cx*100:.2f}cm, {cy*100:.2f}cm) (tolerance ±{tol_xy*100:.1f}cm)")

    if is_humanoid_type(asset_type) and not (0.5 <= height <= 3.5):
        issues.append(f"Humanoid height {height:.3f}m out of valid range [0.5, 3.5]m")
    elif height <= 0.01:
        issues.append(f"Degenerate height {height:.4f}m")

    scales = {}
    for o in [lod0, lod1, lod2, arm]:
        if o is None:
            continue
        sc = tuple(round(float(x), 5) for x in o.scale)
        scales[o.name] = sc
        if any(abs(s - 1.0) > 1e-4 for s in o.scale):
            issues.append(f"{o.name} scale {sc} != (1,1,1)")

    thresh_str = (
        "preserve_origin, scale=(1,1,1)" if preserve_origin else
        (f"|centerXYZ|<={tol_xy*100:.0f}cm, scale=(1,1,1)" if pivot_mode == "center" else f"|minZ|<={tol_z*1000:.0f}mm, |centerXY|<={tol_xy*100:.0f}cm, scale=(1,1,1)")
    )
    sum_str = (
        f"H={height:.2f}m, preserve_origin" if preserve_origin else
        (f"H={height:.2f}m, cXYZ=({cx*100:+.1f},{cy*100:+.1f},{cz*100:+.1f})cm" if pivot_mode == "center" else f"H={height:.2f}m, minZ={bmin.z*1000:+.1f}mm, cXY=({cx*100:+.1f},{cy*100:+.1f})cm")
    )
    return {
        "id": 4,
        "name": "scale_and_grounding",
        "title": "Scale, Centering & Grounding",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "pivot_mode": "preserve_origin" if preserve_origin else pivot_mode,
            "min_z_mm": round(bmin.z * 1000.0, 3),
            "center_x_cm": round(cx * 100.0, 3),
            "center_y_cm": round(cy * 100.0, 3),
            "center_z_cm": round(cz * 100.0, 3),
            "height_m": round(height, 4),
            "bbox_min": [round(bmin.x, 4), round(bmin.y, 4), round(bmin.z, 4)],
            "bbox_max": [round(bmax.x, 4), round(bmax.y, 4), round(bmax.z, 4)],
            "scales": scales,
        },
        "threshold": thresh_str,
        "summary": sum_str,
        "issues": issues,
    }


def gate_05_limb_separation(lod0, arm, asset_type):
    if not is_humanoid_type(asset_type):
        return {
            "id": 5, "name": "limb_separation", "title": "Limb Separation (Arms & Legs)",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"type={asset_type}"},
            "threshold": "N/A (humanoid only)", "summary": f"N/A ({asset_type})", "issues": [],
        }

    if lod0 is None:
        return {
            "id": 5, "name": "limb_separation", "title": "Limb Separation (Arms & Legs)",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": "Distinct L/R leg & arm/torso contours", "summary": "Mesh_LOD0 missing",
            "issues": ["Mesh_LOD0 missing"],
        }

    bmin, bmax = world_bbox(lod0)
    H = max(bmax.z - bmin.z, 1e-4)
    W = max(bmax.x - bmin.x, 1e-4)
    issues = []

    # Determine leg slice heights dynamically from rig if present, else standard proportions
    leg_z_fracs = [0.15, 0.25, 0.34]
    crotch_z = bmin.z + 0.44 * H
    if arm is not None:
        lul = arm.data.bones.get("LeftUpperLeg")
        lf = arm.data.bones.get("LeftFoot")
        if lul and lf:
            top_z = (arm.matrix_world @ lul.head_local).z
            bot_z = (arm.matrix_world @ lf.head_local).z
            crotch_z = min(top_z - 0.04 * H, bmin.z + 0.46 * H)
            span = max(crotch_z - bot_z, 0.1 * H)
            leg_z_vals = [bot_z + span * f for f in (0.25, 0.50, 0.72)]
        else:
            leg_z_vals = [bmin.z + H * f for f in leg_z_fracs]
    else:
        leg_z_vals = [bmin.z + H * f for f in leg_z_fracs]

    leg_slices = []
    fused_leg_slices = 0
    for z in leg_z_vals:
        comps = slice_mesh_plane_components(lod0, Vector((0, 0, z)), Vector((0, 0, 1)))
        # Filter tiny noise loops
        sig_comps = []
        for c in comps:
            xs = [p.x for p in c]
            if (max(xs) - min(xs)) > 0.01 * H or len(c) >= 4:
                sig_comps.append((min(xs), max(xs), sum(xs) / len(xs)))
        has_pos = any(cx > 0.015 * H for _, _, cx in sig_comps)
        has_neg = any(cx < -0.015 * H for _, _, cx in sig_comps)
        spanning = any(mn < -0.03 * H and mx > 0.03 * H for mn, mx, _ in sig_comps)
        ok = (len(sig_comps) >= 2) and has_pos and has_neg and (not spanning)
        if not ok:
            fused_leg_slices += 1
        leg_slices.append({
            "z_m": round(z, 3),
            "components": len(sig_comps),
            "spanning_midline": spanning,
            "ok": ok,
        })

    if fused_leg_slices > 0:
        issues.append(f"L/R legs fused or indistinct at {fused_leg_slices}/{len(leg_z_vals)} leg slices")

    # Arm / torso separation check
    # Check torso width at mid-waist (z = 56% H) vs total arm span, AND check vertical slices at mid-upper-arm
    arm_check = {"method": "arm_vertical_and_waist_slice", "ok": True}
    waist_z = bmin.z + 0.56 * H
    waist_comps = slice_mesh_plane_components(lod0, Vector((0, 0, waist_z)), Vector((0, 0, 1)))
    torso_width = 0.0
    if waist_comps:
        # Largest component near x=0 is torso
        torso_comp = min(waist_comps, key=lambda c: abs(sum(p.x for p in c) / len(c)))
        txs = [p.x for p in torso_comp]
        torso_width = max(txs) - min(txs)
    arm_check["waist_torso_width_m"] = round(torso_width, 4)
    arm_check["total_span_m"] = round(W, 4)

    # Check vertical X-slices along left and right upper arms for armpit-to-waist webbing
    arm_webbing_issues = []
    if arm is not None:
        for side_name, bone_name in (("Left", "LeftUpperArm"), ("Right", "RightUpperArm")):
            b = arm.data.bones.get(bone_name)
            if b is None:
                continue
            p_head = arm.matrix_world @ b.head_local
            p_tail = arm.matrix_world @ b.tail_local
            mid_x = p_head.x * 0.45 + p_tail.x * 0.55
            vcomps = slice_mesh_plane_components(lod0, Vector((mid_x, 0, 0)), Vector((1, 0, 0)))
            if vcomps:
                min_arm_z = min(p.z for c in vcomps for p in c)
                arm_check[f"{side_name}_mid_arm_min_z"] = round(min_arm_z, 4)
                # If arm slice drops below waist (crotch + 0.14*H) while bone is T-pose horizontal, webbing exists!
                bone_dir = (p_tail - p_head)
                is_tpose = abs(bone_dir.z) < 0.35 * max(bone_dir.length, 1e-4)
                if is_tpose and min_arm_z < (bmin.z + 0.52 * H):
                    arm_webbing_issues.append(
                        f"{side_name} arm cross-section drops to z={min_arm_z:.3f}m (<52% H), indicating arm/torso webbing"
                    )
            else:
                arm_webbing_issues.append(f"{side_name} arm has no mesh cross-section at x={mid_x:.3f}m")
    else:
        if torso_width > 0.62 * W:
            arm_webbing_issues.append(f"Torso waist width {torso_width:.3f}m > 62% of arm span {W:.3f}m (arms fused?)")

    if arm_webbing_issues:
        arm_check["ok"] = False
        issues.extend(arm_webbing_issues)

    return {
        "id": 5,
        "name": "limb_separation",
        "title": "Limb Separation (Arms & Legs)",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "leg_slices": leg_slices,
            "arm_check": arm_check,
        },
        "threshold": "Distinct L/R legs + separated arms/torso",
        "summary": f"legs_ok={len(leg_z_vals)-fused_leg_slices}/{len(leg_z_vals)}, arms_ok={arm_check['ok']}",
        "issues": issues,
    }


def extract_uv_triangles(mesh_obj):
    """Returns (uv_tris [N,3,2], world_areas [N], uv_areas [N], tri_face_centroids [N,3], tri_vert_indices [N,3])."""
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mesh_obj.matrix_world)
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is None:
        bm.free()
        return None

    # Record original vertex index before triangulation (triangulate preserves verts!)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    n = len(bm.faces)
    uv_tris = np.zeros((n, 3, 2), dtype=np.float32)
    world_areas = np.zeros(n, dtype=np.float64)
    uv_areas = np.zeros(n, dtype=np.float64)
    centroids = np.zeros((n, 3), dtype=np.float32)
    vert_indices = np.zeros((n, 3), dtype=np.int32)

    for i, f in enumerate(bm.faces):
        loops = f.loops
        u0 = loops[0][uv_layer].uv
        u1 = loops[1][uv_layer].uv
        u2 = loops[2][uv_layer].uv
        uv_tris[i, 0] = (u0.x, u0.y)
        uv_tris[i, 1] = (u1.x, u1.y)
        uv_tris[i, 2] = (u2.x, u2.y)
        uv_areas[i] = abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y)) * 0.5
        world_areas[i] = f.calc_area()
        c = f.calc_center_median()
        centroids[i] = (c.x, c.y, c.z)
        vert_indices[i] = (f.verts[0].index, f.verts[1].index, f.verts[2].index)

    bm.free()
    return uv_tris, world_areas, uv_areas, centroids, vert_indices


def gate_06_uv_quality(lod0, uv_data, qa, preserved_trim_uvs=False):
    min_cov = float(qa.get("uv_coverage_min", 0.65))
    max_ov = float(qa.get("uv_overlap_max", 0.02))
    max_zero = int(qa.get("zero_area_uv_tris_max", 0))

    if lod0 is None or uv_data is None:
        return {
            "id": 6, "name": "uv_quality", "title": "UV Coverage, Overlap & Integrity",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"cov>={min_cov*100:.0f}%, overlap<={max_ov*100:.0f}%, zero_uv<={max_zero}",
            "summary": "No active UV map", "issues": ["Mesh_LOD0 has no active UV map"],
        }, None

    uv_tris, _w_areas, uv_areas, _centroids, _vidx = uv_data
    zero_uv = int(np.sum(uv_areas < 1e-9))

    if preserved_trim_uvs:
        oob_v = np.any((uv_tris[:, :, 1] < -0.02) | (uv_tris[:, :, 1] > 1.02), axis=1)
        oob_ratio = float(np.mean(oob_v)) if len(oob_v) else 0.0
        grid = rasterize_uv_triangles(uv_tris, res=512, inset_px=0.35, wrap_u=True)
        covered_px = int(np.count_nonzero(grid > 0))
        uv_coverage = covered_px / float(512 * 512)
        uv_overlap = 0.0
        issues = []
        if zero_uv > max_zero:
            issues.append(f"{zero_uv} zero-area UV triangles (max {max_zero})")
        if oob_ratio > 0.02:
            issues.append(f"{oob_ratio*100:.1f}% trim UV triangles outside V=[0,1]")
        return {
            "id": 6,
            "name": "uv_quality",
            "title": "UV Coverage, Overlap & Integrity",
            "applicable": True,
            "passed": len(issues) == 0,
            "metrics": {
                "preserved_trim_uvs": True,
                "uv_coverage": round(uv_coverage, 4),
                "uv_area_sum": round(float(np.sum(uv_areas)), 4),
                "uv_overlap": 0.0,
                "zero_area_uv_tris": zero_uv,
                "oob_tri_ratio": round(oob_ratio, 4),
            },
            "threshold": f"trim V in [0,1], zero_uv<={max_zero}",
            "summary": f"trim cov={uv_coverage*100:.1f}%, zero={zero_uv}",
            "issues": issues,
        }, grid

    oob = np.any((uv_tris < -0.01) | (uv_tris > 1.01), axis=(1, 2))
    oob_ratio = float(np.mean(oob)) if len(oob) else 0.0

    grid = rasterize_uv_triangles(uv_tris, res=512, inset_px=0.35)
    covered_px = int(np.count_nonzero(grid > 0))
    overlap_px = int(np.count_nonzero(grid > 1))
    raster_cov = covered_px / float(512 * 512)
    area_cov = float(np.sum(uv_areas))
    # Use the more accurate of raster vs exact UV area sum capped at non-overlapping coverage
    uv_coverage = max(raster_cov, min(area_cov, raster_cov + 0.015))
    uv_overlap = (overlap_px / float(covered_px)) if covered_px > 0 else 0.0

    issues = []
    if uv_coverage < min_cov:
        issues.append(f"UV coverage {uv_coverage*100:.1f}% < {min_cov*100:.0f}%")
    if uv_overlap > max_ov:
        issues.append(f"UV overlap {uv_overlap*100:.2f}% > {max_ov*100:.1f}%")
    if zero_uv > max_zero:
        issues.append(f"{zero_uv} zero-area UV triangles (max {max_zero})")
    if oob_ratio > 0.02:
        issues.append(f"{oob_ratio*100:.1f}% UV triangles outside [0,1]")

    res = {
        "id": 6,
        "name": "uv_quality",
        "title": "UV Coverage, Overlap & Integrity",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "uv_coverage": round(uv_coverage, 4),
            "uv_area_sum": round(area_cov, 4),
            "uv_overlap": round(uv_overlap, 5),
            "zero_area_uv_tris": zero_uv,
            "oob_tri_ratio": round(oob_ratio, 4),
        },
        "threshold": f"cov>={min_cov*100:.0f}%, overlap<={max_ov*100:.0f}%, zero_uv<={max_zero}",
        "summary": f"cov={uv_coverage*100:.1f}%, ov={uv_overlap*100:.2f}%, zero={zero_uv}",
        "issues": issues,
    }
    return res, grid


def gate_07_head_texel_priority(lod0, arm, uv_data, asset_type, qa):
    min_ratio = float(qa.get("head_texel_ratio_min", 1.8))
    if not is_humanoid_type(asset_type):
        return {
            "id": 7, "name": "head_texel_priority", "title": "Head UV Texel Priority",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"type={asset_type}"},
            "threshold": "N/A (humanoid only)", "summary": f"N/A ({asset_type})", "issues": [],
        }

    if lod0 is None or uv_data is None:
        return {
            "id": 7, "name": "head_texel_priority", "title": "Head UV Texel Priority",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"head/body texel density >= {min_ratio:.1f}x",
            "summary": "Missing LOD0/UV", "issues": ["Missing LOD0 or UV data"],
        }

    _uv_tris, w_areas, uv_areas, centroids, vidx = uv_data
    bmin, bmax = world_bbox(lod0)
    H = max(bmax.z - bmin.z, 1e-4)

    # Identify head triangles using Head bone Z cutoff (or top 14% height fallback)
    head_z_cut = bmin.z + 0.855 * H
    if arm is not None:
        head_bone = arm.data.bones.get("Head")
        neck_bone = arm.data.bones.get("Neck")
        if head_bone is not None:
            head_z_cut = (arm.matrix_world @ head_bone.head_local).z
        elif neck_bone is not None:
            head_z_cut = (arm.matrix_world @ neck_bone.tail_local).z

    head_mask = centroids[:, 2] >= head_z_cut
    # Also include triangles whose vertices are predominantly weighted to Head bone
    vg_head = lod0.vertex_groups.get("Head")
    if vg_head is not None:
        head_vg_idx = vg_head.index
        head_verts = set()
        for v in lod0.data.vertices:
            for g in v.groups:
                if g.group == head_vg_idx and g.weight >= 0.5:
                    head_verts.add(v.index)
        if head_verts:
            for i in range(len(vidx)):
                if int(vidx[i, 0]) in head_verts and int(vidx[i, 1]) in head_verts and int(vidx[i, 2]) in head_verts:
                    head_mask[i] = True

    body_mask = ~head_mask
    head_w = float(np.sum(w_areas[head_mask]))
    head_uv = float(np.sum(uv_areas[head_mask]))
    body_w = float(np.sum(w_areas[body_mask]))
    body_uv = float(np.sum(uv_areas[body_mask]))

    if head_w <= 1e-8 or body_w <= 1e-8 or body_uv <= 1e-10:
        return {
            "id": 7, "name": "head_texel_priority", "title": "Head UV Texel Priority",
            "applicable": True, "passed": False, "metrics": {"head_tris": int(np.sum(head_mask))},
            "threshold": f"ratio >= {min_ratio:.1f}x", "summary": "Could not separate head/body",
            "issues": ["Could not compute head/body UV area"],
        }

    head_area_density = head_uv / head_w
    body_area_density = body_uv / body_w
    area_ratio = head_area_density / max(body_area_density, 1e-12)
    linear_ratio = math.sqrt(max(area_ratio, 0.0))

    # Linear texel density (px/m) is the standard game-art metric; pass if linear_ratio >= min_ratio
    passed = linear_ratio >= min_ratio
    issues = [] if passed else [
        f"Head linear texel ratio {linear_ratio:.2f}x < {min_ratio:.1f}x (area ratio {area_ratio:.2f}x)"
    ]
    return {
        "id": 7,
        "name": "head_texel_priority",
        "title": "Head UV Texel Priority",
        "applicable": True,
        "passed": passed,
        "metrics": {
            "linear_texel_ratio": round(linear_ratio, 3),
            "area_texel_ratio": round(area_ratio, 3),
            "head_tris": int(np.sum(head_mask)),
            "body_tris": int(np.sum(body_mask)),
            "head_z_cut_m": round(head_z_cut, 4),
        },
        "threshold": f"linear_ratio >= {min_ratio:.1f}x",
        "summary": f"{linear_ratio:.2f}x linear ({area_ratio:.2f}x area)",
        "issues": issues,
    }


def load_image_rgba_np(path):
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    # Blender image pixels are bottom-to-top (UV v=0 at row 0), matching UV rasterizer directly!
    arr = arr.reshape((h, w, 4))
    return arr, w, h


def gate_08_and_09_textures(uv_data, tex_dir, style, qa, preserved_trim_uvs=False):
    ray_miss_max = float(qa.get("ray_miss_max", 0.001))
    mean_b_min = float(qa.get("normal_mean_b_min", 0.75))
    var_min = float(qa.get("normal_variance_min", 0.004))

    albedo_path = find_texture_file(tex_dir, ["albedo.png", "trim_albedo.png", "basecolor.png", "diffuse.png", "color.png"])
    normal_path = find_texture_file(tex_dir, ["normal.png", "trim_normal.png", "normal_opengl.png", "normals.png"])
    mask_path = find_texture_file(tex_dir, ["mask_orm.png", "orm.png", "trim_orm.png", "mask.png", "metallic_smoothness.png"])

    g8_issues = []
    g9_issues = []
    g8_metrics = {"albedo_path": albedo_path, "normal_path": normal_path, "mask_path": mask_path}
    g9_metrics = {"style": style, "normal_path": normal_path}

    if uv_data is None:
        g8_issues.append("No UV data on Mesh_LOD0")
        g9_issues.append("No UV data on Mesh_LOD0")
        g8 = {
            "id": 8, "name": "bake_artifact_scan", "title": "Bake Artifact & Ray-Miss Scan",
            "applicable": True, "passed": False, "metrics": g8_metrics,
            "threshold": f"ray_miss < {ray_miss_max*100:.2f}%", "summary": "No UV data", "issues": g8_issues,
        }
        g9 = {
            "id": 9, "name": "normal_map_validity", "title": "Normal Map Validity (OpenGL +Y)",
            "applicable": True, "passed": False, "metrics": g9_metrics,
            "threshold": f"meanB > {mean_b_min:.2f}", "summary": "No UV data", "issues": g9_issues,
        }
        return g8, g9, (albedo_path, normal_path, mask_path)

    uv_tris = uv_data[0]
    mask_cache = {}

    def get_uv_mask(res_w, res_h):
        if res_w == res_h and res_w in mask_cache:
            return mask_cache[res_w]
        # Inset by 1.2px so only strictly interior island pixels are scanned (avoids AA border noise)
        res = min(res_w, res_h)
        grid = rasterize_uv_triangles(uv_tris, res=res, inset_px=1.2, wrap_u=preserved_trim_uvs)
        m = grid > 0
        if res_w == res_h:
            mask_cache[res_w] = m
        return m

    # Albedo check
    albedo_bad_ratio = None
    if albedo_path is None:
        g8_issues.append("albedo.png missing in tex-dir")
    else:
        alb, w, h = load_image_rgba_np(albedo_path)
        uv_mask = get_uv_mask(w, h)
        if uv_mask.shape != (h, w):
            # Resize mask via nearest indexing if non-square
            ys = np.linspace(0, uv_mask.shape[0] - 1, h).astype(np.int32)
            xs = np.linspace(0, uv_mask.shape[1] - 1, w).astype(np.int32)
            uv_mask = uv_mask[np.ix_(ys, xs)]
        n_px = int(np.count_nonzero(uv_mask))
        if n_px == 0:
            g8_issues.append("UV mask has 0 interior pixels on albedo.png")
        else:
            px = alb[uv_mask]
            # Pure black / near-zero ray-miss or invalid alpha/NaN
            bad = (
                ((px[:, 0] <= 2.0 / 255.0) & (px[:, 1] <= 2.0 / 255.0) & (px[:, 2] <= 2.0 / 255.0))
                | (px[:, 3] < 0.5)
                | np.any(~np.isfinite(px), axis=1)
            )
            albedo_bad_ratio = float(np.count_nonzero(bad)) / float(n_px)
            g8_metrics["albedo_res"] = [w, h]
            g8_metrics["albedo_island_px"] = n_px
            g8_metrics["albedo_ray_miss_ratio"] = round(albedo_bad_ratio, 6)
            if albedo_bad_ratio >= ray_miss_max:
                g8_issues.append(f"albedo.png black/ray-miss pixels {albedo_bad_ratio*100:.3f}% >= {ray_miss_max*100:.2f}%")

    # Normal map check (both Gate 8 ray-miss and Gate 9 OpenGL +Y validity)
    normal_bad_ratio = None
    mean_b = None
    rg_std = None
    if normal_path is None:
        if style == "detailed":
            g8_issues.append("normal.png missing in detailed mode")
            g9_issues.append("normal.png missing in detailed mode")
        else:
            g9_metrics["note"] = f"normal.png optional in {style} mode"
    else:
        nrm, w, h = load_image_rgba_np(normal_path)
        uv_mask = get_uv_mask(w, h)
        if uv_mask.shape != (h, w):
            ys = np.linspace(0, uv_mask.shape[0] - 1, h).astype(np.int32)
            xs = np.linspace(0, uv_mask.shape[1] - 1, w).astype(np.int32)
            uv_mask = uv_mask[np.ix_(ys, xs)]
        n_px = int(np.count_nonzero(uv_mask))
        if n_px == 0:
            g8_issues.append("UV mask has 0 interior pixels on normal.png")
            g9_issues.append("UV mask has 0 interior pixels on normal.png")
        else:
            px = nrm[uv_mask]
            # Decode tangent-space vector
            vec = px[:, :3] * 2.0 - 1.0
            vlen = np.linalg.norm(vec, axis=1)
            bad = (
                (px[:, 2] < 0.05)
                | ((px[:, 0] < 0.02) & (px[:, 1] < 0.02) & (px[:, 2] < 0.02))
                | (vlen < 0.45)
                | np.any(~np.isfinite(px), axis=1)
            )
            normal_bad_ratio = float(np.count_nonzero(bad)) / float(n_px)
            g8_metrics["normal_res"] = [w, h]
            g8_metrics["normal_ray_miss_ratio"] = round(normal_bad_ratio, 6)
            if normal_bad_ratio >= ray_miss_max:
                g8_issues.append(f"normal.png ray-miss/invalid pixels {normal_bad_ratio*100:.3f}% >= {ray_miss_max*100:.2f}%")

            mean_r = float(np.mean(px[:, 0]))
            mean_g = float(np.mean(px[:, 1]))
            mean_b = float(np.mean(px[:, 2]))
            rg_std = float(np.std(px[:, 0]) + np.std(px[:, 1]))
            g9_metrics.update({
                "mean_r": round(mean_r, 4),
                "mean_g": round(mean_g, 4),
                "mean_b": round(mean_b, 4),
                "rg_std_sum": round(rg_std, 5),
            })
            if mean_b <= mean_b_min:
                g9_issues.append(f"normal.png mean B={mean_b:.3f} <= {mean_b_min:.2f} (not valid tangent-space OpenGL +Y)")
            if style == "detailed" and rg_std < var_min:
                g9_issues.append(f"normal.png appears blank/flat in detailed mode (stdR+stdG={rg_std:.5f} < {var_min})")

    alb_str = f"{albedo_bad_ratio*100:.3f}%" if albedo_bad_ratio is not None else "N/A"
    nrm_str = f"{normal_bad_ratio*100:.3f}%" if normal_bad_ratio is not None else "N/A"
    g8 = {
        "id": 8,
        "name": "bake_artifact_scan",
        "title": "Bake Artifact & Ray-Miss Scan",
        "applicable": True,
        "passed": len(g8_issues) == 0,
        "metrics": g8_metrics,
        "threshold": f"albedo & normal ray-miss < {ray_miss_max*100:.2f}%",
        "summary": f"albedo={alb_str}, normal={nrm_str}",
        "issues": g8_issues,
    }

    g9_applicable = (style == "detailed") or (normal_path is not None)
    g9_sum = (
        f"meanB={mean_b:.3f}, stdRG={rg_std:.4f}"
        if mean_b is not None
        else (f"N/A ({style}, no normal map)" if not g9_applicable else "Missing normal.png")
    )
    g9 = {
        "id": 9,
        "name": "normal_map_validity",
        "title": "Normal Map Validity (OpenGL +Y)",
        "applicable": g9_applicable,
        "passed": (len(g9_issues) == 0) if g9_applicable else True,
        "metrics": g9_metrics,
        "threshold": f"meanB>{mean_b_min:.2f}" + (f", stdRG>={var_min}" if style == "detailed" else ""),
        "summary": g9_sum,
        "issues": g9_issues,
    }
    return g8, g9, (albedo_path, normal_path, mask_path)


def gate_10_bone_cap(arm, asset_type, qa):
    max_stylized = int(qa.get("max_bones_stylized", 28))
    max_fingers = int(qa.get("max_bones_fingers", 55))

    if arm is None:
        if asset_type == "prop":
            return {
                "id": 10, "name": "mobile_bone_cap", "title": "Mobile Bone Count Cap",
                "applicable": True, "passed": True,
                "metrics": {"total_bones": 0, "deform_bones": 0, "static_mesh": True},
                "threshold": "0 bones (static) or <= cap",
                "summary": "PASS (static mesh — 0 bones)", "issues": [],
            }
        return {
            "id": 10, "name": "mobile_bone_cap", "title": "Mobile Bone Count Cap",
            "applicable": True, "passed": False, "metrics": {"bone_count": 0},
            "threshold": f"<={max_stylized} (or <={max_fingers} w/ fingers)",
            "summary": "No Armature found", "issues": ["No Armature object found"],
        }

    bones = list(arm.data.bones)
    deform_bones = [b for b in bones if b.use_deform]
    total_bones = len(bones)
    deform_count = len(deform_bones)
    finger_keywords = ("thumb", "index", "middle", "ring", "little", "pinky", "finger")
    has_fingers = any(any(k in b.name.lower() for k in finger_keywords) for b in bones)
    cap = max_fingers if has_fingers else max_stylized

    issues = []
    if total_bones == 0:
        issues.append("Armature has 0 bones")
    if total_bones > cap:
        issues.append(f"Bone count {total_bones} > mobile cap {cap} (has_fingers={has_fingers})")

    return {
        "id": 10,
        "name": "mobile_bone_cap",
        "title": "Mobile Bone Count Cap",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "total_bones": total_bones,
            "deform_bones": deform_count,
            "has_fingers": has_fingers,
            "cap": cap,
            "bone_names": [b.name for b in bones],
        },
        "threshold": f"<= {cap} bones",
        "summary": f"{total_bones} bones ({deform_count} deform) / cap {cap}",
        "issues": issues,
    }


def gate_11_skin_cap(lod0, lod1, lod2, arm, qa, asset_type="humanoid"):
    max_inf = int(qa.get("max_weights_per_vert", 4))
    sum_tol = float(qa.get("weight_sum_tolerance", 0.001))

    if arm is None:
        if asset_type == "prop":
            dangling = [
                lbl for lbl, o in (("LOD0", lod0), ("LOD1", lod1), ("LOD2", lod2))
                if o is not None and any(m.type == "ARMATURE" for m in o.modifiers)
            ]
            issues_st = [f"{lbl} has Armature modifier without Armature" for lbl in dangling]
            return {
                "id": 11, "name": "mobile_skin_cap", "title": "Mobile Skin Weights (<=4/vert)",
                "applicable": True, "passed": len(issues_st) == 0,
                "metrics": {"static_mesh": True, "dangling_armature_mods": dangling},
                "threshold": "0 bones (static) or <=4 inf/vert",
                "summary": "PASS (static mesh — 0 bones)" if not issues_st else "Dangling Armature modifier",
                "issues": issues_st,
            }
        return {
            "id": 11, "name": "mobile_skin_cap", "title": "Mobile Skin Weights (<=4/vert)",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"<={max_inf} inf/vert, 0 unweighted, sum=1.0±{sum_tol}",
            "summary": "No Armature", "issues": ["No Armature object found"],
        }

    bone_names = {b.name for b in arm.data.bones if b.use_deform}
    if not bone_names:
        bone_names = {b.name for b in arm.data.bones}

    per_lod = {}
    issues = []

    for label, obj in (("LOD0", lod0), ("LOD1", lod1), ("LOD2", lod2)):
        if obj is None:
            continue
        has_arm_mod = any(m.type == "ARMATURE" and m.object == arm for m in obj.modifiers)
        if not has_arm_mod:
            issues.append(f"{label} missing Armature modifier targeting {arm.name}")

        bone_vg_indices = {vg.index for vg in obj.vertex_groups if vg.name in bone_names}
        worst_inf = 0
        over_cap = 0
        unweighted = 0
        bad_sum = 0
        max_sum_err = 0.0

        for v in obj.data.vertices:
            ws = [g.weight for g in v.groups if g.group in bone_vg_indices and g.weight > 1e-6]
            c = len(ws)
            if c > worst_inf:
                worst_inf = c
            if c > max_inf:
                over_cap += 1
            if c == 0:
                unweighted += 1
            else:
                s = sum(ws)
                err = abs(s - 1.0)
                if err > max_sum_err:
                    max_sum_err = err
                if err > sum_tol:
                    bad_sum += 1

        per_lod[label] = {
            "has_armature_modifier": has_arm_mod,
            "max_influences": worst_inf,
            "verts_over_cap": over_cap,
            "unweighted_verts": unweighted,
            "bad_sum_verts": bad_sum,
            "max_sum_err": round(max_sum_err, 6),
        }
        if over_cap > 0:
            issues.append(f"{label}: {over_cap} verts exceed {max_inf} bone weights (max {worst_inf})")
        if unweighted > 0:
            issues.append(f"{label}: {unweighted} unweighted verts")
        if bad_sum > 0:
            issues.append(f"{label}: {bad_sum} verts have weight sum outside 1.0±{sum_tol} (max err {max_sum_err:.4f})")

    l0 = per_lod.get("LOD0", {"max_influences": 0, "unweighted_verts": -1, "bad_sum_verts": -1})
    return {
        "id": 11,
        "name": "mobile_skin_cap",
        "title": "Mobile Skin Weights (<=4/vert)",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": per_lod,
        "threshold": f"<={max_inf} inf, 0 unwt, sum 1.0±{sum_tol}",
        "summary": f"max_inf={l0['max_influences']}, unwt={l0['unweighted_verts']}, bad_sum={l0['bad_sum_verts']}",
        "issues": issues,
    }


def gate_12_unity_humanoid(arm, asset_type, qa):
    max_arm_deg = float(qa.get("tpose_arm_angle_max_deg", 8.0))
    need_humanoid = is_humanoid_type(asset_type) or (asset_type == "clothes" and has_humanoid_rig(arm))
    if not need_humanoid:
        return {
            "id": 12, "name": "unity_humanoid_avatar", "title": "Unity Humanoid Avatar Compliance",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"type={asset_type}"},
            "threshold": "N/A (humanoid only)", "summary": f"N/A ({asset_type})", "issues": [],
        }

    if arm is None:
        return {
            "id": 12, "name": "unity_humanoid_avatar", "title": "Unity Humanoid Avatar Compliance",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"15 Mecanim bones, valid chains, T-pose arms ±{max_arm_deg:.0f}°",
            "summary": "No Armature", "issues": ["No Armature object found"],
        }

    bones = arm.data.bones
    missing = [b for b in MANDATORY_HUMANOID_BONES if b not in bones]
    issues = []
    if missing:
        issues.append(f"Missing mandatory Mecanim bones: {', '.join(missing)}")

    # Check parent chains
    chain_errors = []
    for child_name, req_anc in HUMANOID_ANCESTOR_RULES.items():
        if child_name not in bones or req_anc not in bones:
            continue
        cur = bones[child_name].parent
        found = False
        while cur is not None:
            if cur.name == req_anc:
                found = True
                break
            cur = cur.parent
        if not found:
            chain_errors.append(f"{child_name} does not descend from {req_anc}")
    if chain_errors:
        issues.extend(chain_errors)

    # Check anatomical Left (+X) / Right (-X) placement when facing -Y
    lr_checks = {}
    for lname, rname in (("LeftUpperArm", "RightUpperArm"), ("LeftUpperLeg", "RightUpperLeg")):
        if lname in bones and rname in bones:
            lx = (arm.matrix_world @ bones[lname].head_local).x
            rx = (arm.matrix_world @ bones[rname].head_local).x
            lr_checks[lname] = round(lx, 4)
            lr_checks[rname] = round(rx, 4)
            if lx <= 0.0 or rx >= 0.0:
                issues.append(f"L/R bone X sign invalid for -Y forward: {lname}.x={lx:.3f}, {rname}.x={rx:.3f} (expected L>0, R<0)")

    # Check T-pose arms within ±8 deg of horizontal
    arm_angles = {}
    for bname in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm"):
        if bname in bones:
            b = bones[bname]
            p0 = arm.matrix_world @ b.head_local
            p1 = arm.matrix_world @ b.tail_local
            v = p1 - p0
            horiz = math.hypot(v.x, v.y)
            deg = math.degrees(math.atan2(v.z, max(horiz, 1e-6)))
            arm_angles[bname] = round(deg, 2)
            if abs(deg) > max_arm_deg:
                issues.append(f"{bname} T-pose angle {deg:+.1f}° exceeds ±{max_arm_deg:.0f}°")

    worst_arm = max((abs(a) for a in arm_angles.values()), default=0.0)
    return {
        "id": 12,
        "name": "unity_humanoid_avatar",
        "title": "Unity Humanoid Avatar Compliance",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "mandatory_found": len(MANDATORY_HUMANOID_BONES) - len(missing),
            "mandatory_total": len(MANDATORY_HUMANOID_BONES),
            "missing_bones": missing,
            "chain_errors": chain_errors,
            "lr_x_positions": lr_checks,
            "tpose_arm_angles_deg": arm_angles,
            "worst_arm_angle_deg": round(worst_arm, 2),
        },
        "threshold": f"{len(MANDATORY_HUMANOID_BONES)}/{len(MANDATORY_HUMANOID_BONES)} Mecanim bones, chains OK, arms ±{max_arm_deg:.0f}°",
        "summary": f"{len(MANDATORY_HUMANOID_BONES)-len(missing)}/{len(MANDATORY_HUMANOID_BONES)} bones, max_arm={worst_arm:.1f}°",
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Pose Helpers (Roll-Independent World/Armature-Space Rotations)
# ---------------------------------------------------------------------------

def reset_armature_pose(arm):
    if arm is None:
        return
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))
    bpy.context.view_layer.update()


def set_bone_armature_rotation(arm, bone_name, axis_angles):
    """
    Applies a sequence of (axis_vec3, degrees) rotations expressed in Armature space
    (facing -Y, +Z up, +X character Left) converted cleanly into the bone's local pose space
    so it is 100% invariant to arbitrary Blender bone rolls.
    """
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    q_arm = Quaternion((1.0, 0.0, 0.0, 0.0))
    for axis, deg in axis_angles:
        q_step = Quaternion(Vector(axis).normalized(), math.radians(deg))
        q_arm = q_step @ q_arm
    r_rest = pb.bone.matrix_local.to_quaternion()
    q_local = (r_rest.inverted() @ q_arm @ r_rest).normalized()
    pb.rotation_quaternion = q_local


def apply_humanoid_stress_pose(arm, pose_id):
    reset_armature_pose(arm)
    if pose_id == "1_tpose":
        pass
    elif pose_id == "2_idle":
        # Arms lowered down by sides (-Y forward -> +Y rotates Left arm down, -Y rotates Right arm down)
        set_bone_armature_rotation(arm, "LeftUpperArm", [((0, 1, 0), 72.0), ((0, 0, 1), -8.0)])
        set_bone_armature_rotation(arm, "RightUpperArm", [((0, 1, 0), -72.0), ((0, 0, 1), 8.0)])
        set_bone_armature_rotation(arm, "LeftLowerArm", [((0, 0, 1), -15.0)])
        set_bone_armature_rotation(arm, "RightLowerArm", [((0, 0, 1), 15.0)])
    elif pose_id == "3_overhead":
        # Arms raised overhead cheer
        set_bone_armature_rotation(arm, "LeftUpperArm", [((0, 1, 0), -62.0)])
        set_bone_armature_rotation(arm, "RightUpperArm", [((0, 1, 0), 62.0)])
        set_bone_armature_rotation(arm, "LeftLowerArm", [((0, 1, 0), -18.0)])
        set_bone_armature_rotation(arm, "RightLowerArm", [((0, 1, 0), 18.0)])
        set_bone_armature_rotation(arm, "Head", [((1, 0, 0), -10.0)])
    elif pose_id == "4_squat":
        # Deep 90-degree squat
        set_bone_armature_rotation(arm, "LeftUpperLeg", [((1, 0, 0), -90.0)])
        set_bone_armature_rotation(arm, "RightUpperLeg", [((1, 0, 0), -90.0)])
        set_bone_armature_rotation(arm, "LeftLowerLeg", [((1, 0, 0), 90.0)])
        set_bone_armature_rotation(arm, "RightLowerLeg", [((1, 0, 0), 90.0)])
        set_bone_armature_rotation(arm, "Spine", [((1, 0, 0), 15.0)])
        set_bone_armature_rotation(arm, "LeftUpperArm", [((0, 1, 0), 45.0), ((0, 0, 1), -55.0)])
        set_bone_armature_rotation(arm, "RightUpperArm", [((0, 1, 0), -45.0), ((0, 0, 1), 55.0)])
        set_bone_armature_rotation(arm, "LeftLowerArm", [((0, 0, 1), -25.0)])
        set_bone_armature_rotation(arm, "RightLowerArm", [((0, 0, 1), 25.0)])
    elif pose_id == "5_stride":
        # High run stride
        set_bone_armature_rotation(arm, "LeftUpperLeg", [((1, 0, 0), -55.0)])
        set_bone_armature_rotation(arm, "LeftLowerLeg", [((1, 0, 0), 40.0)])
        set_bone_armature_rotation(arm, "RightUpperLeg", [((1, 0, 0), 45.0)])
        set_bone_armature_rotation(arm, "RightLowerLeg", [((1, 0, 0), 65.0)])
        set_bone_armature_rotation(arm, "LeftUpperArm", [((0, 1, 0), 65.0), ((0, 0, 1), 32.0)])
        set_bone_armature_rotation(arm, "LeftLowerArm", [((0, 0, 1), -70.0)])
        set_bone_armature_rotation(arm, "RightUpperArm", [((0, 1, 0), -65.0), ((0, 0, 1), 45.0)])
        set_bone_armature_rotation(arm, "RightLowerArm", [((0, 0, 1), 75.0)])
        set_bone_armature_rotation(arm, "Spine", [((1, 0, 0), 10.0)])
    elif pose_id == "6_twist":
        # Spine twist + head turn
        set_bone_armature_rotation(arm, "Spine", [((0, 0, 1), 20.0)])
        set_bone_armature_rotation(arm, "Chest", [((0, 0, 1), 25.0)])
        set_bone_armature_rotation(arm, "Head", [((0, 0, 1), 35.0), ((0, 1, 0), 12.0)])
        set_bone_armature_rotation(arm, "LeftUpperArm", [((0, 1, 0), 55.0)])
        set_bone_armature_rotation(arm, "RightUpperArm", [((0, 1, 0), -55.0)])
    bpy.context.view_layer.update()


def apply_creature_stress_pose(arm, pose_id):
    """Generic deformation stress poses for non-humanoid creatures (quadrupeds/monsters)."""
    reset_armature_pose(arm)
    if pose_id == "1_tpose":
        return
    bones = list(arm.data.bones)
    root_bones = [b for b in bones if b.parent is None]
    child_bones = [b for b in bones if b.parent is not None]
    angles = {
        "2_idle": (15.0, 0.0),
        "3_overhead": (-25.0, 10.0),
        "4_squat": (35.0, -25.0),
        "5_stride": (-35.0, 35.0),
        "6_twist": (0.0, 30.0),
    }
    ax, az = angles.get(pose_id, (20.0, 0.0))
    for i, b in enumerate(child_bones):
        sign = 1.0 if (i % 2 == 0) else -1.0
        # Bend alternating child bones moderately to test skinning integrity
        if b.parent in root_bones or len(b.children) > 0:
            set_bone_armature_rotation(arm, b.name, [((1, 0, 0), ax * sign * 0.6), ((0, 0, 1), az * 0.35)])
    bpy.context.view_layer.update()


def evaluate_mesh_world_verts(mesh_obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    n = len(eval_mesh.vertices)
    coords = np.empty(n * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n, 3))
    mat = np.array(eval_obj.matrix_world, dtype=np.float32)
    world = coords @ mat[:3, :3].T + mat[:3, 3]
    eval_obj.to_mesh_clear()
    return world


def gate_13_six_pose_stress(lod0, arm, asset_type, qa):
    max_stretch_cap = float(qa.get("max_edge_stretch", 2.2))

    clothes_rigged = (asset_type == "clothes" and has_humanoid_rig(arm))
    if asset_type == "prop" or (asset_type == "clothes" and not clothes_rigged):
        return {
            "id": 13, "name": "six_pose_deformation", "title": "6-Pose Deformation Stress Test",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"{asset_type} (rigid)"},
            "threshold": f"N/A ({asset_type})", "summary": f"N/A (rigid {asset_type})", "issues": [],
        }, {}

    if lod0 is None or arm is None:
        return {
            "id": 13, "name": "six_pose_deformation", "title": "6-Pose Deformation Stress Test",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"max_edge_stretch <= {max_stretch_cap:.2f}x",
            "summary": "Missing LOD0 or Armature", "issues": ["Missing LOD0 or Armature"],
        }, {}

    reset_armature_pose(arm)
    rest_verts = evaluate_mesh_world_verts(lod0)

    edges = np.array([(e.vertices[0], e.vertices[1]) for e in lod0.data.edges], dtype=np.int32)
    if len(edges) == 0:
        return {
            "id": 13, "name": "six_pose_deformation", "title": "6-Pose Deformation Stress Test",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"max_edge_stretch <= {max_stretch_cap:.2f}x",
            "summary": "Mesh has 0 edges", "issues": ["Mesh_LOD0 has 0 edges"],
        }, {}

    rest_lens = np.linalg.norm(rest_verts[edges[:, 1]] - rest_verts[edges[:, 0]], axis=1)
    valid_edge_mask = rest_lens >= 1e-4

    poses = [
        ("1_tpose", "1. T-Pose"),
        ("2_idle", "2. Idle"),
        ("3_overhead", "3. Overhead"),
        ("4_squat", "4. 90° Squat"),
        ("5_stride", "5. Run Stride"),
        ("6_twist", "6. Twist+Turn"),
    ]

    pose_metrics = {}
    pose_bad_verts = {}  # pose_id -> set of vertex indices exceeding stretch cap (for visual highlight)
    global_max = 1.0
    global_p999 = 1.0
    worst_pose = "1_tpose"
    issues = []

    use_humanoid_poses = is_humanoid_type(asset_type) or clothes_rigged
    for pid, plabel in poses:
        if use_humanoid_poses:
            apply_humanoid_stress_pose(arm, pid)
        else:
            apply_creature_stress_pose(arm, pid)

        def_verts = evaluate_mesh_world_verts(lod0)
        def_lens = np.linalg.norm(def_verts[edges[:, 1]] - def_verts[edges[:, 0]], axis=1)
        ratios = np.ones(len(edges), dtype=np.float32)
        ratios[valid_edge_mask] = def_lens[valid_edge_mask] / rest_lens[valid_edge_mask]

        vr = ratios[valid_edge_mask]
        p_max = float(np.max(vr)) if len(vr) else 1.0
        p_p999 = float(np.percentile(vr, 99.9)) if len(vr) else 1.0
        p_p99 = float(np.percentile(vr, 99.0)) if len(vr) else 1.0
        over_idx = np.where((ratios > max_stretch_cap) & valid_edge_mask)[0]
        over_cnt = int(len(over_idx))

        bad_vs = set()
        for ei in over_idx:
            bad_vs.add(int(edges[ei, 0]))
            bad_vs.add(int(edges[ei, 1]))
        pose_bad_verts[pid] = bad_vs

        # Diagnostics for worst edge
        worst_ei = int(np.argmax(ratios))
        wv0, wv1 = int(edges[worst_ei, 0]), int(edges[worst_ei, 1])
        wpos = ((rest_verts[wv0] + rest_verts[wv1]) * 0.5).tolist()

        pose_metrics[pid] = {
            "label": plabel,
            "max_stretch": round(p_max, 3),
            "p999_stretch": round(p_p999, 3),
            "p99_stretch": round(p_p99, 3),
            "edges_over_cap": over_cnt,
            "worst_edge_rest_pos": [round(float(x), 3) for x in wpos],
            "passed": p_max <= max_stretch_cap,
        }
        if p_max > global_max:
            global_max = p_max
            worst_pose = pid
        if p_p999 > global_p999:
            global_p999 = p_p999
        if p_max > max_stretch_cap:
            issues.append(
                f"{plabel}: max stretch {p_max:.2f}x > {max_stretch_cap:.2f}x "
                f"(p99.9={p_p999:.2f}x, {over_cnt} edges, worst@{[round(x,2) for x in wpos]})"
            )

    reset_armature_pose(arm)
    return {
        "id": 13,
        "name": "six_pose_deformation",
        "title": "6-Pose Deformation Stress Test",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "global_max_stretch": round(global_max, 3),
            "global_p999_stretch": round(global_p999, 3),
            "worst_pose": worst_pose,
            "poses": pose_metrics,
        },
        "threshold": f"max_stretch <= {max_stretch_cap:.2f}x",
        "summary": f"max={global_max:.2f}x ({worst_pose}), p99.9={global_p999:.2f}x",
        "issues": issues,
    }, pose_bad_verts


def gate_14_cross_leg_bleed(lod0, arm, asset_type, qa):
    max_bleed_mm = float(qa.get("cross_leg_bleed_max_mm", 5.0))
    if not is_humanoid_type(asset_type):
        return {
            "id": 14, "name": "cross_leg_bleed", "title": "Cross-Leg Bleed Isolation",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"type={asset_type}"},
            "threshold": "N/A (humanoid only)", "summary": f"N/A ({asset_type})", "issues": [],
        }

    if lod0 is None or arm is None or "LeftUpperLeg" not in arm.data.bones:
        return {
            "id": 14, "name": "cross_leg_bleed", "title": "Cross-Leg Bleed Isolation",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"max_disp < {max_bleed_mm:.1f}mm",
            "summary": "Missing LOD0 or LeftUpperLeg", "issues": ["Missing LOD0 or LeftUpperLeg bone"],
        }

    reset_armature_pose(arm)
    rest_verts = evaluate_mesh_world_verts(lod0)
    bmin, bmax = world_bbox(lod0)
    H = max(bmax.z - bmin.z, 1e-4)

    lul = arm.data.bones["LeftUpperLeg"]
    rul = arm.data.bones.get("RightUpperLeg")
    lul_head = arm.matrix_world @ lul.head_local
    # Determine which X side is Right Leg dynamically
    right_sign = -1.0 if lul_head.x >= 0.0 else 1.0
    hip_z = lul_head.z
    if rul is not None:
        hip_z = min(hip_z, (arm.matrix_world @ rul.head_local).z)

    # Select Right-Leg vertices: clearly on Right side (|x| > 0.02m) and below crotch/hip line
    crotch_cut = hip_z - 0.04 * H
    right_leg_mask = ((rest_verts[:, 0] * right_sign) > 0.02) & (rest_verts[:, 2] < crotch_cut)

    # Rotate LeftUpperLeg 45 deg forward (toward -Y)
    set_bone_armature_rotation(arm, "LeftUpperLeg", [((1, 0, 0), -45.0)])
    bpy.context.view_layer.update()
    def_verts = evaluate_mesh_world_verts(lod0)
    reset_armature_pose(arm)

    if not np.any(right_leg_mask):
        return {
            "id": 14, "name": "cross_leg_bleed", "title": "Cross-Leg Bleed Isolation",
            "applicable": True, "passed": False, "metrics": {"right_leg_verts": 0},
            "threshold": f"< {max_bleed_mm:.1f}mm", "summary": "No Right-Leg verts detected",
            "issues": ["Could not identify Right-Leg vertices below hip line"],
        }

    disps_mm = np.linalg.norm(def_verts[right_leg_mask] - rest_verts[right_leg_mask], axis=1) * 1000.0
    max_disp = float(np.max(disps_mm))
    p99_disp = float(np.percentile(disps_mm, 99.0))
    passed = max_disp < max_bleed_mm
    issues = [] if passed else [
        f"Right-leg max displacement {max_disp:.2f}mm >= {max_bleed_mm:.1f}mm when LeftUpperLeg bent 45°"
    ]
    return {
        "id": 14,
        "name": "cross_leg_bleed",
        "title": "Cross-Leg Bleed Isolation",
        "applicable": True,
        "passed": passed,
        "metrics": {
            "right_leg_verts_tested": int(np.count_nonzero(right_leg_mask)),
            "max_displacement_mm": round(max_disp, 3),
            "p99_displacement_mm": round(p99_disp, 3),
            "crotch_cut_z_m": round(crotch_cut, 4),
        },
        "threshold": f"< {max_bleed_mm:.1f}mm",
        "summary": f"max={max_disp:.2f}mm (p99={p99_disp:.2f}mm)",
        "issues": issues,
    }


def measure_joint_slice_area(mesh_obj, pivot_world, plane_no, radius_limit):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()

    # Build temporary mesh object wrapper around evaluated mesh for slicing
    bm = bmesh.new()
    bm.from_mesh(eval_mesh)
    bm.transform(eval_obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    eval_obj.to_mesh_clear()

    plane_co = Vector(pivot_world)
    plane_no = Vector(plane_no).normalized()
    eps = 1e-7
    segments = []
    for f in bm.faces:
        vs = [v.co for v in f.verts]
        if all((v - plane_co).length > radius_limit for v in vs):
            continue
        ds = [(v - plane_co).dot(plane_no) for v in vs]
        if (ds[0] > eps and ds[1] > eps and ds[2] > eps) or (ds[0] < -eps and ds[1] < -eps and ds[2] < -eps):
            continue
        pts = []
        for idx0, idx1 in ((0, 1), (1, 2), (2, 0)):
            d0, d1 = ds[idx0], ds[idx1]
            if (d0 >= 0 and d1 < 0) or (d0 < 0 and d1 >= 0):
                t = d0 / (d0 - d1)
                pts.append(vs[idx0].lerp(vs[idx1], t))
        if len(pts) == 2 and (pts[0] - pts[1]).length > 1e-6:
            segments.append((pts[0], pts[1]))
    bm.free()

    if not segments:
        return 0.0

    # Assemble connected loops and pick loop closest to pivot_world
    q = 10000.0
    def key_of(p):
        return (int(round(p.x * q)), int(round(p.y * q)), int(round(p.z * q)))

    adj = {}
    pos_map = {}
    for a, b in segments:
        ka, kb = key_of(a), key_of(b)
        if ka == kb:
            continue
        pos_map[ka] = a
        pos_map[kb] = b
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)

    visited = set()
    best_dist = 1e9
    best_area = 0.0
    for start in adj:
        if start in visited:
            continue
        ordered = [start]
        visited.add(start)
        cur = start
        while True:
            nbs = [n for n in adj.get(cur, ()) if n not in visited]
            if not nbs:
                break
            cur = nbs[0]
            visited.add(cur)
            ordered.append(cur)
        # Mark any remaining nodes in component visited
        stack = list(ordered)
        while stack:
            u = stack.pop()
            for nb in adj.get(u, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(ordered) >= 3:
            pts = [pos_map[k] for k in ordered]
            centroid = sum(pts, Vector((0, 0, 0))) / len(pts)
            dist = (centroid - plane_co).length
            area = polygon_area_in_plane(pts, plane_co, plane_no)
            if dist < best_dist and area > 1e-7:
                best_dist = dist
                best_area = area

    return best_area


def gate_15_joint_volume_retention(lod0, arm, asset_type, qa):
    min_ret = float(qa.get("joint_volume_retention_min", 0.55))
    if not is_humanoid_type(asset_type):
        return {
            "id": 15, "name": "joint_volume_retention", "title": "Joint Volume Retention (90° Bend)",
            "applicable": False, "passed": True, "metrics": {"skipped_reason": f"type={asset_type}"},
            "threshold": "N/A (humanoid only)", "summary": f"N/A ({asset_type})", "issues": [],
        }

    if lod0 is None or arm is None:
        return {
            "id": 15, "name": "joint_volume_retention", "title": "Joint Volume Retention (90° Bend)",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f">= {min_ret*100:.0f}% rest area at 90°",
            "summary": "Missing LOD0 or Armature", "issues": ["Missing LOD0 or Armature"],
        }

    bmin, bmax = world_bbox(lod0)
    H = max(bmax.z - bmin.z, 1e-4)
    radius_arm = 0.12 * H
    radius_leg = 0.16 * H

    joint_specs = [
        ("LeftElbow", "LeftUpperArm", "LeftLowerArm", [((0, 0, 1), -90.0)], radius_arm),
        ("RightElbow", "RightUpperArm", "RightLowerArm", [((0, 0, 1), 90.0)], radius_arm),
        ("LeftKnee", "LeftUpperLeg", "LeftLowerLeg", [((1, 0, 0), 90.0)], radius_leg),
        ("RightKnee", "RightUpperLeg", "RightLowerLeg", [((1, 0, 0), 90.0)], radius_leg),
    ]

    results = {}
    issues = []
    min_ratio = 1.0

    for jname, upper_bn, lower_bn, rot_spec, rad in joint_specs:
        ub = arm.data.bones.get(upper_bn)
        lb = arm.data.bones.get(lower_bn)
        if ub is None or lb is None:
            issues.append(f"{jname}: missing {upper_bn}/{lower_bn}")
            continue

        reset_armature_pose(arm)
        pivot_rest = arm.matrix_world @ lb.head_local
        upper_dir = ((arm.matrix_world @ ub.tail_local) - (arm.matrix_world @ ub.head_local)).normalized()
        lower_dir_rest = ((arm.matrix_world @ lb.tail_local) - (arm.matrix_world @ lb.head_local)).normalized()
        rest_no = (upper_dir + lower_dir_rest).normalized()
        if rest_no.length < 1e-4:
            rest_no = lower_dir_rest
        rest_area = measure_joint_slice_area(lod0, pivot_rest, rest_no, rad)

        # Bend joint 90 degrees
        set_bone_armature_rotation(arm, lower_bn, rot_spec)
        bpy.context.view_layer.update()
        pb_lower = arm.pose.bones[lower_bn]
        pivot_bent = arm.matrix_world @ pb_lower.head
        lower_dir_bent = ((arm.matrix_world @ pb_lower.tail) - pivot_bent).normalized()
        bent_no = (upper_dir + lower_dir_bent).normalized()
        if bent_no.length < 1e-4:
            bent_no = lower_dir_bent
        bent_area = measure_joint_slice_area(lod0, pivot_bent, bent_no, rad)

        reset_armature_pose(arm)

        if rest_area <= 1e-7:
            ratio = 0.0
            issues.append(f"{jname}: could not measure rest cross-section area")
        else:
            ratio = bent_area / rest_area
            if ratio < min_ratio:
                min_ratio = ratio
            if ratio < min_ret:
                issues.append(f"{jname} volume retention {ratio*100:.1f}% < {min_ret*100:.0f}%")

        results[jname] = {
            "rest_area_cm2": round(rest_area * 10000.0, 2),
            "bent_area_cm2": round(bent_area * 10000.0, 2),
            "retention_ratio": round(ratio, 3),
            "passed": ratio >= min_ret,
        }

    return {
        "id": 15,
        "name": "joint_volume_retention",
        "title": "Joint Volume Retention (90° Bend)",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "min_retention_ratio": round(min_ratio, 3),
            "joints": results,
        },
        "threshold": f">= {min_ret*100:.0f}% rest area",
        "summary": f"min={min_ratio*100:.1f}% across {len(results)} joints",
        "issues": issues,
    }


def _rasterize_ortho_silhouette(obj, plane: str, bmin, bmax, grid_res: int = 160) -> np.ndarray:
    """Fast vectorized 2D triangle rasterization onto a normalized [grid_res x grid_res] mask."""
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

    if plane == "front":
        u_raw, v_raw = co[:, 0], co[:, 2]
        u0, u1 = bmin[0], bmax[0]
        v0, v1 = bmin[2], bmax[2]
    else:  # side (Y, Z)
        u_raw, v_raw = co[:, 1], co[:, 2]
        u0, u1 = bmin[1], bmax[1]
        v0, v1 = bmin[2], bmax[2]

    span = max(u1 - u0, v1 - v0, 1e-6)
    pad = span * 0.04
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    scale = (grid_res - 1) / (span + 2.0 * pad)
    pts2 = np.stack([
        (u_raw - (uc - 0.5 * span - pad)) * scale,
        (v_raw - (vc - 0.5 * span - pad)) * scale,
    ], axis=1)

    t2 = pts2[tris_idx]  # (T, 3, 2)
    mask = np.zeros((grid_res, grid_res), dtype=bool)
    x0 = np.clip(np.floor(t2[:, :, 0].min(axis=1)).astype(np.int32), 0, grid_res - 1)
    x1 = np.clip(np.ceil(t2[:, :, 0].max(axis=1)).astype(np.int32), 0, grid_res - 1)
    y0 = np.clip(np.floor(t2[:, :, 1].min(axis=1)).astype(np.int32), 0, grid_res - 1)
    y1 = np.clip(np.ceil(t2[:, :, 1].max(axis=1)).astype(np.int32), 0, grid_res - 1)

    ax, ay = t2[:, 0, 0], t2[:, 0, 1]
    bx, by = t2[:, 1, 0], t2[:, 1, 1]
    cx, cy = t2[:, 2, 0], t2[:, 2, 1]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)

    for i in range(len(t2)):
        d = denom[i]
        if abs(d) < 1e-9:
            continue
        inv_d = 1.0 / d
        xs = np.arange(x0[i], x1[i] + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0[i], y1[i] + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((by[i] - cy[i]) * (gx - cx[i]) + (cx[i] - bx[i]) * (gy - cy[i])) * inv_d
        w1 = ((cy[i] - ay[i]) * (gx - cx[i]) + (ax[i] - cx[i]) * (gy - cy[i])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if inside.any():
            mask[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1] |= inside
    return mask


def _load_source_high_temp(source_blend: str):
    if not source_blend or not os.path.isfile(source_blend):
        return None
    with bpy.data.libraries.load(source_blend, link=False) as (data_from, data_to):
        if "Source_High" in data_from.objects:
            data_to.objects = ["Source_High"]
    src = bpy.data.objects.get("Source_High")
    if src is not None and src.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(src)
    return src


def gate_16_and_17_fidelity(lod0, uv_data, tex_paths, source_blend: str, qa: dict) -> tuple[dict, dict]:
    p95_max = float(qa.get("surface_p95_max_ratio", 0.015))
    iou_min = float(qa.get("silhouette_iou_min", 0.94))
    delta_max = float(qa.get("color_delta_max_u8", 18.0))

    if not source_blend or not os.path.isfile(source_blend) or lod0 is None:
        g16 = {
            "id": 16, "name": "surface_silhouette_fidelity", "title": "Surface & Silhouette Fidelity",
            "applicable": False, "passed": True, "metrics": {},
            "threshold": f"p95 <= {p95_max*100:.1f}% H, IoU >= {iou_min:.2f}",
            "summary": "N/A (no --source-blend)", "issues": [],
        }
        g17 = {
            "id": 17, "name": "color_fidelity", "title": "Albedo Color Fidelity",
            "applicable": False, "passed": True, "metrics": {},
            "threshold": f"delta <= {delta_max:.0f} u8",
            "summary": "N/A (no --source-blend)", "issues": [],
        }
        return g16, g17

    src = _load_source_high_temp(source_blend)
    if src is None:
        return (
            {"id": 16, "name": "surface_silhouette_fidelity", "title": "Surface & Silhouette Fidelity", "applicable": False, "passed": True, "metrics": {}, "threshold": "", "summary": "N/A (Source_High missing)", "issues": []},
            {"id": 17, "name": "color_fidelity", "title": "Albedo Color Fidelity", "applicable": False, "passed": True, "metrics": {}, "threshold": "", "summary": "N/A (Source_High missing)", "issues": []},
        )

    try:
        # Gate 16: Surface distance (BVH) + Front/Side Silhouette IoU
        deps = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(src, deps)
        co_lod = np.empty(len(lod0.data.vertices) * 3, dtype=np.float64)
        lod0.data.vertices.foreach_get("co", co_lod)
        co_lod = co_lod.reshape(-1, 3)
        mw_l = np.array(lod0.matrix_world, dtype=np.float64)
        co_lod = co_lod @ mw_l[:3, :3].T + mw_l[:3, 3]
        H = max(float(co_lod[:, 2].max() - co_lod[:, 2].min()), 0.1)

        dists = []
        for p in co_lod:
            loc, _, _, dist = bvh.find_nearest(Vector(p))
            dists.append(dist if loc is not None else H)
        p95_ratio = float(np.percentile(dists, 95)) / H

        bmin = np.minimum(co_lod.min(axis=0), np.array([min((src.matrix_world @ Vector(c))[i] for c in src.bound_box) for i in range(3)]))
        bmax = np.maximum(co_lod.max(axis=0), np.array([max((src.matrix_world @ Vector(c))[i] for c in src.bound_box) for i in range(3)]))

        m_src_f = _rasterize_ortho_silhouette(src, "front", bmin, bmax, 160)
        m_lod_f = _rasterize_ortho_silhouette(lod0, "front", bmin, bmax, 160)
        iou_f = float(np.logical_and(m_src_f, m_lod_f).sum()) / max(1, int(np.logical_or(m_src_f, m_lod_f).sum()))

        m_src_s = _rasterize_ortho_silhouette(src, "side", bmin, bmax, 160)
        m_lod_s = _rasterize_ortho_silhouette(lod0, "side", bmin, bmax, 160)
        iou_s = float(np.logical_and(m_src_s, m_lod_s).sum()) / max(1, int(np.logical_or(m_src_s, m_lod_s).sum()))
        min_iou = min(iou_f, iou_s)

        g16_issues = []
        if p95_ratio > p95_max:
            g16_issues.append(f"p95 surface drift {p95_ratio*100:.2f}% H > {p95_max*100:.1f}%")
        if min_iou < iou_min:
            g16_issues.append(f"Silhouette IoU front={iou_f:.3f}, side={iou_s:.3f} < {iou_min:.2f}")

        g16 = {
            "id": 16,
            "name": "surface_silhouette_fidelity",
            "title": "Surface & Silhouette Fidelity",
            "applicable": True,
            "passed": len(g16_issues) == 0,
            "metrics": {
                "p95_surface_ratio": round(p95_ratio, 5),
                "iou_front": round(iou_f, 4),
                "iou_side": round(iou_s, 4),
            },
            "threshold": f"p95 <= {p95_max*100:.1f}% H, IoU >= {iou_min:.2f}",
            "summary": f"p95={p95_ratio*100:.2f}%H, IoU=({iou_f:.3f}/{iou_s:.3f})",
            "issues": g16_issues,
        }

        # Gate 17: Median sRGB Albedo Color Fidelity (Source_High sampled at actual face UVs vs baked albedo.png)
        alb_path = tex_paths[0] if isinstance(tex_paths, (tuple, list)) else tex_paths.get("albedo")
        src_rgb = None
        src_me = src.data
        if src_me.uv_layers.active is not None and src_me.materials:
            uv_src = src_me.uv_layers.active.data
            mat_px_cache = {}
            def _find_base_color_image(mat_nt):
                def _walk(node, seen):
                    if node is None or node in seen:
                        return None
                    seen.add(node)
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        return node.image
                    for inp in node.inputs:
                        if inp.is_linked:
                            img_found = _walk(inp.links[0].from_node, seen)
                            if img_found is not None:
                                return img_found
                    return None

                bsdf = next((n for n in mat_nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is not None and "Base Color" in bsdf.inputs and bsdf.inputs["Base Color"].is_linked:
                    img_hit = _walk(bsdf.inputs["Base Color"].links[0].from_node, set())
                    if img_hit is not None:
                        return img_hit
                skip_kw = ("normal", "rough", "metal", "orm", "emiss", "emit", "ao", "mask")
                for n in mat_nt.nodes:
                    iname = n.image.name.lower() if (n.type == "TEX_IMAGE" and n.image is not None) else ""
                    if iname and not any(k in iname for k in skip_kw):
                        return n.image
                return None

            for m_idx, m in enumerate(src_me.materials):
                if not m or not m.node_tree:
                    continue
                img = _find_base_color_image(m.node_tree)
                if img is not None:
                    iw, ih = img.size
                    px = np.empty(iw * ih * 4, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    mat_px_cache[m_idx] = (px.reshape(ih, iw, 4)[:, :, :3], iw, ih)
            if mat_px_cache:
                step = max(1, len(src_me.polygons) // 4000)
                lin_samples = []
                for p_idx in range(0, len(src_me.polygons), step):
                    poly = src_me.polygons[p_idx]
                    m_data = mat_px_cache.get(poly.material_index) or mat_px_cache.get(0)
                    if m_data is None:
                        continue
                    px, iw, ih = m_data
                    u, v = uv_src[poly.loop_indices[0]].uv
                    ux = min(iw - 1, max(0, int((u % 1.0) * iw)))
                    vy = min(ih - 1, max(0, int((v % 1.0) * ih)))
                    lin_samples.append(px[vy, ux])
                if lin_samples:
                    lin = np.asarray(lin_samples, dtype=np.float32)
                    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 1e-6, 1.0), 1.0 / 2.4) - 0.055) * 255.0
                    src_rgb = np.median(srgb, axis=0)

        if src_rgb is not None and alb_path and os.path.isfile(alb_path) and uv_data is not None:
            alb_img = bpy.data.images.load(alb_path, check_existing=False)
            aw, ah = alb_img.size
            apx = np.empty(aw * ah * 4, dtype=np.float32)
            alb_img.pixels.foreach_get(apx)
            apx = apx.reshape(ah, aw, 4)[:, :, :3]
            bpy.data.images.remove(alb_img)
            uv_tris = uv_data[0]
            cents = uv_tris.mean(axis=1)
            ax = np.mod(np.clip(np.floor(cents[:, 0] * aw).astype(np.int32), -aw * 100, aw * 100), aw)
            ay = np.clip((cents[:, 1] * ah).astype(np.int32), 0, ah - 1)
            alin = apx[ay, ax]
            asrgb = np.where(alin <= 0.0031308, alin * 12.92, 1.055 * np.power(np.clip(alin, 1e-6, 1.0), 1.0 / 2.4) - 0.055) * 255.0
            baked_rgb = np.median(asrgb, axis=0)
            delta_u8 = float(np.max(np.abs(src_rgb - baked_rgb)))
            g17_issues = [] if delta_u8 <= delta_max else [f"Median sRGB drift {delta_u8:.1f} > {delta_max:.0f} (src={src_rgb.round(0).tolist()}, baked={baked_rgb.round(0).tolist()})"]
            g17 = {
                "id": 17,
                "name": "color_fidelity",
                "title": "Albedo Color Fidelity",
                "applicable": True,
                "passed": len(g17_issues) == 0,
                "metrics": {
                    "source_median_srgb": [round(float(x), 1) for x in src_rgb],
                    "baked_median_srgb": [round(float(x), 1) for x in baked_rgb],
                    "max_channel_delta_u8": round(delta_u8, 2),
                },
                "threshold": f"delta <= {delta_max:.0f} u8",
                "summary": f"max_delta={delta_u8:.1f}/255",
                "issues": g17_issues,
            }
        else:
            g17 = {
                "id": 17, "name": "color_fidelity", "title": "Albedo Color Fidelity",
                "applicable": False, "passed": True, "metrics": {},
                "threshold": f"delta <= {delta_max:.0f} u8",
                "summary": "N/A (no source texture)", "issues": [],
            }
        return g16, g17
    finally:
        if src.name in bpy.data.objects:
            bpy.data.objects.remove(src, do_unlink=True)


def gate_18_uv_aspect_stretch(lod0, qa):
    """Measure median |log2(aspect_uv / aspect_3d)| via singular values of 2D tangent->UV Jacobian on polygons >= 0.02m."""
    max_log2 = float(qa.get("uv_aspect_stretch_max_log2", 0.85))
    if lod0 is None or lod0.data.uv_layers.active is None:
        return {
            "id": 18, "name": "uv_aspect_stretch", "title": "UV Aspect Stretch (Texel Distortion)",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"median |log2| <= {max_log2:.2f}",
            "summary": "No LOD0/UV", "issues": ["Missing Mesh_LOD0 or UV map"],
        }

    bm = bmesh.new()
    bm.from_mesh(lod0.data)
    bm.transform(lod0.matrix_world)
    uv_layer = bm.loops.layers.uv.active
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()

    vals_non_tiny = []
    vals_all = []
    for f in bm.faces:
        if len(f.verts) != 3:
            continue
        area3 = f.calc_area()
        if area3 < 1e-7:
            continue
        p0, p1, p2 = f.verts[0].co, f.verts[1].co, f.verts[2].co
        d1 = p1 - p0
        d2 = p2 - p0
        l01 = d1.length
        l12 = (p2 - p1).length
        l20 = d2.length
        max_edge = max(l01, l12, l20)
        if l01 < 1e-6:
            continue
        n = d1.cross(d2)
        if n.length < 1e-9:
            continue
        e1 = d1 / l01
        e2 = n.normalized().cross(e1)
        x1 = l01
        x2 = d2.dot(e1)
        y2 = d2.dot(e2)
        if abs(y2) < 1e-6:
            continue

        uv0 = f.loops[0][uv_layer].uv
        uv1 = f.loops[1][uv_layer].uv
        uv2 = f.loops[2][uv_layer].uv
        du1, dv1 = uv1.x - uv0.x, uv1.y - uv0.y
        du2, dv2 = uv2.x - uv0.x, uv2.y - uv0.y

        j00 = du1 / x1
        j10 = dv1 / x1
        j01 = (du2 - x2 * j00) / y2
        j11 = (dv2 - x2 * j10) / y2

        a = j00 * j00 + j10 * j10
        b = j00 * j01 + j10 * j11
        c = j01 * j01 + j11 * j11
        disc = math.sqrt(max(0.0, 0.25 * (a - c) * (a - c) + b * b))
        lam1 = 0.5 * (a + c) + disc
        lam2 = 0.5 * (a + c) - disc
        if lam2 <= 1e-12:
            log2_s = 6.0
        else:
            log2_s = 0.5 * abs(math.log2(max(lam1, 1e-12) / max(lam2, 1e-12)))

        vals_all.append(log2_s)
        if max_edge >= 0.02:
            vals_non_tiny.append(log2_s)

    bm.free()
    used = vals_non_tiny if vals_non_tiny else vals_all
    if not used:
        return {
            "id": 18, "name": "uv_aspect_stretch", "title": "UV Aspect Stretch (Texel Distortion)",
            "applicable": True, "passed": False, "metrics": {},
            "threshold": f"median |log2| <= {max_log2:.2f}",
            "summary": "0 valid triangles", "issues": ["No non-degenerate UV triangles found"],
        }

    arr = np.asarray(used, dtype=np.float64)
    med_log2 = float(np.median(arr))
    p90_log2 = float(np.percentile(arr, 90))
    med_ratio = 2.0 ** med_log2
    issues = [] if med_log2 <= max_log2 else [
        f"Median UV aspect stretch |log2|={med_log2:.2f} ({med_ratio:.2f}x) > {max_log2:.2f}"
    ]
    return {
        "id": 18,
        "name": "uv_aspect_stretch",
        "title": "UV Aspect Stretch (Texel Distortion)",
        "applicable": True,
        "passed": len(issues) == 0,
        "metrics": {
            "triangles_measured": len(used),
            "median_abs_log2": round(med_log2, 4),
            "p90_abs_log2": round(p90_log2, 4),
            "median_aspect_ratio": round(med_ratio, 3),
        },
        "threshold": f"median |log2| <= {max_log2:.2f}",
        "summary": f"med |log2|={med_log2:.2f} ({med_ratio:.2f}x)",
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Visual Contact Sheet Rendering (Blender 5.2 + Pillow Composition)
# ---------------------------------------------------------------------------

def configure_render_engine(scene, fast_cycles=True):
    if fast_cycles:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = True
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            configured = False
            for backend in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    devs = [d for d in prefs.devices if d.type == backend]
                    if devs:
                        for d in prefs.devices:
                            d.use = (d.type == backend)
                        scene.cycles.device = "GPU"
                        configured = True
                        break
                except Exception:
                    continue
            if not configured:
                scene.cycles.device = "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def setup_studio_scene(target_obj):
    scene = bpy.context.scene
    # Remove any old temporary QA lights/cameras
    for o in list(bpy.data.objects):
        if o.name.startswith("_QA_"):
            bpy.data.objects.remove(o, do_unlink=True)

    # Neutral dark-slate studio world
    world = bpy.data.worlds.new("_QA_World")
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.09, 0.10, 0.12, 1.0)
        bg.inputs[1].default_value = 0.7
    scene.world = world

    bmin, bmax = world_bbox(target_obj)
    center = (bmin + bmax) * 0.5
    size = max((bmax - bmin).length, 0.5)

    # 3-point lighting
    def add_light(name, ltype, energy, loc, rot_deg, color=(1.0, 1.0, 1.0), area_size=2.0):
        ldata = bpy.data.lights.new(name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "AREA":
            ldata.size = area_size
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_light("_QA_Key", "AREA", 120.0 * (size / 1.6) ** 2, center + Vector((size * 1.1, -size * 1.5, size * 1.0)), (0, 0, 0), (1.0, 0.98, 0.95), size * 0.8)
    add_light("_QA_Fill", "AREA", 50.0 * (size / 1.6) ** 2, center + Vector((-size * 1.3, -size * 1.0, size * 0.4)), (0, 0, 0), (0.85, 0.92, 1.0), size * 1.0)
    add_light("_QA_Rim", "AREA", 90.0 * (size / 1.6) ** 2, center + Vector((0.0, size * 1.5, size * 0.9)), (0, 0, 0), (0.95, 0.97, 1.0), size * 0.9)

    cam_data = bpy.data.cameras.new("_QA_Cam")
    cam_data.lens = 55.0
    cam_obj = bpy.data.objects.new("_QA_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj, center, bmin, bmax


def position_camera(cam_obj, center, bmin, bmax, angle_deg, elev_deg=6.0, pad=0.92):
    size_vec = bmax - bmin
    radius = max(size_vec.z * 0.52, math.hypot(size_vec.x, size_vec.y) * 0.42, 0.25)
    fov = cam_obj.data.angle_y if hasattr(cam_obj.data, "angle_y") else math.radians(32.0)
    dist = (radius * pad) / max(math.tan(fov * 0.5), 0.15)
    # angle_deg = 0 looks from -Y toward +Y (Front view since model faces -Y)
    rad_az = math.radians(angle_deg)
    rad_el = math.radians(elev_deg)
    offset = Vector((
        math.sin(rad_az) * math.cos(rad_el) * dist,
        -math.cos(rad_az) * math.cos(rad_el) * dist,
        math.sin(rad_el) * dist,
    ))
    cam_obj.location = center + offset
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()


def set_only_visible(keep_objects):
    keep_set = {o.name for o in keep_objects if o is not None}
    for o in bpy.data.objects:
        if o.type == "MESH":
            hide = o.name not in keep_set
            o.hide_render = hide
            o.hide_viewport = hide


def build_highlight_material():
    mat = bpy.data.materials.new("_QA_StretchRed")
    if mat.node_tree is None:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.06, 0.06, 1.0)
    em.inputs["Strength"].default_value = 3.0
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_wireframe_material():
    mat = bpy.data.materials.new("_QA_Wireframe")
    if mat.node_tree is None:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    mix = nodes.new("ShaderNodeMixShader")
    wf = nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 1.6
    diff = nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (0.72, 0.76, 0.82, 1.0)
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.04, 0.08, 0.14, 1.0)
    em.inputs["Strength"].default_value = 1.0
    links.new(wf.outputs["Fac"], mix.inputs["Fac"])
    links.new(diff.outputs["BSDF"], mix.inputs[1])
    links.new(em.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def render_contact_sheet(
    out_png, name, asset_type, style, lod0, lod1, lod2, arm, collider,
    tex_paths, report, pose_bad_verts, tmp_dir
):
    os.makedirs(tmp_dir, exist_ok=True)
    scene = bpy.context.scene
    tiles = {}

    if lod0 is not None:
        configure_render_engine(scene, fast_cycles=True)
        cam_obj, center, bmin, bmax = setup_studio_scene(lod0)
        reset_armature_pose(arm)
        set_only_visible([lod0])

        # Row 1: Front, Side, Back, Wireframe (480x440)
        scene.render.resolution_x = 480
        scene.render.resolution_y = 440
        for key, angle in (("front", 0.0), ("side", 90.0), ("back", 180.0)):
            position_camera(cam_obj, center, bmin, bmax, angle_deg=angle, elev_deg=5.0)
            p = os.path.join(tmp_dir, f"{key}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            tiles[key] = p

        # Wireframe tile (swap material temporarily on LOD0)
        orig_mats = list(lod0.data.materials)
        orig_poly_mats = [p.material_index for p in lod0.data.polygons]
        wf_mat = build_wireframe_material()
        lod0.data.materials.clear()
        lod0.data.materials.append(wf_mat)
        for poly in lod0.data.polygons:
            poly.material_index = 0
        position_camera(cam_obj, center, bmin, bmax, angle_deg=25.0, elev_deg=10.0)
        p_wf = os.path.join(tmp_dir, "wireframe.png")
        scene.render.filepath = p_wf
        bpy.ops.render.render(write_still=True)
        tiles["wireframe"] = p_wf

        # Restore original materials
        lod0.data.materials.clear()
        for m in orig_mats:
            lod0.data.materials.append(m)
        for poly, mi in zip(lod0.data.polygons, orig_poly_mats):
            poly.material_index = mi

        # Row 2: 6 Stress Poses (humanoid/creature) OR LOD1/LOD2/Collider/3-4 Views (prop)
        scene.render.resolution_x = 380
        scene.render.resolution_y = 420
        red_mat = build_highlight_material()

        show_humanoid_poses = is_humanoid_type(asset_type) or (asset_type == "clothes" and has_humanoid_rig(arm))
        if (show_humanoid_poses or asset_type == "creature") and arm is not None:
            pose_list = [
                ("1_tpose", 0.0),
                ("2_idle", 18.0),
                ("3_overhead", 10.0),
                ("4_squat", 40.0),
                ("5_stride", 55.0),
                ("6_twist", -25.0),
            ]
            for pid, cam_ang in pose_list:
                if show_humanoid_poses:
                    apply_humanoid_stress_pose(arm, pid)
                else:
                    apply_creature_stress_pose(arm, pid)

                bad_vs = pose_bad_verts.get(pid, set())
                did_highlight = False
                if bad_vs:
                    lod0.data.materials.append(red_mat)
                    red_slot = len(lod0.data.materials) - 1
                    for poly in lod0.data.polygons:
                        if any(vi in bad_vs for vi in poly.vertices):
                            poly.material_index = red_slot
                    did_highlight = True

                position_camera(cam_obj, center, bmin, bmax, angle_deg=cam_ang, elev_deg=8.0, pad=1.06)
                p = os.path.join(tmp_dir, f"pose_{pid}.png")
                scene.render.filepath = p
                bpy.ops.render.render(write_still=True)
                tiles[f"pose_{pid}"] = p

                if did_highlight:
                    for poly, mi in zip(lod0.data.polygons, orig_poly_mats):
                        poly.material_index = mi
                    lod0.data.materials.pop()

            reset_armature_pose(arm)
        else:
            # Prop views: 3/4 Front-Left, 3/4 Back-Right, Top-45, LOD1, LOD2, Collider
            prop_views = [
                ("prop_fl", lod0, 35.0, 22.0),
                ("prop_br", lod0, -145.0, 22.0),
                ("prop_top", lod0, 20.0, 55.0),
                ("prop_lod1", lod1 or lod0, 30.0, 18.0),
                ("prop_lod2", lod2 or lod0, 30.0, 18.0),
                ("prop_col", collider or lod0, 30.0, 22.0),
            ]
            for key, obj_show, ang, el in prop_views:
                set_only_visible([obj_show])
                position_camera(cam_obj, center, bmin, bmax, angle_deg=ang, elev_deg=el, pad=1.25)
                p = os.path.join(tmp_dir, f"{key}.png")
                scene.render.filepath = p
                bpy.ops.render.render(write_still=True)
                tiles[key] = p
            set_only_visible([lod0])

    # Compose final contact sheet using System Python + Pillow for razor-sharp text & layout
    meta_path = os.path.join(tmp_dir, "compose_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "out_png": out_png,
                "name": name,
                "asset_type": asset_type,
                "style": style,
                "tiles": tiles,
                "tex_paths": {
                    "albedo": tex_paths[0],
                    "normal": tex_paths[1],
                    "mask": tex_paths[2],
                },
                "report": report,
            },
            f,
            indent=2,
        )

    composer_py = os.path.join(tmp_dir, "compose_sheet.py")
    with open(composer_py, "w", encoding="utf-8") as f:
        f.write(PILLOW_COMPOSER_SCRIPT)

    py_candidates = [
        os.environ.get("FORGE3D_PYTHON"),
        shutil.which("python"),
        shutil.which("python3"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python311\python.exe"),
        sys.executable,
    ]
    composed = False
    for py_exe in py_candidates:
        if not py_exe or not os.path.isfile(py_exe):
            continue
        try:
            res = subprocess.run([py_exe, composer_py, meta_path], capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and os.path.isfile(out_png):
                composed = True
                break
        except Exception:
            continue

    if not composed:
        # Pure Blender/NumPy fallback mosaic so PNG is ALWAYS written even without Pillow
        compose_fallback_numpy(out_png, tiles, report)


def compose_fallback_numpy(out_png, tiles, report):
    W, H = 1920, 1280
    canvas = np.full((H, W, 4), [0.08, 0.09, 0.11, 1.0], dtype=np.float32)
    passed = report.get("verdict") == "PASSED"
    banner_col = [0.09, 0.64, 0.29, 1.0] if passed else [0.86, 0.15, 0.15, 1.0]
    canvas[H - 100 : H, :, :] = banner_col  # top in Blender bottom-up layout

    tile_paths = [p for p in tiles.values() if p and os.path.isfile(p)][:8]
    for idx, p in enumerate(tile_paths):
        img, iw, ih = load_image_rgba_np(p)
        row = idx // 4
        col = idx % 4
        tw, th = 460, 440
        ys = np.linspace(0, ih - 1, th).astype(np.int32)
        xs = np.linspace(0, iw - 1, tw).astype(np.int32)
        resized = img[np.ix_(ys, xs)]
        y0 = H - 120 - (row + 1) * (th + 15)
        x0 = 20 + col * (tw + 15)
        if y0 >= 0 and x0 + tw <= W:
            canvas[y0 : y0 + th, x0 : x0 + tw, :] = resized

    bimg = bpy.data.images.new("_QA_SheetFallback", width=W, height=H, alpha=False)
    bimg.pixels.foreach_set(canvas.ravel())
    bimg.filepath_raw = out_png
    bimg.file_format = "PNG"
    bimg.save()


PILLOW_COMPOSER_SCRIPT = r'''
import json, os, sys
from PIL import Image, ImageDraw, ImageFont

def load_font(size, bold=False):
    windir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = [
        os.path.join(windir, "Fonts", "segoeuib.ttf" if bold else "segoeui.ttf"),
        os.path.join(windir, "Fonts", "arialbd.ttf" if bold else "arial.ttf"),
        os.path.join(windir, "Fonts", "consolab.ttf" if bold else "consola.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def load_mono(size):
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for p in (
        os.path.join(windir, "Fonts", "consola.ttf"),
        os.path.join(windir, "Fonts", "cour.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def paste_tile(canvas, draw, img_path, x, y, w, h, label, badge=None, badge_col=(34, 197, 94)):
    draw.rectangle([x, y, x + w, y + h], fill=(24, 27, 34), outline=(58, 65, 80), width=2)
    if img_path and os.path.isfile(img_path):
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((w - 8, h - 38), Image.Resampling.LANCZOS)
        ox = x + (w - im.width) // 2
        oy = y + 32 + (h - 36 - im.height) // 2
        canvas.paste(im, (ox, oy))
    else:
        f_na = load_font(18, bold=True)
        draw.text((x + w // 2 - 40, y + h // 2), "N/A", fill=(120, 130, 145), font=f_na)
    draw.rectangle([x + 1, y + 1, x + w - 1, y + 30], fill=(32, 37, 48))
    draw.text((x + 10, y + 5), label, fill=(235, 240, 248), font=load_font(16, bold=True))
    if badge:
        f_b = load_font(14, bold=True)
        tw = draw.textlength(badge, font=f_b)
        bx0 = x + w - int(tw) - 18
        draw.rectangle([bx0, y + 4, x + w - 6, y + 26], fill=badge_col)
        draw.text((bx0 + 6, y + 6), badge, fill=(255, 255, 255), font=f_b)

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        meta = json.load(f)
    rep = meta["report"]
    tiles = meta["tiles"]
    tex = meta["tex_paths"]
    verdict = rep["verdict"]
    passed = (verdict == "PASSED")
    score = rep["score"]

    W, H = 2400, 1740
    canvas = Image.new("RGB", (W, H), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)

    # Top Verdict Banner
    banner_col = (22, 163, 74) if passed else (220, 38, 38)
    draw.rectangle([0, 0, W, 130], fill=banner_col)
    draw.text((28, 16), f"FORGE3D STRICT JUDGE  |  {verdict}  ({score}/100)", fill=(255, 255, 255), font=load_font(42, bold=True))

    g1 = next((g for g in rep["gates"] if g["id"] == 1), {})
    g10 = next((g for g in rep["gates"] if g["id"] == 10), {})
    m1 = g1.get("metrics", {})
    m10 = g10.get("metrics", {})
    q_pct = rep.get("quad_ratio")
    q_str = f"{q_pct*100:.1f}%" if isinstance(q_pct, (int, float)) else "N/A"
    vc_str = "Yes" if rep.get("has_vertex_colors") else "No"
    sub = (
        f"Asset: {meta['name']}  |  Type: {meta['asset_type']}  |  Style: {meta['style']}  |  "
        f"Tris: {m1.get('lod0_tris','?')}/{m1.get('lod1_tris','?')}/{m1.get('lod2_tris','?')}  |  "
        f"Quads: {q_str}  |  Col_Forge3D: {vc_str}  |  Bones: {m10.get('total_bones','?')}"
    )
    draw.text((30, 72), sub, fill=(245, 250, 245), font=load_font(22))
    failed_names = rep.get("failed_gates", [])
    if failed_names:
        draw.text((30, 102), "FAILED GATES: " + ", ".join(failed_names), fill=(255, 240, 200), font=load_font(18, bold=True))
    else:
        draw.text((30, 102), "ALL APPLICABLE HARD GATES PASSED — CLEARED FOR UNITY 6 MOBILE URP EXPORT", fill=(230, 255, 235), font=load_font(18, bold=True))

    # Row 1: Front, Side, Back, Wireframe
    y1 = 148
    tw1, th1 = 576, 440
    row1 = [
        ("front", "LOD0 Front (-Y)"),
        ("side", "LOD0 Side (+X)"),
        ("back", "LOD0 Back (+Y)"),
        ("wireframe", "LOD0 Wireframe Topology"),
    ]
    for i, (k, lbl) in enumerate(row1):
        paste_tile(canvas, draw, tiles.get(k), 24 + i * (tw1 + 16), y1, tw1, th1, lbl)

    # Row 2: 6 Stress Poses (or 6 Prop Views)
    y2 = y1 + th1 + 18
    tw2, th2 = 380, 420
    g13 = next((g for g in rep["gates"] if g["id"] == 13), {})
    pose_metrics = g13.get("metrics", {}).get("poses", {})

    if "pose_1_tpose" in tiles:
        row2 = [
            ("pose_1_tpose", "1_tpose", "Pose 1: T-Pose"),
            ("pose_2_idle", "2_idle", "Pose 2: Arms Idle"),
            ("pose_3_overhead", "3_overhead", "Pose 3: Overhead"),
            ("pose_4_squat", "4_squat", "Pose 4: 90° Squat"),
            ("pose_5_stride", "5_stride", "Pose 5: Run Stride"),
            ("pose_6_twist", "6_twist", "Pose 6: Spine Twist"),
        ]
        for i, (tk, pk, lbl) in enumerate(row2):
            pm = pose_metrics.get(pk, {})
            badge = None
            bcol = (22, 163, 74)
            if pm:
                badge = f"max {pm['max_stretch']:.2f}x | p99.9 {pm['p999_stretch']:.2f}x"
                bcol = (22, 163, 74) if pm.get("passed", True) else (220, 38, 38)
            paste_tile(canvas, draw, tiles.get(tk), 24 + i * (tw2 + 14), y2, tw2, th2, lbl, badge, bcol)
    else:
        row2 = [
            ("prop_fl", "3/4 Front-Left"),
            ("prop_br", "3/4 Back-Right"),
            ("prop_top", "Top-Down 55°"),
            ("prop_lod1", f"LOD1 ({m1.get('lod1_tris','?')} tris)"),
            ("prop_lod2", f"LOD2 ({m1.get('lod2_tris','?')} tris)"),
            ("prop_col", f"Collider ({m1.get('collider_tris','N/A')} tris)"),
        ]
        for i, (tk, lbl) in enumerate(row2):
            paste_tile(canvas, draw, tiles.get(tk), 24 + i * (tw2 + 14), y2, tw2, th2, lbl)

    # Row 3 Left: Texture Maps (Albedo, Normal, Mask ORM)
    y3 = y2 + th2 + 20
    th3 = 680
    tex_w = 340
    tex_h = 380
    g8 = next((g for g in rep["gates"] if g["id"] == 8), {}).get("metrics", {})
    g9 = next((g for g in rep["gates"] if g["id"] == 9), {}).get("metrics", {})
    alb_rm = g8.get("albedo_ray_miss_ratio")
    nrm_mb = g9.get("mean_b")
    tex_cards = [
        ("Albedo Map", tex.get("albedo"), f"miss {alb_rm*100:.2f}%" if alb_rm is not None else None),
        ("Normal Map (+Y)", tex.get("normal"), f"meanB {nrm_mb:.2f}" if nrm_mb is not None else None),
        ("Mask ORM (R=M,G=AO,A=S)", tex.get("mask"), None),
    ]
    for i, (lbl, tp, bdg) in enumerate(tex_cards):
        paste_tile(canvas, draw, tp, 24 + i * (tex_w + 16), y3, tex_w, tex_h, lbl, bdg, (37, 99, 235))

    # Issues box beneath textures
    iy = y3 + tex_h + 14
    ih = th3 - tex_h - 14
    iw = 3 * tex_w + 2 * 16
    draw.rectangle([24, iy, 24 + iw, iy + ih], fill=(22, 25, 32), outline=(58, 65, 80), width=2)
    draw.text((38, iy + 8), "DIAGNOSTICS / ACTIONABLE DEFECTS", fill=(248, 250, 252), font=load_font(16, bold=True))
    all_issues = []
    for g in rep["gates"]:
        for iss in g.get("issues", []):
            all_issues.append(f"[G{g['id']:02d}] {iss}")
    f_iss = load_mono(14)
    if not all_issues:
        draw.text((38, iy + 40), "0 defects detected. Asset meets all mobile geometry, UV, texture, and skinning gates.", fill=(74, 222, 128), font=load_font(17, bold=True))
    else:
        for idx, line in enumerate(all_issues[:8]):
            draw.text((38, iy + 36 + idx * 20), line[:112], fill=(252, 165, 165), font=f_iss)

    # Row 3 Right: 18-Gate Scorecard Table
    sx = 24 + iw + 24
    sw = W - sx - 24
    draw.rectangle([sx, y3, sx + sw, y3 + th3], fill=(22, 25, 32), outline=(58, 65, 80), width=2)
    draw.rectangle([sx + 1, y3 + 1, sx + sw - 1, y3 + 38], fill=(32, 37, 48))
    draw.text((sx + 14, y3 + 8), "18-GATE STRICT JUDGE SCORECARD", fill=(248, 250, 252), font=load_font(18, bold=True))

    f_row = load_mono(14)
    f_row_b = load_font(14, bold=True)
    row_h = 34
    for idx, g in enumerate(rep["gates"]):
        ry = y3 + 42 + idx * row_h
        if idx % 2 == 1:
            draw.rectangle([sx + 2, ry, sx + sw - 2, ry + row_h - 1], fill=(27, 31, 40))
        if not g["applicable"]:
            st, scol = "N/A", (100, 116, 139)
        elif g["passed"]:
            st, scol = "PASS", (22, 163, 74)
        else:
            st, scol = "FAIL", (220, 38, 38)
        draw.rectangle([sx + 10, ry + 6, sx + 68, ry + row_h - 6], fill=scol)
        draw.text((sx + 18, ry + 8), st, fill=(255, 255, 255), font=f_row_b)
        draw.text((sx + 78, ry + 10), f"{g['id']:02d}. {g['title'][:36]}", fill=(230, 236, 245), font=f_row)
        draw.text((sx + 425, ry + 10), str(g["summary"])[:46], fill=(180, 220, 255) if g["passed"] else (254, 202, 202), font=f_row)
        draw.text((sx + 820, ry + 10), str(g["threshold"])[:52], fill=(148, 163, 184), font=f_row)

    canvas.save(meta["out_png"], "PNG")

if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Forge3D Stage 5 Strict Judge QA")
    p.add_argument("out_dir", help="Output directory for qa_report.json and contact sheet PNG")
    p.add_argument("name", help="Asset name")
    p.add_argument("--type", dest="asset_type", choices=["humanoid", "hero", "npc", "clothes", "creature", "prop"], default="humanoid")
    p.add_argument("--style", choices=["detailed", "faceted", "stylized_quad", "auto"], default="detailed")
    p.add_argument("--budgets", default=None, help="Path to budgets.json")
    p.add_argument("--tex-dir", dest="tex_dir", default=None, help="Directory with albedo.png, normal.png, mask_orm.png")
    p.add_argument("--profile", default=None, help="Optional budget profile override (hero|npc|creature|prop)")
    p.add_argument("--source-blend", dest="source_blend", default=None, help="Optional stage1_sanitized.blend for surface/silhouette & color fidelity gates")
    p.add_argument("--preserve-trim-uvs", action="store_true", help="Treat UVs as horizontally tiling trim-sheet UVs")
    p.add_argument("--skip-render", action="store_true", help="Skip contact sheet rendering (faster unit tests)")
    return p.parse_args(argv)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    lod0, lod1, lod2, arm, collider = find_scene_objects()
    profile_name, prof, qa = load_budgets(args.budgets, args.asset_type, args.profile)

    style = args.style
    if style == "auto":
        # Infer detailed if normal.png exists, else check scene metadata for stylized_quad vs faceted
        has_nrm = find_texture_file(args.tex_dir, ["normal.png", "normal_opengl.png"]) is not None
        sc_style = str(bpy.context.scene.get("forge3d_style", "faceted"))
        style = "detailed" if has_nrm else (sc_style if sc_style in ("faceted", "stylized_quad") else "faceted")

    preserved_trim_uvs = bool(args.preserve_trim_uvs or bpy.context.scene.get("forge3d_preserved_trim_uvs", False))
    if not preserved_trim_uvs and args.tex_dir:
        s3_json = os.path.join(os.path.dirname(os.path.abspath(args.tex_dir)), "stage3.json")
        if os.path.isfile(s3_json):
            try:
                with open(s3_json, "r", encoding="utf-8") as f:
                    preserved_trim_uvs = bool(json.load(f).get("preserved_trim_uvs", False))
            except Exception:
                pass

    uv_data = extract_uv_triangles(lod0) if lod0 is not None else None

    g1 = gate_01_tri_budget(lod0, lod1, lod2, collider, args.asset_type, prof, qa)
    g2 = gate_02_manifold(lod0, lod1, lod2, qa, style=style)
    g3 = gate_03_face_integrity(lod0, qa)
    g4 = gate_04_scale_grounding(lod0, lod1, lod2, arm, args.asset_type, qa)
    g5 = gate_05_limb_separation(lod0, arm, args.asset_type)
    g6, _uv_grid = gate_06_uv_quality(lod0, uv_data, qa, preserved_trim_uvs=preserved_trim_uvs)
    g7 = gate_07_head_texel_priority(lod0, arm, uv_data, args.asset_type, qa)
    g8, g9, tex_paths = gate_08_and_09_textures(uv_data, args.tex_dir, style, qa, preserved_trim_uvs=preserved_trim_uvs)
    g10 = gate_10_bone_cap(arm, args.asset_type, qa)
    g11 = gate_11_skin_cap(lod0, lod1, lod2, arm, qa, asset_type=args.asset_type)
    g12 = gate_12_unity_humanoid(arm, args.asset_type, qa)
    g13, pose_bad_verts = gate_13_six_pose_stress(lod0, arm, args.asset_type, qa)
    g14 = gate_14_cross_leg_bleed(lod0, arm, args.asset_type, qa)
    g15 = gate_15_joint_volume_retention(lod0, arm, args.asset_type, qa)
    g16, g17 = gate_16_and_17_fidelity(lod0, uv_data, tex_paths, args.source_blend, qa)
    g18 = gate_18_uv_aspect_stretch(lod0, qa)

    gates = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18]
    applicable = [g for g in gates if g["applicable"]]
    passed_count = sum(1 for g in applicable if g["passed"])
    failed_gates = [g["name"] for g in applicable if not g["passed"]]
    score = int(round(100.0 * passed_count / max(1, len(applicable))))
    verdict = "PASSED" if len(failed_gates) == 0 else "REJECTED"

    contact_png = os.path.join(args.out_dir, f"{args.name}_strict_judge.png")
    quad_ratio = 0.0
    has_vertex_colors = False
    weighted_normals = False
    if lod0 is not None and len(lod0.data.polygons) > 0:
        quads_cnt = sum(1 for p in lod0.data.polygons if len(p.vertices) == 4)
        quad_ratio = round(quads_cnt / float(len(lod0.data.polygons)), 3)
        has_vertex_colors = len(lod0.data.color_attributes) > 0
        weighted_normals = bool(getattr(lod0.data, "has_custom_normals", False))

    report = {
        "name": args.name,
        "type": args.asset_type,
        "style": style,
        "profile": profile_name,
        "quad_ratio": quad_ratio,
        "has_vertex_colors": has_vertex_colors,
        "weighted_normals": weighted_normals,
        "preserved_trim_uvs": preserved_trim_uvs,
        "verdict": verdict,
        "score": score,
        "applicable_gates": len(applicable),
        "passed_gates": passed_count,
        "failed_gates": failed_gates,
        "contact_sheet": contact_png,
        "gates": gates,
    }

    report_path = os.path.join(args.out_dir, "qa_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not args.skip_render:
        tmp_dir = os.path.join(args.out_dir, "_judge_tmp")
        try:
            render_contact_sheet(
                contact_png, args.name, args.asset_type, style,
                lod0, lod1, lod2, arm, collider,
                tex_paths, report, pose_bad_verts, tmp_dir,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[StrictJudge] {args.name} -> {verdict} ({score}/100) | passed {passed_count}/{len(applicable)}")
    if failed_gates:
        print(f"[StrictJudge] FAILED GATES: {', '.join(failed_gates)}")
        for g in gates:
            if g["applicable"] and not g["passed"]:
                print(f"  - G{g['id']:02d} {g['name']}: {'; '.join(g['issues'])}")
    print(f"[StrictJudge] Report: {report_path}")
    if not args.skip_render:
        print(f"[StrictJudge] Sheet:  {contact_png}")

    sys.exit(0 if verdict == "PASSED" else 2)


if __name__ == "__main__":
    main()
