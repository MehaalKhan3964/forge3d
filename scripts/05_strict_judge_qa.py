"""Stage 5: Forge3D Honest Quality Checks & Multi-View Turntable Comparison.

Evaluates a retopologized/rigged mobile asset (`Mesh_LOD0..3`) against its
original `Source_High` mesh via:
  1. 4-view Cycles turntable renders (`front`, `side`, `back`, `closeup`) of
     `Source_High` vs normal-map-lit `Mesh_LOD0`.
  2. Real visual metrics: Silhouette IoU, foreground-masked SSIM, perceptual
     distance (`lpips_alex` if installed, else 3-scale `ms_lab_grad_pyramid`),
     and close-up salient feature retention (eyes/mouth/fine details).
  3. 3D bidirectional BVH surface deviation & coherent outlier clustering to catch
     disappearing limbs, accessories, or fused/webbed bridges.
  4. Technical mesh, UV, bake, and optional rig integrity checks.
  5. Continuous honest 0.0-100.0 scoring (never prints 100/100 unless metrics
     actually justify perfection) and plain failure reporting.

CLI:
  blender -b <stage4_blend> -P 05_strict_judge_qa.py -- <out_dir> <name> \\
      --type <hero|humanoid|npc|clothes|creature|animal|prop|vehicle|weapon> \\
      --style <detailed|faceted|stylized_quad|auto> \\
      --budgets <budgets.json> --tex-dir <tex_dir> [--source-blend <stage1.blend>]

Exit codes:
  0 = PASSED
  2 = FAILED
  1 = Fatal error
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from honest_qa_metrics import (
    cluster_3d_outlier_points,
    compose_comparison_sheet,
    composite_over_bg,
    compute_closeup_feature_retention,
    compute_foreground_ssim,
    compute_honest_score,
    compute_perceptual_distance,
    compute_silhouette_metrics,
)

MANDATORY_HUMANOID_BONES = (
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
)

ALL_TYPES = (
    "humanoid",
    "hero",
    "npc",
    "clothes",
    "creature",
    "animal",
    "prop",
    "vehicle",
    "weapon",
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Forge3D Stage 5 Honest Quality Checks")
    p.add_argument("out_dir", help="Output directory for qa_report.json and comparison PNG")
    p.add_argument("name", help="Asset name")
    p.add_argument("--type", dest="asset_type", choices=list(ALL_TYPES), default="hero")
    p.add_argument("--style", choices=["detailed", "faceted", "stylized_quad", "auto"], default="auto")
    p.add_argument("--budgets", default=None, help="Path to config/budgets.json")
    p.add_argument("--tex-dir", dest="tex_dir", default=None, help="Directory with baked textures")
    p.add_argument("--profile", default=None, help="Optional budget profile override")
    p.add_argument("--source-blend", dest="source_blend", default=None, help="Path to stage1_sanitized.blend")
    p.add_argument("--target-tris", type=int, default=0, help="Explicit target LOD0 triangle budget")
    p.add_argument("--preserve-trim-uvs", action="store_true", help="Allow U-tiling trim UVs")
    p.add_argument(
        "--slot",
        default="auto",
        choices=["auto", "top", "bottom", "shoes", "hands", "hair", "accessory"],
        help="Modular clothes slot",
    )
    p.add_argument("--skip-render", action="store_true", help="Skip rendering comparison PNG (technical + 3D checks only)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Budgets & Scene Helpers
# ---------------------------------------------------------------------------


def load_budgets(budgets_path: str | None, asset_type: str, profile_override: str | None) -> tuple[str, dict, dict]:
    raw: dict = {}
    if budgets_path and os.path.isfile(budgets_path):
        with open(budgets_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

    t2p = raw.get("type_to_profile", {})
    prof_name = profile_override or t2p.get(asset_type, asset_type)
    profiles = raw.get("profiles", {})
    if prof_name not in profiles:
        prof_name = "hero"
    prof = profiles.get(prof_name, {"lod0_max_tris": 5000, "max_bones": 55, "stylized_max_bones": 28})
    qa = raw.get("qa", {})
    return prof_name, prof, qa


def find_scene_objects() -> tuple[list[bpy.types.Object], bpy.types.Object | None, bpy.types.Object | None]:
    lods: list[bpy.types.Object] = []
    for k in range(4):
        o = bpy.data.objects.get(f"Mesh_LOD{k}")
        if o is not None and o.type == "MESH":
            lods.append(o)
    if not lods:
        found: dict[int, bpy.types.Object] = {}
        for o in bpy.data.objects:
            if o.type != "MESH" or o.name == "Source_High":
                continue
            low = o.name.lower()
            for k in range(4):
                if low.endswith(f"lod{k}") and k not in found:
                    found[k] = o
        for k in sorted(found):
            lods.append(found[k])

    arm = bpy.data.objects.get("Armature")
    if arm is None or arm.type != "ARMATURE":
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        arm = arms[0] if arms else None

    col = next((o for o in bpy.data.objects if o.type == "MESH" and o.name.upper().endswith("_COL")), None)
    return lods, arm, col


def reset_armature_pose(arm: bpy.types.Object | None) -> None:
    if arm is None or arm.type != "ARMATURE":
        return
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))
    bpy.context.view_layer.update()


def world_vertices_np(obj: bpy.types.Object) -> np.ndarray:
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co @ mw[:3, :3].T + mw[:3, 3]


def resolve_source_high(out_dir: str, source_blend_arg: str | None) -> tuple[bpy.types.Object | None, str | None]:
    src_blend = source_blend_arg
    if not src_blend or not os.path.isfile(src_blend):
        cand = Path(out_dir).resolve().parent / "stage1_sanitized.blend"
        if cand.is_file():
            src_blend = str(cand)

    if src_blend and os.path.isfile(src_blend):
        existing = bpy.data.objects.get("Source_High")
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        before = set(bpy.data.objects)
        with bpy.data.libraries.load(src_blend, link=False) as (data_from, data_to):
            if "Source_High" in data_from.objects:
                data_to.objects = ["Source_High"]
        for o in bpy.data.objects:
            if o not in before and o.type == "MESH":
                if o.name not in bpy.context.scene.collection.objects:
                    bpy.context.scene.collection.objects.link(o)
                return o, src_blend

    return bpy.data.objects.get("Source_High"), src_blend


def find_texture_file(tex_dir: str | None, candidates: list[str]) -> str | None:
    if not tex_dir or not os.path.isdir(tex_dir):
        return None
    low_map = {fn.lower(): fn for fn in os.listdir(tex_dir)}
    for cand in candidates:
        hit = low_map.get(cand.lower())
        if hit:
            return os.path.join(tex_dir, hit)
    return None


def ensure_normal_lit_material(lod0: bpy.types.Object, tex_dir: str | None) -> None:
    """Ensure Mesh_LOD0 uses a tangent-space normal-map-lit Principled BSDF for QA renders."""
    alb_p = find_texture_file(tex_dir, ["albedo.png", "basecolor.png", "diffuse.png"])
    nrm_p = find_texture_file(tex_dir, ["normal.png", "normal_opengl.png", "normals.png"])
    orm_p = find_texture_file(tex_dir, ["mask_orm.png", "orm.png", "mask.png"])
    ao_p = find_texture_file(tex_dir, ["ao.png", "ambient_occlusion.png"])
    em_p = find_texture_file(tex_dir, ["emission.png", "emissive.png"])

    if not alb_p or not nrm_p:
        return

    # Check if LOD0 already has a material wired with both albedo and ShaderNodeNormalMap
    for m in lod0.data.materials:
        if m and m.node_tree:
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and bsdf.inputs["Normal"].is_linked and bsdf.inputs["Base Color"].is_linked:
                return

    mat = bpy.data.materials.new("_HonestQA_LitMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (540, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    img_a = bpy.data.images.load(alb_p, check_existing=False)
    img_a.colorspace_settings.name = "sRGB"
    n_alb = nt.nodes.new("ShaderNodeTexImage")
    n_alb.image = img_a
    n_alb.location = (-380, 220)

    if ao_p:
        img_ao = bpy.data.images.load(ao_p, check_existing=False)
        img_ao.colorspace_settings.name = "Non-Color"
        n_ao = nt.nodes.new("ShaderNodeTexImage")
        n_ao.image = img_ao
        n_ao.location = (-380, 480)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 0.05
        mix.location = (-100, 300)
        nt.links.new(n_alb.outputs["Color"], mix.inputs[6])
        nt.links.new(n_ao.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])

    img_n = bpy.data.images.load(nrm_p, check_existing=False)
    img_n.colorspace_settings.name = "Non-Color"
    n_nrm = nt.nodes.new("ShaderNodeTexImage")
    n_nrm.image = img_n
    n_nrm.location = (-380, -260)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = 1.0
    nmap.location = (-80, -260)
    nt.links.new(n_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if orm_p:
        img_o = bpy.data.images.load(orm_p, check_existing=False)
        img_o.colorspace_settings.name = "Non-Color"
        n_o = nt.nodes.new("ShaderNodeTexImage")
        n_o.image = img_o
        n_o.location = (-380, -10)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-110, 20)
        nt.links.new(n_o.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.use_clamp = True
        inv.inputs[0].default_value = 1.0
        inv.location = (-110, -120)
        nt.links.new(n_o.outputs["Alpha"], inv.inputs[1])
        nt.links.new(inv.outputs["Value"], bsdf.inputs["Roughness"])

    if em_p and "Emission Color" in bsdf.inputs:
        img_e = bpy.data.images.load(em_p, check_existing=False)
        img_e.colorspace_settings.name = "sRGB"
        n_e = nt.nodes.new("ShaderNodeTexImage")
        n_e.image = img_e
        n_e.location = (-380, -480)
        nt.links.new(n_e.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0

    lod0.data.materials.clear()
    lod0.data.materials.append(mat)
    for p in lod0.data.polygons:
        p.material_index = 0


# ---------------------------------------------------------------------------
# Technical Integrity Checks (Mesh, UV/Bake, Rig)
# ---------------------------------------------------------------------------


def _count_tris(obj: bpy.types.Object | None) -> int:
    if obj is None or obj.type != "MESH":
        return 0
    return sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)


def _outward_normal_ratio(obj: bpy.types.Object) -> float:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.normal_update()

    total = len(bm.faces)
    if total == 0:
        bm.free()
        return 0.0

    visited: set[int] = set()
    outward = 0
    bvh = None
    for f in bm.faces:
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

        comp_edges = {e for cf in comp for e in cf.edges}
        is_closed = all(e.is_manifold and e.is_contiguous for e in comp_edges)
        if is_closed:
            sv = sum(cf.verts[0].co.dot(cf.verts[1].co.cross(cf.verts[2].co)) for cf in comp) / 6.0
            if sv > 0.0:
                outward += len(comp)
        else:
            if bvh is None:
                bvh = BVHTree.FromBMesh(bm)
            for cf in comp:
                n = cf.normal.normalized()
                if n.length < 1e-6:
                    continue
                origin = cf.calc_center_median() + n * 1e-4
                hits = 0
                for _ in range(32):
                    loc, _n, _idx, _d = bvh.ray_cast(origin, n)
                    if loc is None:
                        break
                    hits += 1
                    origin = loc + n * 1e-4
                if hits % 2 == 0:
                    outward += 1

    bm.free()
    return float(outward) / float(total)


def check_mesh_integrity(
    lod0: bpy.types.Object | None,
    lod_objs: list[bpy.types.Object],
    prof: dict,
    qa: dict,
    target_tris: int,
) -> dict:
    budget = target_tris if target_tris > 0 else int(prof.get("lod0_max_tris", 5000))
    min_outward = min(0.99, float(qa.get("outward_normals_min", 0.99)))

    if lod0 is None:
        return {
            "name": "mesh_integrity",
            "title": "Mesh Topology & Budget Integrity",
            "applicable": True,
            "passed": False,
            "metrics": {"lod0_tris": 0, "target_tris": budget},
            "failures": ["Mesh_LOD0 is missing from the scene."],
            "warnings": [],
        }

    bm = bmesh.new()
    bm.from_mesh(lod0.data)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    n_polys = max(1, len(bm.faces))
    quad_ratio = float(quads) / float(n_polys)
    bm.free()

    lod0_tris = _count_tris(lod0)
    lod_tris = {f"LOD{i}": _count_tris(o) for i, o in enumerate(lod_objs)}
    outward_ratio = _outward_normal_ratio(lod0)

    failures: list[str] = []
    warnings: list[str] = []
    if lod0_tris > budget:
        failures.append(f"LOD0 triangle count {lod0_tris} exceeds target budget {budget}.")
    if nm_edges > 0:
        failures.append(f"Mesh_LOD0 has {nm_edges} non-manifold edges (must be 0).")
    if loose_verts > 0:
        failures.append(f"Mesh_LOD0 has {loose_verts} loose disconnected vertices (must be 0).")
    if zero_faces > 0:
        failures.append(f"Mesh_LOD0 has {zero_faces} zero-area degenerate faces (must be 0).")
    if outward_ratio < min_outward:
        failures.append(f"Outward normal consistency is {outward_ratio*100:.1f}% (< {min_outward*100:.1f}% required).")
    if quad_ratio < 0.70:
        warnings.append(f"Low quad ratio on Mesh_LOD0: {quad_ratio*100:.1f}% (< 70%).")

    return {
        "name": "mesh_integrity",
        "title": "Mesh Topology & Budget Integrity",
        "applicable": True,
        "passed": len(failures) == 0,
        "metrics": {
            "lod0_tris": lod0_tris,
            "target_tris": budget,
            "lod_tris": lod_tris,
            "quad_ratio": round(quad_ratio, 4),
            "non_manifold_edges": nm_edges,
            "loose_verts": loose_verts,
            "zero_area_faces": zero_faces,
            "outward_normal_ratio": round(outward_ratio, 4),
        },
        "failures": failures,
        "warnings": warnings,
    }


def _rasterize_uvs(uv_tris: np.ndarray, res: int = 512, inset_px: float = 0.35, wrap_u: bool = False) -> np.ndarray:
    grid = np.zeros((res, res), dtype=np.int32)
    if len(uv_tris) == 0:
        return grid
    pts = uv_tris * float(res)
    if wrap_u:
        pts[:, :, 0] -= np.floor(pts[:, :, 0].min(axis=1, keepdims=True) / float(res)) * float(res)
    if inset_px > 0.0:
        c = pts.mean(axis=1, keepdims=True)
        v = pts - c
        ln = np.linalg.norm(v, axis=2, keepdims=True)
        pts = c + v * np.clip((ln - inset_px) / np.maximum(ln, 1e-8), 0.0, 1.0)
    mins = np.floor(pts.min(axis=1)).astype(np.int32)
    maxs = np.ceil(pts.max(axis=1)).astype(np.int32)
    for i in range(len(pts)):
        x0 = int(mins[i, 0]) if wrap_u else max(0, int(mins[i, 0]))
        y0 = max(0, int(mins[i, 1]))
        x1 = min(x0 + res - 1, int(maxs[i, 0])) if wrap_u else min(res - 1, int(maxs[i, 0]))
        y1 = min(res - 1, int(maxs[i, 1]))
        if x1 < x0 or y1 < y0:
            continue
        ax, ay = pts[i, 0]
        bx, by = pts[i, 1]
        cx, cy = pts[i, 2]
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
        if inside.any():
            if wrap_u:
                grid[y0 : y1 + 1, np.arange(x0, x1 + 1, dtype=np.int32) % res] += inside.astype(np.int32)
            else:
                grid[y0 : y1 + 1, x0 : x1 + 1] += inside.astype(np.int32)
    return grid


def _load_image_np(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return np.clip(arr.reshape(h, w, 4)[::-1], 0.0, 1.0)


def check_uv_and_bake_integrity(
    lod0: bpy.types.Object | None, tex_dir: str | None, preserved_trim_uvs: bool, qa: dict
) -> dict:
    failures: list[str] = []
    warnings: list[str] = []

    if lod0 is None or lod0.data.uv_layers.active is None:
        return {
            "name": "bake_and_uv_integrity",
            "title": "UV Layout & Baked Texture Integrity",
            "applicable": True,
            "passed": False,
            "metrics": {"uv_coverage": 0.0, "uv_overlap": 1.0},
            "failures": ["Mesh_LOD0 has no active UV map."],
            "warnings": [],
        }

    bm = bmesh.new()
    bm.from_mesh(lod0.data)
    uv_layer = bm.loops.layers.uv.active
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    uv_tris = np.zeros((len(bm.faces), 3, 2), dtype=np.float32)
    uv_areas = np.zeros(len(bm.faces), dtype=np.float64)
    for i, f in enumerate(bm.faces):
        for j in range(3):
            uv = f.loops[j][uv_layer].uv
            uv_tris[i, j] = (uv.x, uv.y)
        u0, u1, u2 = uv_tris[i, 0], uv_tris[i, 1], uv_tris[i, 2]
        uv_areas[i] = abs((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u2[0] - u0[0]) * (u1[1] - u0[1])) * 0.5
    bm.free()

    zero_uv = int(np.sum(uv_areas < 1e-9))
    grid = _rasterize_uvs(uv_tris, res=512, inset_px=0.35, wrap_u=preserved_trim_uvs)
    cov_px = int(np.count_nonzero(grid > 0))
    ov_px = int(np.count_nonzero(grid > 1))
    uv_coverage = float(cov_px) / float(512 * 512)
    uv_overlap = 0.0 if preserved_trim_uvs else (float(ov_px) / float(max(1, cov_px)))

    if not preserved_trim_uvs:
        min_cov = float(qa.get("uv_cov", 0.65))
        max_overlap = float(qa.get("uv_overlap_max", 0.02))
        if uv_coverage < min_cov:
            failures.append(f"UV coverage {uv_coverage:.1%} is below {min_cov:.1%} minimum.")
        if uv_overlap > max_overlap:
            failures.append(f"UV overlap {uv_overlap:.2%} exceeds {max_overlap:.2%} maximum.")
    if zero_uv > int(qa.get("zero_area_uv_tris_max", 0)):
        failures.append(f"{zero_uv} zero-area UV triangles found.")

    alb_p = find_texture_file(tex_dir, ["albedo.png", "basecolor.png", "diffuse.png"])
    nrm_p = find_texture_file(tex_dir, ["normal.png", "normal_opengl.png", "normals.png"])

    nrm_blue_mean = 0.0
    nrm_rg_std = 0.0
    if not alb_p:
        failures.append("Baked albedo.png texture is missing.")
    if not nrm_p:
        failures.append("Baked tangent-space normal.png texture is missing.")
    else:
        narr = _load_image_np(nrm_p)
        mask = grid > 0
        if narr.shape[0] != 512 or narr.shape[1] != 512:
            ys = np.linspace(0, narr.shape[0] - 1, 512).astype(np.int32)
            xs = np.linspace(0, narr.shape[1] - 1, 512).astype(np.int32)
            nsamp = narr[np.ix_(ys, xs)]
        else:
            nsamp = narr
        n_fg = nsamp[mask[::-1]] if mask.any() else nsamp.reshape(-1, 4)
        nrm_blue_mean = float(n_fg[:, 2].mean())
        nrm_rg_std = float(0.5 * (n_fg[:, 0].std() + n_fg[:, 1].std()))
        min_blue = float(qa.get("normal_blue_mean_min", 0.75))
        if nrm_blue_mean < min_blue:
            failures.append(f"Normal map +Z blue channel mean {nrm_blue_mean:.2f} < {min_blue:.2f} (inverted or corrupt tangent bake).")
        if nrm_rg_std < 0.004:
            warnings.append(f"Normal map R/G detail variance is nearly flat (std={nrm_rg_std:.4f}).")

    return {
        "name": "bake_and_uv_integrity",
        "title": "UV Layout & Baked Texture Integrity",
        "applicable": True,
        "passed": len(failures) == 0,
        "metrics": {
            "uv_coverage": round(uv_coverage, 4),
            "uv_overlap": round(uv_overlap, 4),
            "zero_area_uv_tris": zero_uv,
            "has_albedo": bool(alb_p),
            "has_normal": bool(nrm_p),
            "normal_blue_mean": round(nrm_blue_mean, 4),
            "normal_rg_std": round(nrm_rg_std, 4),
        },
        "failures": failures,
        "warnings": warnings,
    }


def check_rig_integrity(
    lod0: bpy.types.Object | None,
    arm: bpy.types.Object | None,
    asset_type: str,
    prof: dict,
) -> dict:
    if arm is None:
        return {
            "name": "rig_integrity",
            "title": "Rig & Skin Weight Integrity",
            "applicable": False,
            "passed": True,
            "metrics": {"bone_count": 0, "max_weights_per_vert": 0, "unweighted_verts": 0},
            "failures": [],
            "warnings": [],
        }

    deform_bones = [b.name for b in arm.data.bones if b.use_deform]
    bone_count = len(deform_bones)
    max_bones = int(prof.get("max_bones", 55))
    failures: list[str] = []
    warnings: list[str] = []

    if bone_count > max_bones:
        failures.append(f"Deform bone count {bone_count} exceeds profile cap ({max_bones}).")

    if asset_type in ("humanoid", "hero", "npc"):
        missing_bones = [b for b in MANDATORY_HUMANOID_BONES if b not in arm.data.bones]
        if missing_bones:
            failures.append(f"Missing mandatory Mecanim bones: {', '.join(missing_bones[:6])}.")

    max_w = 0
    unweighted = 0
    if lod0 is not None:
        vg_names = {g.index: g.name for g in lod0.vertex_groups}
        bone_set = {b.name for b in arm.data.bones}
        for v in lod0.data.vertices:
            ws = [g.weight for g in v.groups if vg_names.get(g.group) in bone_set and g.weight > 1e-4]
            if len(ws) == 0:
                unweighted += 1
            if len(ws) > max_w:
                max_w = len(ws)

    if max_w > 4:
        failures.append(f"Vertex skin weight count {max_w} exceeds mobile cap of 4 weights/vertex.")
    if unweighted > 0:
        failures.append(f"{unweighted} vertices on Mesh_LOD0 have zero rig weights.")

    return {
        "name": "rig_integrity",
        "title": "Rig & Skin Weight Integrity",
        "applicable": True,
        "passed": len(failures) == 0,
        "metrics": {
            "bone_count": bone_count,
            "max_bones_allowed": max_bones,
            "max_weights_per_vert": max_w,
            "unweighted_verts": unweighted,
        },
        "failures": failures,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 3D Bidirectional BVH Deviation & Outlier Clustering
# ---------------------------------------------------------------------------


def evaluate_3d_deviation(
    src: bpy.types.Object, lod0: bpy.types.Object, dist_thresh_ratio: float
) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    src_pts = world_vertices_np(src)
    out_pts = world_vertices_np(lod0)
    bmin = src_pts.min(axis=0)
    bmax = src_pts.max(axis=0)
    diag = max(float(np.linalg.norm(bmax - bmin)), 0.1)

    if len(src_pts) > 25000:
        idx = np.linspace(0, len(src_pts) - 1, 25000, dtype=np.int32)
        src_sample = src_pts[idx]
    else:
        src_sample = src_pts

    bvh_out = BVHTree.FromObject(lod0, deps)
    d_so = np.empty(len(src_sample), dtype=np.float64)
    for i, p in enumerate(src_sample):
        loc, _n, _f, dist = bvh_out.find_nearest(Vector((p[0], p[1], p[2])))
        d_so[i] = dist if loc is not None else diag

    # Filter out strictly-internal occluded Source_High vertices (e.g., inner cavity/hair shells)
    d_so_ext = d_so.copy()
    outlier_thresh = dist_thresh_ratio * diag
    parity_dirs = (Vector((1.0, 0.0, 0.0)), Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0)))
    for i in np.where(d_so > outlier_thresh)[0]:
        pt_v = Vector((src_sample[i, 0], src_sample[i, 1], src_sample[i, 2]))
        inside_votes = 0
        for pdir in parity_dirs:
            hits = 0
            orig = pt_v + pdir * 1e-4
            for _ in range(16):
                hl, _hn, _hf, _hd = bvh_out.ray_cast(orig, pdir)
                if hl is None:
                    break
                hits += 1
                orig = hl + pdir * 1e-4
            if hits % 2 == 1:
                inside_votes += 1
        if inside_votes >= 2:
            d_so_ext[i] = 0.0

    bvh_src = BVHTree.FromObject(src, deps)
    d_os = np.empty(len(out_pts), dtype=np.float64)
    for i, p in enumerate(out_pts):
        loc, _n, _f, dist = bvh_src.find_nearest(Vector((p[0], p[1], p[2])))
        d_os[i] = dist if loc is not None else diag

    lost_clusters = cluster_3d_outlier_points(
        src_sample, d_so_ext, bmin, bmax, diag, dist_thresh_ratio=dist_thresh_ratio, cell_ratio=0.030
    )
    fused_clusters = cluster_3d_outlier_points(
        out_pts, d_os, bmin, bmax, diag, dist_thresh_ratio=dist_thresh_ratio, cell_ratio=0.030
    )

    return {
        "diag": diag,
        "bmin": bmin,
        "bmax": bmax,
        "p95_src_to_out_ratio": round(float(np.percentile(d_so_ext, 95)) / diag, 5),
        "p99_src_to_out_ratio": round(float(np.percentile(d_so_ext, 99)) / diag, 5),
        "p95_out_to_src_ratio": round(float(np.percentile(d_os, 95)) / diag, 5),
        "lost_3d_clusters": lost_clusters,
        "fused_3d_clusters": fused_clusters,
    }


# ---------------------------------------------------------------------------
# Cycles 4-View Turntable & Close-Up Framing + Rendering
# ---------------------------------------------------------------------------


def configure_cycles_studio(bmin: np.ndarray, bmax: np.ndarray) -> bpy.types.Object:
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        if o.name.startswith("_HQA_"):
            bpy.data.objects.remove(o, do_unlink=True)

    sc.render.engine = "CYCLES"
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
    for d in prefs.devices:
        d.use = d.type == chosen
    sc.cycles.device = "GPU" if chosen != "CPU" else "CPU"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.render.film_transparent = True
    sc.render.resolution_x = 512
    sc.render.resolution_y = 512
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("_HQA_World")
    if world.node_tree is None:
        world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.70
    sc.world = world

    center = Vector(0.5 * (bmin + bmax))
    diag = max(float(np.linalg.norm(bmax - bmin)), 0.1)
    for lname, off, base_e, sz_f, col in (
        ("_HQA_Key", (-1.0, -1.35, 1.25), 3.0, 0.85, (1.0, 0.98, 0.95)),
        ("_HQA_Fill", (1.25, -1.05, 0.65), 1.5, 1.15, (0.90, 0.94, 1.0)),
        ("_HQA_Rim", (0.15, 1.40, 1.10), 2.3, 0.85, (0.95, 0.97, 1.0)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = base_e * (diag * diag) * 14.0
        ld.size = sz_f * diag
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        lo.location = center + Vector(off) * diag
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("_HQA_Cam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("_HQA_Cam", cam_d)
    sc.collection.objects.link(cam_o)
    sc.camera = cam_o
    return cam_o


def _aim_camera_bbox(
    cam_o: bpy.types.Object,
    bmin: np.ndarray,
    bmax: np.ndarray,
    view_dir: Vector,
    pad: float = 1.15,
) -> None:
    center = Vector(0.5 * (bmin + bmax))
    ext = bmax - bmin
    v = view_dir.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(v.z) < 0.95 else Vector((0.0, 1.0, 0.0))
    right = up_ref.cross(v).normalized()
    up = v.cross(right).normalized()
    # Projected half-extent along camera plane so subject fits cleanly inside FOV
    hx = 0.5 * (abs(right.x) * ext[0] + abs(right.y) * ext[1] + abs(right.z) * ext[2])
    hy = 0.5 * (abs(up.x) * ext[0] + abs(up.y) * ext[1] + abs(up.z) * ext[2])
    radius = max(hx, hy, 0.05)
    fov = cam_o.data.angle_y if hasattr(cam_o.data, "angle_y") else math.radians(39.0)
    dist = (radius * pad) / max(math.tan(fov * 0.5), 0.15)
    cam_o.data.clip_start = max(0.002, dist * 0.02)
    cam_o.data.clip_end = max(50.0, dist * 20.0)
    cam_o.location = center + v * dist
    cam_o.rotation_euler = (center - cam_o.location).to_track_quat("-Z", "Y").to_euler()


def _dir_from_angles(az_deg: float, el_deg: float) -> Vector:
    ar = math.radians(az_deg)
    er = math.radians(el_deg)
    return Vector((math.sin(ar) * math.cos(er), -math.cos(ar) * math.cos(er), math.sin(er))).normalized()


def _compute_closeup_box_and_dir(
    src: bpy.types.Object,
    arm: bpy.types.Object | None,
    asset_type: str,
    bmin: np.ndarray,
    bmax: np.ndarray,
    diag: float,
) -> tuple[np.ndarray, np.ndarray, Vector]:
    pts = world_vertices_np(src)
    has_head_bone = arm is not None and "Head" in arm.data.bones
    if asset_type in ("humanoid", "hero", "npc") or has_head_bone:
        neck_z = float(bmin[2] + 0.81 * (bmax[2] - bmin[2]))
        if arm is not None:
            hb = arm.data.bones.get("Neck") or arm.data.bones.get("Head")
            if hb is not None:
                neck_z = float((arm.matrix_world @ hb.head_local).z)
        hpts = pts[pts[:, 2] >= neck_z]
        if len(hpts) >= 24:
            hmin = hpts.min(axis=0)
            hmax = hpts.max(axis=0)
            az = 25.0 if (asset_type in ("creature", "animal") and not asset_type in ("humanoid", "hero", "npc")) else 0.0
            return hmin, hmax, _dir_from_angles(az, 2.0)

    # Generic high-detail zone discovery for props/vehicles/weapons/creatures without Head bone
    me = src.data
    n_v = len(me.vertices)
    nrm_flat = np.empty(n_v * 3, dtype=np.float64)
    me.vertices.foreach_get("normal", nrm_flat)
    nrms = nrm_flat.reshape(n_v, 3) @ np.array(src.matrix_world, dtype=np.float64)[:3, :3].T

    # Measure local normal variation across sampled vertices using mesh edges
    detail = np.zeros(n_v, dtype=np.float64)
    if len(me.edges) > 0:
        ek = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", ek)
        ek = ek.reshape(-1, 2)
        dots = np.sum(nrms[ek[:, 0]] * nrms[ek[:, 1]], axis=1)
        ang = 1.0 - np.clip(dots, -1.0, 1.0)
        np.add.at(detail, ek[:, 0], ang)
        np.add.at(detail, ek[:, 1], ang)

    cand_idx = np.linspace(0, n_v - 1, min(n_v, 300), dtype=np.int32)
    rad = 0.18 * diag
    rad2 = rad * rad
    best_score = -1.0
    best_mask = None
    best_center = 0.5 * (bmin + bmax)
    for ci in cand_idx:
        c = pts[ci]
        d2 = np.sum((pts - c) ** 2, axis=1)
        mask = d2 <= rad2
        if int(mask.sum()) < 12:
            continue
        sc = float(detail[mask].sum())
        if sc > best_score:
            best_score = sc
            best_mask = mask
            best_center = c

    if best_mask is None:
        return bmin, bmax, _dir_from_angles(25.0, 15.0)

    rpts = pts[best_mask]
    mean_n = nrms[best_mask].mean(axis=0)
    ln = float(np.linalg.norm(mean_n))
    vdir = Vector((mean_n[0], mean_n[1], mean_n[2])).normalized() if ln > 1e-4 else _dir_from_angles(25.0, 15.0)
    return rpts.min(axis=0), rpts.max(axis=0), vdir


def _set_visible_mesh(keep: bpy.types.Object) -> None:
    for o in bpy.data.objects:
        if o.type == "MESH":
            hide = o != keep
            o.hide_render = hide
            o.hide_viewport = hide


def evaluate_visual_turntable(
    src: bpy.types.Object,
    lod0: bpy.types.Object,
    arm: bpy.types.Object | None,
    asset_type: str,
    bmin: np.ndarray,
    bmax: np.ndarray,
    diag: float,
) -> tuple[dict, dict]:
    reset_armature_pose(arm)
    cam_o = configure_cycles_studio(bmin, bmax)
    close_min, close_max, close_dir = _compute_closeup_box_and_dir(src, arm, asset_type, bmin, bmax, diag)

    view_specs = [
        ("front", bmin, bmax, _dir_from_angles(0.0, 5.0), 1.15),
        ("side", bmin, bmax, _dir_from_angles(90.0, 5.0), 1.15),
        ("back", bmin, bmax, _dir_from_angles(180.0, 5.0), 1.15),
        ("closeup", close_min, close_max, close_dir, 1.05),
    ]

    sc = bpy.context.scene
    per_view: dict[str, dict] = {}
    views_for_sheet: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="forge3d_hqa_") as tmp_dir:
        for vkey, vmin, vmax, vdir, pad in view_specs:
            _aim_camera_bbox(cam_o, vmin, vmax, vdir, pad=pad)

            _set_visible_mesh(src)
            p_src = os.path.join(tmp_dir, f"{vkey}_src.png")
            sc.render.filepath = p_src
            bpy.ops.render.render(write_still=True)

            _set_visible_mesh(lod0)
            p_out = os.path.join(tmp_dir, f"{vkey}_out.png")
            sc.render.filepath = p_out
            bpy.ops.render.render(write_still=True)

            rgba_s = _load_image_np(p_src)
            rgba_o = _load_image_np(p_out)
            rgb_s, a_s = composite_over_bg(rgba_s)
            rgb_o, a_o = composite_over_bg(rgba_o)

            sil = compute_silhouette_metrics(a_s, a_o)
            m_s = a_s > 0.5
            m_o = a_o > 0.5
            ssim_d = compute_foreground_ssim(rgb_s, rgb_o, m_s, m_o)
            pdist = compute_perceptual_distance(rgb_s, rgb_o, m_s, m_o)

            vm = {
                "iou": sil["iou"],
                "recall": sil["recall"],
                "precision": sil["precision"],
                "largest_missing_frac": sil["largest_missing_frac"],
                "largest_extra_frac": sil["largest_extra_frac"],
                "missing_blobs": sil["missing_blobs"],
                "extra_blobs": sil["extra_blobs"],
                "ssim_rgb": ssim_d["ssim_rgb"],
                "ssim_luma": ssim_d["ssim_luma"],
                "perceptual_dist": pdist["distance"],
                "perceptual_backend": pdist["backend"],
                "ms_lab_grad_distance": pdist["ms_lab_grad_distance"],
            }
            if vkey == "closeup":
                feat = compute_closeup_feature_retention(rgb_s, rgb_o, m_s, m_o)
                vm["closeup_features"] = feat

            per_view[vkey] = vm
            views_for_sheet[vkey] = {"src_rgb": rgb_s, "out_rgb": rgb_o, "metrics": vm}

    _set_visible_mesh(lod0)
    return per_view, views_for_sheet


# ---------------------------------------------------------------------------
# Gate Aggregation & Verdict
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    profile_name, prof, qa = load_budgets(args.budgets, args.asset_type, args.profile)
    lod_objs, arm, collider = find_scene_objects()
    lod0 = lod_objs[0] if lod_objs else None

    src, resolved_src_blend = resolve_source_high(args.out_dir, args.source_blend)
    if lod0 is None or src is None:
        msg = "Missing Mesh_LOD0" if lod0 is None else f"Missing Source_High (tried --source-blend={args.source_blend})"
        print(f"[HonestQA] ERROR: {msg}", file=sys.stderr)
        return 1

    reset_armature_pose(arm)
    ensure_normal_lit_material(lod0, args.tex_dir)

    warnings: list[str] = []
    # Check Stage 1 debris strip ratio if adjacent stage1.json exists
    if resolved_src_blend:
        s1_json = os.path.join(os.path.dirname(os.path.abspath(resolved_src_blend)), "stage1.json")
        if os.path.isfile(s1_json):
            try:
                s1 = json.loads(Path(s1_json).read_text(encoding="utf-8"))
                raw_tris = max(1, int(s1.get("raw_stats", {}).get("triangles", 0)))
                removed = int(s1.get("debris", {}).get("faces_removed", 0))
                if removed / float(raw_tris) > 0.10:
                    warnings.append(
                        f"Stage 1 removed {removed}/{raw_tris} faces ({removed*100.0/raw_tris:.1f}%) as debris."
                    )
            except Exception:
                pass

    style = args.style
    if style == "auto":
        style = str(bpy.context.scene.get("forge3d_style", "detailed"))

    preserved_trim_uvs = bool(args.preserve_trim_uvs or bpy.context.scene.get("forge3d_preserved_trim_uvs", False))

    # Technical gates
    g_mesh = check_mesh_integrity(lod0, lod_objs, prof, qa, args.target_tris)
    g_uv = check_uv_and_bake_integrity(lod0, args.tex_dir, preserved_trim_uvs, qa)
    g_rig = check_rig_integrity(lod0, arm, args.asset_type, prof)

    # 3D bidirectional deviation
    miss_ratio_thr = float(qa.get("surface_3d_miss_dist_ratio", 0.025))
    dev3d = evaluate_3d_deviation(src, lod0, miss_ratio_thr)

    # 4-view visual turntable
    per_view: dict[str, dict] = {}
    views_for_sheet: dict[str, dict] = {}
    if not args.skip_render:
        per_view, views_for_sheet = evaluate_visual_turntable(
            src, lod0, arm, args.asset_type, dev3d["bmin"], dev3d["bmax"], dev3d["diag"]
        )

    # Aggregate visual + feature gates
    iou_mean_min = float(qa.get("turntable_iou_mean_min", 0.85))
    iou_min_thr = float(qa.get("turntable_iou_min", 0.80))
    cu_iou_min = float(qa.get("closeup_iou_min", 0.82))
    ssim_mean_min = float(qa.get("turntable_ssim_mean_min", 0.72))
    cu_ssim_min = float(qa.get("closeup_ssim_min", 0.42))
    pdist_max = float(qa.get("perceptual_dist_max", 0.28))
    cu_pdist_max = float(qa.get("closeup_perceptual_dist_max", 0.24))
    feat_rec_min = float(qa.get("closeup_feature_recall_min", 0.55))
    feat_eng_min = float(qa.get("closeup_feature_energy_min", 0.45))
    miss_blob_max = float(qa.get("silhouette_missing_blob_max", 0.012))
    extra_blob_max = float(qa.get("silhouette_extra_blob_max", 0.025))

    ious = [per_view[k]["iou"] for k in ("front", "side", "back", "closeup") if k in per_view]
    ssims = [per_view[k]["ssim_rgb"] for k in ("front", "side", "back", "closeup") if k in per_view]
    turn_ssims = [per_view[k]["ssim_rgb"] for k in ("front", "side", "back") if k in per_view]
    pdists = [per_view[k]["perceptual_dist"] for k in ("front", "side", "back", "closeup") if k in per_view]

    mean_iou = float(np.mean(ious)) if ious else 0.0
    min_iou = float(np.min(ious)) if ious else 0.0
    cu_iou = float(per_view.get("closeup", {}).get("iou", 0.0))
    turn_ssim_mean = float(np.mean(turn_ssims)) if turn_ssims else 0.0
    mean_ssim = float(np.mean(ssims)) if ssims else 0.0
    cu_ssim = float(per_view.get("closeup", {}).get("ssim_rgb", 0.0))
    mean_pdist = float(np.mean(pdists)) if pdists else 1.0
    cu_pdist = float(per_view.get("closeup", {}).get("perceptual_dist", 1.0))
    pbackend = per_view.get("front", {}).get("perceptual_backend", "skipped")

    cu_feat = per_view.get("closeup", {}).get(
        "closeup_features",
        {"has_salient_features": False, "feature_recall": 1.0, "feature_energy_ratio": 1.0, "missing_salient_blobs": []},
    )

    # Gate 1: Silhouette IoU
    sil_failures: list[str] = []
    if not args.skip_render:
        if mean_iou < iou_mean_min:
            sil_failures.append(f"Mean turntable silhouette IoU {mean_iou:.3f} < {iou_mean_min:.2f}.")
        for vk in ("front", "side", "back"):
            viou = per_view[vk]["iou"]
            if viou < iou_min_thr:
                sil_failures.append(f"{vk.capitalize()} silhouette IoU {viou:.3f} < {iou_min_thr:.2f}.")
        if cu_iou < cu_iou_min:
            sil_failures.append(f"Close-up silhouette IoU {cu_iou:.3f} < {cu_iou_min:.2f}.")
    g_sil = {
        "name": "silhouette_iou",
        "title": "Turntable Silhouette IoU",
        "applicable": not args.skip_render,
        "passed": len(sil_failures) == 0,
        "metrics": {"mean_iou": round(mean_iou, 4), "min_iou": round(min_iou, 4), "closeup_iou": round(cu_iou, 4)},
        "failures": sil_failures,
        "warnings": [],
    }

    # Gate 2: Normal-Lit Render Fidelity (turntable SSIM + close-up perceptual & SSIM guard)
    vis_failures: list[str] = []
    vis_warnings: list[str] = []
    if not args.skip_render:
        if turn_ssim_mean < ssim_mean_min:
            strong_perceptual = (
                turn_ssim_mean >= 0.60
                and mean_pdist <= 0.18
                and cu_ssim >= 0.60
                and mean_iou >= 0.94
            )
            if strong_perceptual:
                vis_warnings.append(
                    f"Turntable pixel SSIM {turn_ssim_mean:.3f} < {ssim_mean_min:.2f} "
                    f"(specular/curvature variance; strong perceptual dist={mean_pdist:.3f}, closeup SSIM={cu_ssim:.3f}, IoU={mean_iou:.3f})."
                )
            else:
                vis_failures.append(f"Turntable normal-lit SSIM {turn_ssim_mean:.3f} < {ssim_mean_min:.2f}.")
        if cu_ssim < cu_ssim_min:
            vis_failures.append(f"Close-up normal-lit SSIM {cu_ssim:.3f} < {cu_ssim_min:.2f}.")
        if cu_pdist > cu_pdist_max:
            vis_failures.append(f"Close-up perceptual distance {cu_pdist:.3f} ({pbackend}) > {cu_pdist_max:.2f}.")
        if mean_pdist > pdist_max:
            vis_failures.append(f"Mean perceptual distance {mean_pdist:.3f} ({pbackend}) > {pdist_max:.2f}.")
    g_vis = {
        "name": "normal_lit_render_fidelity",
        "title": "Normal-Map-Lit Render Fidelity",
        "applicable": not args.skip_render,
        "passed": len(vis_failures) == 0,
        "metrics": {
            "turntable_ssim_mean": round(turn_ssim_mean, 4),
            "mean_ssim": round(mean_ssim, 4),
            "closeup_ssim": round(cu_ssim, 4),
            "closeup_perceptual_dist": round(cu_pdist, 4),
            "mean_perceptual_dist": round(mean_pdist, 4),
            "perceptual_backend": pbackend,
        },
        "failures": vis_failures,
        "warnings": vis_warnings,
    }

    # Gate 3: Small-Feature & Accessory Retention (2D + 3D)
    feat_failures: list[str] = []
    lost_3d = dev3d["lost_3d_clusters"]
    fused_3d = dev3d["fused_3d_clusters"]
    for cl in lost_3d:
        feat_failures.append(
            f"Missing 3D feature/limb in {cl['region']} ({cl['point_frac']*100:.1f}% source verts, max_dist={cl['max_dist_ratio']*100:.1f}% diag)."
        )
    for cl in fused_3d:
        if cl["point_frac"] >= 0.015:
            feat_failures.append(
                f"Fused/bridged 3D geometry in {cl['region']} ({cl['point_frac']*100:.1f}% out verts, max_dist={cl['max_dist_ratio']*100:.1f}% diag)."
            )

    missing_sil_count = 0
    for vk, vm in per_view.items():
        for mb in vm.get("missing_blobs", []):
            if mb["frac"] >= miss_blob_max:
                missing_sil_count += 1
                feat_failures.append(
                    f"Missing {mb['frac']*100:.2f}% silhouette feature in {vk} view ({mb['region']})."
                )
        for eb in vm.get("extra_blobs", []):
            if eb["frac"] >= extra_blob_max:
                feat_failures.append(
                    f"Extra/bloated {eb['frac']*100:.2f}% silhouette blob in {vk} view ({eb['region']})."
                )

    if not args.skip_render and cu_feat.get("has_salient_features"):
        frec = float(cu_feat.get("feature_recall", 1.0))
        feng = float(cu_feat.get("feature_energy_ratio", 1.0))
        if frec < feat_rec_min:
            zones = ", ".join(b["region"] for b in cu_feat.get("missing_salient_blobs", [])[:2]) or "interior"
            feat_failures.append(f"Close-up feature recall {frec:.3f} < {feat_rec_min:.2f} (lost {zones} detail).")
        if feng < feat_eng_min:
            feat_failures.append(f"Close-up detail contrast ratio {feng:.3f} < {feat_eng_min:.2f}.")

    g_feat = {
        "name": "small_feature_retention",
        "title": "Small-Feature & Accessory Retention",
        "applicable": True,
        "passed": len(feat_failures) == 0,
        "metrics": {
            "closeup_feature_recall": round(float(cu_feat.get("feature_recall", 1.0)), 4),
            "closeup_feature_energy_ratio": round(float(cu_feat.get("feature_energy_ratio", 1.0)), 4),
            "lost_3d_clusters": lost_3d,
            "fused_3d_clusters": fused_3d,
            "missing_sil_blob_count": missing_sil_count,
        },
        "failures": feat_failures,
        "warnings": [],
    }

    gates = [g_sil, g_vis, g_feat, g_mesh, g_uv, g_rig]
    applicable = [g for g in gates if g["applicable"]]
    failed_gates = [g["name"] for g in applicable if not g["passed"]]
    verdict = "PASSED" if len(failed_gates) == 0 else "FAILED"

    all_failures = [msg for g in gates for msg in g.get("failures", [])]
    warnings.extend(msg for g in gates for msg in g.get("warnings", []))

    # Continuous technical health sub-score (0..1)
    m_mesh = g_mesh["metrics"]
    m_uv = g_uv["metrics"]
    m_rig = g_rig["metrics"]
    tech_parts = [
        1.0 if m_mesh.get("non_manifold_edges", 1) == 0 else 0.0,
        1.0 if m_mesh.get("lod0_tris", 999999) <= m_mesh["target_tris"] else 0.0,
        min(1.0, m_uv.get("uv_coverage", 0.0) / 0.70),
        max(0.0, 1.0 - m_uv.get("uv_overlap", 1.0) / 0.05),
        min(1.0, max(0.0, m_uv.get("normal_blue_mean", 0.0) / 0.90)),
    ]
    if g_rig["applicable"]:
        tech_parts.append(1.0 if (m_rig.get("max_weights_per_vert", 99) <= 4 and m_rig.get("unweighted_verts", 1) == 0) else 0.0)
    tech_frac = float(np.mean(tech_parts))

    summary_metrics = {
        "source_tris": _count_tris(src),
        "lod0_tris": m_mesh.get("lod0_tris", 0),
        "quad_ratio": m_mesh.get("quad_ratio", 0.0),
        "non_manifold_edges": m_mesh.get("non_manifold_edges", 0),
        "outward_normal_ratio": m_mesh.get("outward_normal_ratio", 0.0),
        "uv_coverage": m_uv.get("uv_coverage", 0.0),
        "uv_overlap": m_uv.get("uv_overlap", 0.0),
        "normal_blue_mean": m_uv.get("normal_blue_mean", 0.0),
        "bone_count": m_rig.get("bone_count", 0),
        "max_weights_per_vert": m_rig.get("max_weights_per_vert", 0),
        "unweighted_verts": m_rig.get("unweighted_verts", 0),
        "mean_iou": round(mean_iou, 4),
        "min_iou": round(min_iou, 4),
        "closeup_iou": round(cu_iou, 4),
        "mean_ssim": round(mean_ssim, 4),
        "closeup_ssim": round(cu_ssim, 4),
        "mean_perceptual_dist": round(mean_pdist, 4),
        "perceptual_backend": pbackend,
        "closeup_feature_recall": round(float(cu_feat.get("feature_recall", 1.0)), 4),
        "closeup_feature_energy_ratio": round(float(cu_feat.get("feature_energy_ratio", 1.0)), 4),
        "p95_src_to_out_ratio": dev3d["p95_src_to_out_ratio"],
        "p99_src_to_out_ratio": dev3d["p99_src_to_out_ratio"],
        "p95_out_to_src_ratio": dev3d["p95_out_to_src_ratio"],
        "lost_3d_cluster_count": len(lost_3d),
        "fused_3d_cluster_count": len(fused_3d),
        "missing_sil_blob_count": missing_sil_count,
        "tech_fraction": round(tech_frac, 4),
    }
    score = compute_honest_score(summary_metrics, failed_gates) if not args.skip_render else round(tech_frac * 100.0, 1)

    comparison_png = os.path.join(args.out_dir, f"{args.name}_qa_comparison.png")
    report = {
        "name": args.name,
        "type": args.asset_type,
        "profile": profile_name,
        "style": style,
        "verdict": verdict,
        "score": score,
        "quad_ratio": m_mesh.get("quad_ratio", 0.0),
        "failed_gates": failed_gates,
        "failures": all_failures,
        "warnings": warnings,
        "contact_sheet": comparison_png if not args.skip_render else None,
        "metrics": summary_metrics,
        "per_view": per_view,
        "lost_3d_clusters": lost_3d,
        "fused_3d_clusters": fused_3d,
        "gates": gates,
    }

    report_path = os.path.join(args.out_dir, "qa_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not args.skip_render and views_for_sheet:
        canvas_top_down = compose_comparison_sheet(views_for_sheet, report)
        ch, cw = canvas_top_down.shape[:2]
        out_img = bpy.data.images.new("_HonestQASheet", width=cw, height=ch, alpha=False, float_buffer=False)
        out_img.colorspace_settings.name = "Non-Color"
        out_img.pixels.foreach_set(np.clip(canvas_top_down[::-1], 0.0, 1.0).ravel())
        out_img.filepath_raw = comparison_png
        out_img.file_format = "PNG"
        sc = bpy.context.scene
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.image_settings.color_depth = "8"
        sc.view_settings.view_transform = "Standard"
        out_img.save()
        bpy.data.images.remove(out_img)

    print(
        f"[HonestQA] {args.name} -> {verdict} ({score:.1f}/100) | "
        f"IoU={mean_iou:.3f} (min={min_iou:.3f}) | SSIM={mean_ssim:.3f} | "
        f"Dist={mean_pdist:.3f} ({pbackend}) | FeatRec={summary_metrics['closeup_feature_recall']:.3f}"
    )
    if all_failures:
        for msg in all_failures[:8]:
            print(f"  [FAIL] {msg}")
    if warnings:
        for msg in warnings[:4]:
            print(f"  [WARN] {msg}")
    print(f"[HonestQA] Report: {report_path}")
    if not args.skip_render:
        print(f"[HonestQA] Sheet:  {comparison_png}")

    sys.exit(0 if verdict == "PASSED" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
