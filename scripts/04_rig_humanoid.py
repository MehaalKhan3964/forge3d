"""
Stage 4 (Humanoid): Anatomical Landmark Auto-Fit & Zero-Failure 10x Voxel-Proxy Weight Transfer.

Usage:
    blender -b <stage3_blend> -P 04_rig_humanoid.py -- <out_blend> \
        [--budgets <budgets.json>] [--report <stage4.json>] \
        [--smooth-iters 3] [--voxel-res 0.0045] [--leg-margin 0.003]

Contract:
- Input <stage3_blend> has Mesh_LOD0, Mesh_LOD1, Mesh_LOD2 (grounded Z=0, centered X/Y=0,
  facing -Y in Blender / +Z in Unity, scale (1,1,1)).
- Output <out_blend> contains:
  - Single Armature named 'Armature' at (0,0,0), scale (1,1,1), 22 Unity Mecanim Humanoid bones.
  - Mesh_LOD0, Mesh_LOD1, Mesh_LOD2 parented to Armature with Armature modifier (LBS).
  - Strictly <= 4 bone influences per vertex, 0 unweighted vertices, weights normalized to 1.0 +- 0.001.
- Writes <stage4.json> with rig metrics.
"""

import argparse
import json
import math
import os
import sys
import statistics
from typing import Dict, List, Optional, Tuple

import bpy
import bmesh
from mathutils import Vector, Matrix


# ---------------------------------------------------------------------------
# Coordinate Convention (Blender facing -Y, Up +Z):
#   Character LEFT  = +X  (maps via FBX to Unity -X, which is Left when facing +Z)
#   Character RIGHT = -X  (maps via FBX to Unity +X, which is Right when facing +Z)
#   Character FRONT = -Y  (maps via FBX to Unity +Z)
#   Character UP    = +Z  (maps via FBX to Unity +Y)
# ---------------------------------------------------------------------------

LEFT_LEG_BONES = {"LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes"}
RIGHT_LEG_BONES = {"RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"}
LEFT_FINGER_BONES = {"LeftThumbProximal", "LeftIndexProximal", "LeftMiddleProximal"}
RIGHT_FINGER_BONES = {"RightThumbProximal", "RightIndexProximal", "RightMiddleProximal"}
LEFT_ARM_BONES = {"LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"} | LEFT_FINGER_BONES
RIGHT_ARM_BONES = {"RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"} | RIGHT_FINGER_BONES
LEFT_ARM_OUTER = {"LeftUpperArm", "LeftLowerArm", "LeftHand"} | LEFT_FINGER_BONES
RIGHT_ARM_OUTER = {"RightUpperArm", "RightLowerArm", "RightHand"} | RIGHT_FINGER_BONES
TORSO_BONES = {"Hips", "Spine", "Chest", "UpperChest"}
HEAD_BONES = {"Neck", "Head"}

MIRROR_MAP = {
    "LeftUpperLeg": "RightUpperLeg",
    "LeftLowerLeg": "RightLowerLeg",
    "LeftFoot": "RightFoot",
    "LeftToes": "RightToes",
    "RightUpperLeg": "LeftUpperLeg",
    "RightLowerLeg": "LeftLowerLeg",
    "RightFoot": "LeftFoot",
    "RightToes": "LeftToes",
    "LeftShoulder": "RightShoulder",
    "LeftUpperArm": "RightUpperArm",
    "LeftLowerArm": "RightLowerArm",
    "LeftHand": "RightHand",
    "RightShoulder": "LeftShoulder",
    "RightUpperArm": "LeftUpperArm",
    "RightLowerArm": "LeftLowerArm",
    "RightHand": "LeftHand",
    "LeftThumbProximal": "RightThumbProximal",
    "LeftIndexProximal": "RightIndexProximal",
    "LeftMiddleProximal": "RightMiddleProximal",
    "RightThumbProximal": "LeftThumbProximal",
    "RightIndexProximal": "LeftIndexProximal",
    "RightMiddleProximal": "LeftMiddleProximal",
}

FINGER_BONE_NAMES = [
    "LeftThumbProximal", "LeftIndexProximal", "LeftMiddleProximal",
    "RightThumbProximal", "RightIndexProximal", "RightMiddleProximal",
]

MANDATORY_HUMANOID_BONES = [
    "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
    "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes",
]


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Stage 4 Humanoid Auto-Rigger (Unity Mecanim 22-bone)")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--budgets", default=None, help="Path to budgets.json")
    p.add_argument("--report", default=None, help="Output stage4.json report path")
    p.add_argument("--profile", default="hero", help="Budget profile name")
    p.add_argument("--smooth-iters", type=int, default=3, help="Weight smoothing iterations on voxel proxy")
    p.add_argument("--voxel-res", type=float, default=0.0045, help="Voxel proxy size as fraction of height")
    p.add_argument("--leg-margin", type=float, default=0.003, help="X margin (m) for strict L/R leg isolation")
    p.add_argument("--with-fingers", action="store_true", help="Build 6 Unity Mecanim finger/thumb bones (28 total)")
    p.add_argument("--ref-rig", default="", help="Optional reference stage4_rigged.blend to reuse exact skeleton")
    p.add_argument("--arm-span", type=float, default=0.0, help="Optional full arm span (m) override for wrist-capped base meshes")
    p.add_argument("--input-glb", default=None, help="Optional: import a .glb directly for standalone testing")
    args, _unknown = p.parse_known_args(argv)
    return args


def load_budgets(path: Optional[str], profile: str) -> dict:
    defaults = {
        "max_bones": 28,
        "max_bones_fingers": 55,
        "max_weights": 4,
    }
    if not path or not os.path.isfile(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        qa = data.get("qa_thresholds", data.get("qa", {}))
        if isinstance(qa, dict):
            defaults["max_weights"] = int(qa.get("max_weights", defaults["max_weights"]))
        prof = data.get("profiles", data).get(profile, {})
        if isinstance(prof, dict) and "max_bones" in prof:
            defaults["max_bones"] = int(prof["max_bones"])
    except Exception as e:
        print(f"[04_rig_humanoid] Warning: could not parse budgets.json: {e}")
    return defaults


def ensure_object_mode():
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def deselect_all():
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")


def select_only(obj):
    deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def get_lod_meshes() -> List[bpy.types.Object]:
    lods = []
    for name in ("Mesh_LOD0", "Mesh_LOD1", "Mesh_LOD2", "Mesh_LOD3"):
        obj = bpy.data.objects.get(name)
        if obj and obj.type == "MESH":
            lods.append(obj)
    if lods:
        return lods
    # Fallback: largest visible mesh(es) excluding Source_High / Bake_Cage
    skip = {"Source_High", "Bake_Cage", "Clean_Manifold", "Voxel_Proxy"}
    candidates = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.name not in skip and not o.name.endswith("_COL")
    ]
    if not candidates:
        raise RuntimeError("No target mesh objects found in scene (expected Mesh_LOD0..2).")
    candidates.sort(key=lambda o: len(o.data.polygons), reverse=True)
    print(f"[04_rig_humanoid] Warning: Mesh_LOD0 not found; using {candidates[0].name}")
    return [candidates[0]]


def clean_existing_rig(lods: List[bpy.types.Object]):
    ensure_object_mode()
    # Unparent LODs and strip armature modifiers / old vertex groups
    for obj in lods:
        if obj.parent and obj.parent.type == "ARMATURE":
            mat = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mat
        for mod in list(obj.modifiers):
            if mod.type in ("ARMATURE", "DATA_TRANSFER"):
                obj.modifiers.remove(mod)
        obj.vertex_groups.clear()

    # Remove old Armatures / Voxel_Proxy
    for obj in list(bpy.data.objects):
        if obj.type == "ARMATURE" or obj.name.startswith("Voxel_Proxy"):
            bpy.data.objects.remove(obj, do_unlink=True)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def median_safe(vals: List[float], default: float = 0.0) -> float:
    if not vals:
        return default
    return float(statistics.median(vals))


# ---------------------------------------------------------------------------
# Step 1: Anatomical Landmark Auto-Fit
# ---------------------------------------------------------------------------

def slice_mesh_horizontal(mesh_obj: bpy.types.Object, num_slices: int = 120):
    """Compute world-space horizontal cross-sections using edge-plane intersections."""
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mesh_obj.matrix_world)

    verts = [v.co.copy() for v in bm.verts]
    if not verts:
        bm.free()
        raise RuntimeError(f"Mesh {mesh_obj.name} has 0 vertices.")

    zmin = min(v.z for v in verts)
    zmax = max(v.z for v in verts)
    H = zmax - zmin
    if H < 1e-4:
        bm.free()
        raise RuntimeError(f"Mesh {mesh_obj.name} has near-zero height ({H}).")

    edges = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in bm.edges]
    bm.free()

    slices = []
    for i in range(num_slices):
        frac = (i + 0.5) / num_slices
        z = zmin + frac * H
        xs = []
        ys = []
        pts_xy = []
        for a, b in edges:
            az, bz = a.z, b.z
            if (az <= z <= bz) or (bz <= z <= az):
                dz = bz - az
                if abs(dz) < 1e-9:
                    continue
                t = (z - az) / dz
                x = a.x + t * (b.x - a.x)
                y = a.y + t * (b.y - a.y)
                xs.append(x)
                ys.append(y)
                pts_xy.append((x, y))

        if len(xs) < 2:
            slices.append({
                "frac": frac, "z": z, "empty": True,
                "xmin": 0.0, "xmax": 0.0, "width": 0.0, "sym_w": 0.0,
                "ymin": 0.0, "ymax": 0.0, "depth": 0.0, "ymed": 0.0,
                "center_gap": 0.0, "has_leg_gap": False, "pts_xy": [],
            })
            continue

        xs_sorted = sorted(xs)
        xmin, xmax = xs_sorted[0], xs_sorted[-1]
        width = xmax - xmin
        # Symmetric width resists asymmetric props like a hip bag!
        sym_w = 2.0 * min(abs(xmin), abs(xmax)) if (xmin < 0 < xmax) else width
        ymin, ymax = min(ys), max(ys)
        depth = ymax - ymin
        ymed = median_safe(ys, 0.0)

        # Check gap around x = 0 (two separated legs)
        pos_xs = [x for x in xs_sorted if x > 0.002 * H]
        neg_xs = [x for x in xs_sorted if x < -0.002 * H]
        mid_cnt = sum(1 for x in xs_sorted if abs(x) <= 0.004 * H)
        center_gap = 0.0
        if pos_xs and neg_xs:
            # Find largest gap whose midpoint is near x=0 (|mid| < 0.04*H)
            best_g = 0.0
            for k in range(len(xs_sorted) - 1):
                g = xs_sorted[k + 1] - xs_sorted[k]
                gmid = 0.5 * (xs_sorted[k] + xs_sorted[k + 1])
                if abs(gmid) < 0.045 * H and g > best_g:
                    best_g = g
            center_gap = best_g

        has_leg_gap = (center_gap >= 0.005 * H) and (mid_cnt <= 2 or center_gap >= 0.008 * H)

        slices.append({
            "frac": frac, "z": z, "empty": False,
            "xmin": xmin, "xmax": xmax, "width": width, "sym_w": sym_w,
            "ymin": ymin, "ymax": ymax, "depth": depth, "ymed": ymed,
            "center_gap": center_gap, "has_leg_gap": has_leg_gap,
            "pts_xy": pts_xy,
        })

    return verts, zmin, zmax, H, slices


def detect_landmarks(mesh_obj: bpy.types.Object) -> Dict[str, float]:
    """
    Detect anatomical landmarks directly from Mesh_LOD0 cross-sections.
    Works across BOTH realistic 7.5-head and stylized/chibi 3.5-head humanoids,
    even with asymmetric bags/backpacks or baggy kurtas/tunics.
    """
    verts, zmin, zmax, H, slices = slice_mesh_horizontal(mesh_obj, num_slices=120)
    valid = [s for s in slices if not s["empty"]]

    # 1. Estimate torso baseline width in mid-body [0.35..0.55]
    mid_slices = [s for s in valid if 0.35 <= s["frac"] <= 0.55]
    torso_w_est = median_safe([s["sym_w"] for s in mid_slices], 0.22 * H)
    torso_w_est = clamp(torso_w_est, 0.14 * H, 0.34 * H)

    # 2. Detect Arm Band (global max width spike in [0.45..0.90])
    arm_candidates = [s for s in valid if 0.45 <= s["frac"] <= 0.90]
    peak_arm = max(arm_candidates, key=lambda s: s["sym_w"])
    peak_w = peak_arm["sym_w"]
    is_tpose_spike = peak_w > max(torso_w_est * 1.45, 0.42 * H)

    if is_tpose_spike:
        # Contiguous band around peak_arm where sym_w > torso_w_est * 1.35
        thresh = max(torso_w_est * 1.35, 0.36 * H)
        peak_idx = slices.index(peak_arm)
        lo_idx = peak_idx
        while lo_idx > 0 and not slices[lo_idx - 1]["empty"] and slices[lo_idx - 1]["sym_w"] >= thresh:
            lo_idx -= 1
        hi_idx = peak_idx
        while hi_idx < len(slices) - 1 and not slices[hi_idx + 1]["empty"] and slices[hi_idx + 1]["sym_w"] >= thresh:
            hi_idx += 1

        arm_z_low = slices[lo_idx]["z"]
        arm_z_high = slices[hi_idx]["z"]

        # Refine torso half-width right below armpit
        below_arm = [
            s["sym_w"] for s in valid
            if (arm_z_low - 0.12 * H) <= s["z"] <= (arm_z_low - 0.02 * H)
        ]
        torso_half_w = 0.5 * clamp(median_safe(below_arm, torso_w_est), 0.14 * H, 0.32 * H)

        # Measure outer arm vertices for exact centerline Z, Y, and arm reach
        outer_arm_verts = [
            v for v in verts
            if abs(v.x) > torso_half_w * 1.30
            and (arm_z_low - 0.08 * H) <= v.z <= (arm_z_high + 0.05 * H)
        ]
        if outer_arm_verts:
            max_pos_x = max((v.x for v in outer_arm_verts if v.x > 0), default=0.45 * H)
            max_neg_x = max((-v.x for v in outer_arm_verts if v.x < 0), default=0.45 * H)
            arm_tip_x = 0.5 * (max_pos_x + max_neg_x)

            # Mid-arm verts (exclude shoulder flare and fingertips) for true centerline Z & Y
            mid_arm_verts = [
                v for v in outer_arm_verts
                if (torso_half_w * 1.45) <= abs(v.x) <= (arm_tip_x * 0.85)
            ]
            if not mid_arm_verts:
                mid_arm_verts = outer_arm_verts
            arm_z = median_safe([v.z for v in mid_arm_verts], 0.5 * (arm_z_low + arm_z_high))
            arm_y = median_safe([v.y for v in mid_arm_verts], 0.0)
        else:
            arm_z = 0.5 * (arm_z_low + arm_z_high)
            arm_y = peak_arm["ymed"]
            arm_tip_x = 0.5 * peak_w
    else:
        # Fallback for A-pose / narrow arms
        print("[04_rig_humanoid] Warning: No wide T-pose arm spike detected; using proportional fallback.")
        torso_half_w = 0.5 * torso_w_est
        arm_z = zmin + 0.78 * H
        arm_z_low = arm_z - 0.04 * H
        arm_z_high = arm_z + 0.035 * H
        arm_y = median_safe([s["ymed"] for s in mid_slices], 0.0)
        arm_tip_x = 0.44 * H

    # 3. Detect Neck (narrowest symmetric width above arm_z_high and below 0.93*H)
    neck_search = [
        s for s in valid
        if (arm_z_high + 0.005 * H) <= s["z"] <= (zmin + 0.93 * H)
    ]
    if neck_search:
        neck_slice = min(neck_search, key=lambda s: s["sym_w"])
        neck_z = neck_slice["z"]
        neck_w = neck_slice["sym_w"]
        neck_y = neck_slice["ymed"]
    else:
        neck_z = clamp(arm_z + 0.08 * H, zmin + 0.65 * H, zmin + 0.88 * H)
        neck_w = torso_half_w * 0.8
        neck_y = arm_y

    # Head base: where head widens above neck
    above_neck = [s for s in valid if s["z"] > neck_z and s["frac"] < 0.96]
    head_base_z = neck_z + 0.03 * H
    for s in above_neck:
        if s["sym_w"] > neck_w * 1.18 and s["z"] >= neck_z + 0.015 * H:
            head_base_z = s["z"]
            break
    head_base_z = clamp(head_base_z, neck_z + 0.015 * H, min(zmax - 0.08 * H, neck_z + 0.07 * H))

    head_verts = [v for v in verts if v.z >= head_base_z]
    head_y = median_safe([v.y for v in head_verts], neck_y)
    head_top_z = zmax - 0.03 * (zmax - head_base_z)

    # Neck base sits cleanly between arm_z and neck_z
    neck_base_z = clamp(0.5 * (arm_z_high + neck_z), arm_z + 0.02 * H, head_base_z - 0.015 * H)

    # 4. Detect Crotch / Pelvis
    # Scan upward from 0.06*H to 0.58*H for highest central leg gap AND lowest midline-bridging edge
    arm_h_rel = (arm_z - zmin)
    # Anatomical invariant: crotch_z / arm_z is ~0.44-0.58 across BOTH chibi & realistic humans
    crotch_lo = zmin + 0.40 * arm_h_rel
    crotch_hi = zmin + 0.58 * arm_h_rel

    # Exact topological crotch: lowest Z in [0.20*H, crotch_hi] where mesh edges connect across x=0
    # (checks both straddling edges a.x < 0 < b.x and vertices at |x| < 0.003 attached to legs/pelvis)
    bm_tmp = bmesh.new()
    bm_tmp.from_mesh(mesh_obj.data)
    bm_tmp.transform(mesh_obj.matrix_world)
    bridge_zs = []
    for e in bm_tmp.edges:
        ax, bx = e.verts[0].co.x, e.verts[1].co.x
        zm = 0.5 * (e.verts[0].co.z + e.verts[1].co.z)
        if not ((zmin + 0.22 * H) <= zm <= (crotch_hi + 0.05 * H)):
            continue
        # Edge genuinely crosses x=0 or connects midline (|x|<0.002) outward (>0.04*H)
        if (ax < -0.001 and bx > 0.001) or (bx < -0.001 and ax > 0.001):
            bridge_zs.append(zm)
        elif (abs(ax) < 0.002 and abs(bx) > 0.04 * H) or (abs(bx) < 0.002 and abs(ax) > 0.04 * H):
            bridge_zs.append(zm)
    bm_tmp.free()
    crotch_from_bridge = min(bridge_zs) if bridge_zs else None

    gap_slices = [
        s for s in valid
        if (zmin + 0.06 * H) <= s["z"] <= (crotch_hi + 0.03 * H) and s["has_leg_gap"]
    ]
    crotch_from_gap = max((s["z"] for s in gap_slices), default=None)

    if crotch_from_bridge is not None and crotch_lo - 0.04 * H <= crotch_from_bridge <= crotch_hi + 0.02 * H:
        crotch_z = clamp(crotch_from_bridge, crotch_lo, crotch_hi)
    elif crotch_from_gap is not None and crotch_from_gap >= crotch_lo - 0.03 * H:
        crotch_z = clamp(crotch_from_gap, crotch_lo, crotch_hi)
    else:
        crotch_z = zmin + 0.50 * arm_h_rel

    # 5. Detect Leg X centerline, Knee, Ankle, Foot, Toes
    leg_verts_L = [
        v for v in verts
        if (zmin + 0.06 * H) <= v.z <= (crotch_z * 0.85 + zmin * 0.15) and v.x > 0.005 * H
    ]
    leg_verts_R = [
        v for v in verts
        if (zmin + 0.06 * H) <= v.z <= (crotch_z * 0.85 + zmin * 0.15) and v.x < -0.005 * H
    ]
    med_x_L = median_safe([v.x for v in leg_verts_L], 0.08 * H)
    med_x_R = median_safe([-v.x for v in leg_verts_R], 0.08 * H)
    leg_x = clamp(0.5 * (med_x_L + med_x_R), 0.045 * H, min(torso_half_w * 0.68, 0.14 * H))

    leg_y_vals = [v.y for v in (leg_verts_L + leg_verts_R)]
    leg_y = median_safe(leg_y_vals, 0.0)

    # Ankle height: narrowest foot/ankle depth above sole in [0.04*H, 0.12*H]
    ankle_slices = [s for s in valid if 0.04 <= s["frac"] <= 0.12]
    if ankle_slices:
        ankle_slice = min(ankle_slices, key=lambda s: s["depth"])
        ankle_z = clamp(ankle_slice["z"], zmin + 0.045 * H, zmin + 0.085 * H)
        ankle_y = ankle_slice["ymed"]
    else:
        ankle_z = zmin + 0.060 * H
        ankle_y = leg_y

    # Foot Y bounds (facing -Y: min Y = toes, max Y = heel)
    foot_verts = [v for v in verts if v.z <= ankle_z + 0.01 * H]
    foot_y_min = min((v.y for v in foot_verts), default=ankle_y - 0.10 * H)
    foot_z = zmin + max(0.012, 0.014 * H)
    ball_y = ankle_y + 0.56 * (foot_y_min - ankle_y)
    toe_y = ankle_y + 0.90 * (foot_y_min - ankle_y)

    # Hip joint & Hips root
    torso_len = neck_base_z - crotch_z
    hip_joint_z = crotch_z + 0.045 * torso_len
    hips_z = hip_joint_z + 0.03 * torso_len
    knee_z = ankle_z + 0.50 * (hip_joint_z - ankle_z)

    # Torso Y centerline (use robust midpoint 0.5*(p05+p95) of central band |x| < torso_half_w*0.65
    # so front/back vertex density bias never pushes Hips forward and over-stretches the rear hip in squats!)
    def central_y_at(z_target: float, band: float = 0.04) -> float:
        pts = sorted(
            v.y for v in verts
            if abs(v.z - z_target) <= band * H and abs(v.x) <= torso_half_w * 0.65
        )
        if len(pts) < 4:
            return leg_y
        p05 = pts[int(0.05 * (len(pts) - 1))]
        p95 = pts[int(0.95 * (len(pts) - 1))]
        return 0.5 * (p05 + p95)

    hips_y = central_y_at(hips_z)
    knee_y = leg_y - 0.005 * H  # slight forward bend hint (-Y)

    # Spine division from hips_z to neck_base_z
    spine_span = neck_base_z - hips_z
    spine_z = hips_z + 0.22 * spine_span
    chest_z = hips_z + 0.48 * spine_span
    upper_chest_z = hips_z + 0.75 * spine_span
    # Ensure UpperChest sits slightly below or at arm_z for clean shoulder branching
    upper_chest_z = min(upper_chest_z, arm_z + 0.01 * H)

    spine_y = central_y_at(spine_z)
    chest_y = central_y_at(chest_z)
    upper_chest_y = central_y_at(upper_chest_z)

    # Arm joint X coordinates (strictly symmetric and horizontal Z = arm_z!)
    collar_x = torso_half_w * 0.24
    shoulder_x = clamp(torso_half_w * 0.88, 0.075 * H, arm_tip_x * 0.38)
    arm_len = max(arm_tip_x - shoulder_x, 0.15 * H)
    elbow_x = shoulder_x + 0.43 * arm_len
    wrist_x = shoulder_x + 0.79 * arm_len
    hand_tip_x = shoulder_x + 0.96 * arm_len
    elbow_y = arm_y + 0.006 * H  # tiny backward (+Y) IK hint, still horizontal in Z!

    landmarks = {
        "height": round(H, 5),
        "zmin": round(zmin, 5),
        "zmax": round(zmax, 5),
        "torso_half_w": round(torso_half_w, 5),
        "crotch_z": round(crotch_z, 5),
        "hip_joint_z": round(hip_joint_z, 5),
        "hips_z": round(hips_z, 5),
        "hips_y": round(hips_y, 5),
        "spine_z": round(spine_z, 5),
        "spine_y": round(spine_y, 5),
        "chest_z": round(chest_z, 5),
        "chest_y": round(chest_y, 5),
        "upper_chest_z": round(upper_chest_z, 5),
        "upper_chest_y": round(upper_chest_y, 5),
        "neck_base_z": round(neck_base_z, 5),
        "neck_z": round(neck_z, 5),
        "neck_y": round(neck_y, 5),
        "head_base_z": round(head_base_z, 5),
        "head_top_z": round(head_top_z, 5),
        "head_y": round(head_y, 5),
        "arm_z": round(arm_z, 5),
        "arm_z_low": round(arm_z_low, 5),
        "arm_z_high": round(arm_z_high, 5),
        "arm_y": round(arm_y, 5),
        "elbow_y": round(elbow_y, 5),
        "collar_x": round(collar_x, 5),
        "shoulder_x": round(shoulder_x, 5),
        "elbow_x": round(elbow_x, 5),
        "wrist_x": round(wrist_x, 5),
        "hand_tip_x": round(hand_tip_x, 5),
        "leg_x": round(leg_x, 5),
        "leg_y": round(leg_y, 5),
        "knee_z": round(knee_z, 5),
        "knee_y": round(knee_y, 5),
        "ankle_z": round(ankle_z, 5),
        "ankle_y": round(ankle_y, 5),
        "foot_z": round(foot_z, 5),
        "ball_y": round(ball_y, 5),
        "toe_y": round(toe_y, 5),
    }
    return landmarks


def _slice_x_yz_components(mesh_obj: bpy.types.Object, x_plane: float, z_lo: float, z_hi: float) -> int:
    """Count distinct connected cross-section loops at X=x_plane within [z_lo, z_hi]."""
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mesh_obj.matrix_world)
    segs = []
    eps = 1e-6
    for f in bm.faces:
        vs = [v.co for v in f.verts]
        if all(v.z < z_lo or v.z > z_hi for v in vs):
            continue
        ds = [v.x - x_plane for v in vs]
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
    bm.free()
    if not segs:
        return 0
    q = 4000.0
    key_of = lambda p: (int(round(p.y * q)), int(round(p.z * q)))
    adj = {}
    for a, b in segs:
        ka, kb = key_of(a), key_of(b)
        if ka == kb:
            continue
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)
    vis = set()
    comps = 0
    for st in adj:
        if st in vis:
            continue
        comps += 1
        stk = [st]
        vis.add(st)
        while stk:
            cur = stk.pop()
            for nb in adj.get(cur, ()):
                if nb not in vis:
                    vis.add(nb)
                    stk.append(nb)
    return comps


def detect_finger_spread(mesh_obj: bpy.types.Object, lm: Dict[str, float]) -> Tuple[bool, Dict[str, Tuple[float, float, float]]]:
    """Auto-detect sculpted thumb/finger spread and refine wrist_x + finger bone coordinates."""
    H = lm["height"]
    arm_z = lm["arm_z"]
    arm_y = lm["arm_y"]
    arm_z_lo = lm["arm_z_low"] - 0.08 * H
    arm_z_hi = lm["arm_z_high"] + 0.08 * H
    shoulder_x = lm["shoulder_x"]
    hand_tip_x = lm["hand_tip_x"]
    arm_len = max(hand_tip_x - shoulder_x, 0.15 * H)

    # Check if there is a clear wrist constriction before hand flare in [0.66..0.84] of arm_len
    verts = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    arm_verts = [v for v in verts if abs(v.x) > shoulder_x + 0.55 * arm_len and arm_z_lo <= v.z <= arm_z_hi]
    best_wrist_x = lm["wrist_x"]
    if arm_verts:
        best_span = 1e9
        for frac in (0.68, 0.71, 0.74, 0.77, 0.80):
            xc = shoulder_x + frac * arm_len
            band = [v for v in arm_verts if abs(abs(v.x) - xc) <= 0.025 * arm_len]
            if len(band) >= 4:
                ys = [v.y for v in band]
                zs = [v.z for v in band]
                span = (max(ys) - min(ys)) + (max(zs) - min(zs))
                if span < best_span:
                    best_span = span
                    best_wrist_x = xc

    # Check distal finger zone for separated finger lobes (thumb + index + middle/ring/pinky)
    wrist_x = best_wrist_x
    hand_len = max(hand_tip_x - wrist_x, 0.04 * H)
    has_spread = False
    max_slice_comps = 0
    for s_frac in (0.55, 0.70, 0.82):
        xp = wrist_x + s_frac * hand_len
        c_l = _slice_x_yz_components(mesh_obj, +xp, arm_z_lo, arm_z_hi)
        c_r = _slice_x_yz_components(mesh_obj, -xp, arm_z_lo, arm_z_hi)
        max_slice_comps = max(max_slice_comps, c_l, c_r)
    if max_slice_comps >= 2:
        has_spread = True

    distal = [v for v in arm_verts if abs(v.x) >= wrist_x + 0.25 * hand_len]
    if distal:
        y_span = max(v.y for v in distal) - min(v.y for v in distal)
        z_span = max(v.z for v in distal) - min(v.z for v in distal)
        thumb_lobes = [v for v in distal if (v.y - arm_y) < -0.024 * H and (v.z - arm_z) < -0.012 * H]
        if len(thumb_lobes) >= 3 and y_span >= 0.048 * H and z_span >= 0.035 * H:
            has_spread = True

    # Fit symmetric (+X canonical) finger base & tip coordinates
    canon = [Vector((abs(v.x), v.y, v.z)) for v in distal]
    thumb_pts = [p for p in canon if (p.y - arm_y) < -0.008 * H and (p.z - arm_z) < -0.005 * H]
    index_pts = [p for p in canon if (p.y - arm_y) < 0.002 * H and (p.z - arm_z) >= -0.005 * H and p.x >= wrist_x + 0.40 * hand_len]
    mid_pts = [p for p in canon if (p.y - arm_y) >= 0.002 * H and p.x >= wrist_x + 0.40 * hand_len]

    def _fit_seg(pts, def_head, def_tail):
        if len(pts) >= 3:
            xs = sorted(p.x for p in pts)
            x0 = max(wrist_x + 0.15 * hand_len, xs[max(0, int(0.10 * len(xs)))])
            x1 = min(hand_tip_x + 0.01 * H, xs[min(len(xs) - 1, int(0.92 * len(xs)))])
            if x1 - x0 < 0.02 * H:
                x1 = x0 + 0.03 * H
            ym = median_safe([p.y for p in pts], def_head[1])
            zm = median_safe([p.z for p in pts], def_head[2])
            return (x0, ym, zm), (x1, ym, zm)
        return def_head, def_tail

    th_h, th_t = _fit_seg(
        thumb_pts,
        (wrist_x + 0.22 * hand_len, arm_y - 0.018 * H, arm_z - 0.014 * H),
        (wrist_x + 0.62 * hand_len, arm_y - 0.036 * H, arm_z - 0.024 * H),
    )
    in_h, in_t = _fit_seg(
        index_pts,
        (wrist_x + 0.46 * hand_len, arm_y - 0.015 * H, arm_z + 0.006 * H),
        (hand_tip_x, arm_y - 0.016 * H, arm_z + 0.006 * H),
    )
    md_h, md_t = _fit_seg(
        mid_pts,
        (wrist_x + 0.46 * hand_len, arm_y + 0.012 * H, arm_z + 0.003 * H),
        (hand_tip_x + 0.004 * H, arm_y + 0.012 * H, arm_z + 0.003 * H),
    )

    finger_lm = {
        "wrist_x": round(wrist_x, 5),
        "palm_end_x": round(wrist_x + 0.42 * hand_len, 5),
        "ThumbProximal": (th_h, th_t),
        "IndexProximal": (in_h, in_t),
        "MiddleProximal": (md_h, md_t),
    }
    return has_spread, finger_lm


# ---------------------------------------------------------------------------
# Step 2: Build 22-Bone (or 28-Bone w/ Fingers) Unity Mecanim Humanoid Armature
# ---------------------------------------------------------------------------

def build_humanoid_armature(
    lm: Dict[str, float],
    with_fingers: bool = False,
    finger_lm: Optional[dict] = None,
) -> Tuple[bpy.types.Object, float]:
    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    arm_obj.show_in_front = True

    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(
        name: str,
        head: Tuple[float, float, float],
        tail: Tuple[float, float, float],
        parent_name: Optional[str] = None,
        connect: bool = False,
        roll_axis: Tuple[float, float, float] = (0.0, -1.0, 0.0),
    ):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, 0.02))
        b.use_deform = True
        if parent_name:
            b.parent = eb[parent_name]
            b.use_connect = connect
        b.align_roll(Vector(roll_axis))
        return b

    # Spine & Head chain (local +Z aligned to character front -Y)
    add_bone("Hips", (0.0, lm["hips_y"], lm["hips_z"]), (0.0, lm["spine_y"], lm["spine_z"]), None, False, (0, -1, 0))
    add_bone("Spine", (0.0, lm["spine_y"], lm["spine_z"]), (0.0, lm["chest_y"], lm["chest_z"]), "Hips", True, (0, -1, 0))
    add_bone("Chest", (0.0, lm["chest_y"], lm["chest_z"]), (0.0, lm["upper_chest_y"], lm["upper_chest_z"]), "Spine", True, (0, -1, 0))
    add_bone("UpperChest", (0.0, lm["upper_chest_y"], lm["upper_chest_z"]), (0.0, lm["neck_y"], lm["neck_base_z"]), "Chest", True, (0, -1, 0))
    add_bone("Neck", (0.0, lm["neck_y"], lm["neck_base_z"]), (0.0, lm["head_y"], lm["head_base_z"]), "UpperChest", True, (0, -1, 0))
    add_bone("Head", (0.0, lm["head_y"], lm["head_base_z"]), (0.0, lm["head_y"], lm["head_top_z"]), "Neck", True, (0, -1, 0))

    # Left (+X) and Right (-X) Arms (strictly horizontal T-pose in Z, local +Z aligned to +Z)
    shoulder_inner_z = lm["arm_z"] - 0.008 * lm["height"]
    hand_tail_x = (
        finger_lm["palm_end_x"]
        if (with_fingers and finger_lm and "palm_end_x" in finger_lm)
        else lm["hand_tip_x"]
    )
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        add_bone(
            f"{side}Shoulder",
            (sgn * lm["collar_x"], lm["upper_chest_y"], shoulder_inner_z),
            (sgn * lm["shoulder_x"], lm["arm_y"], lm["arm_z"]),
            "UpperChest", False, (0, 0, 1),
        )
        add_bone(
            f"{side}UpperArm",
            (sgn * lm["shoulder_x"], lm["arm_y"], lm["arm_z"]),
            (sgn * lm["elbow_x"], lm["elbow_y"], lm["arm_z"]),
            f"{side}Shoulder", True, (0, 0, 1),
        )
        add_bone(
            f"{side}LowerArm",
            (sgn * lm["elbow_x"], lm["elbow_y"], lm["arm_z"]),
            (sgn * lm["wrist_x"], lm["arm_y"], lm["arm_z"]),
            f"{side}UpperArm", True, (0, 0, 1),
        )
        add_bone(
            f"{side}Hand",
            (sgn * lm["wrist_x"], lm["arm_y"], lm["arm_z"]),
            (sgn * hand_tail_x, lm["arm_y"], lm["arm_z"]),
            f"{side}LowerArm", True, (0, 0, 1),
        )

        if with_fingers:
            flm = finger_lm or {}
            hand_len = max(lm["hand_tip_x"] - lm["wrist_x"], 0.04 * lm["height"])
            specs = {
                "ThumbProximal": flm.get("ThumbProximal", (
                    (lm["wrist_x"] + 0.22 * hand_len, lm["arm_y"] - 0.018 * lm["height"], lm["arm_z"] - 0.014 * lm["height"]),
                    (lm["wrist_x"] + 0.62 * hand_len, lm["arm_y"] - 0.036 * lm["height"], lm["arm_z"] - 0.024 * lm["height"]),
                )),
                "IndexProximal": flm.get("IndexProximal", (
                    (lm["wrist_x"] + 0.46 * hand_len, lm["arm_y"] - 0.015 * lm["height"], lm["arm_z"] + 0.006 * lm["height"]),
                    (lm["hand_tip_x"], lm["arm_y"] - 0.016 * lm["height"], lm["arm_z"] + 0.006 * lm["height"]),
                )),
                "MiddleProximal": flm.get("MiddleProximal", (
                    (lm["wrist_x"] + 0.46 * hand_len, lm["arm_y"] + 0.012 * lm["height"], lm["arm_z"] + 0.003 * lm["height"]),
                    (lm["hand_tip_x"] + 0.004 * lm["height"], lm["arm_y"] + 0.012 * lm["height"], lm["arm_z"] + 0.003 * lm["height"]),
                )),
            }
            for fname, (fh, ft) in specs.items():
                add_bone(
                    f"{side}{fname}",
                    (sgn * fh[0], fh[1], fh[2]),
                    (sgn * ft[0], ft[1], ft[2]),
                    f"{side}Hand", False, (0, 0, 1),
                )

    # Left (+X) and Right (-X) Legs (local +Z aligned to front -Y; feet/toes aligned to +Z)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        add_bone(
            f"{side}UpperLeg",
            (sgn * lm["leg_x"], lm["hips_y"], lm["hip_joint_z"]),
            (sgn * lm["leg_x"], lm["knee_y"], lm["knee_z"]),
            "Hips", False, (0, -1, 0),
        )
        add_bone(
            f"{side}LowerLeg",
            (sgn * lm["leg_x"], lm["knee_y"], lm["knee_z"]),
            (sgn * lm["leg_x"], lm["ankle_y"], lm["ankle_z"]),
            f"{side}UpperLeg", True, (0, -1, 0),
        )
        add_bone(
            f"{side}Foot",
            (sgn * lm["leg_x"], lm["ankle_y"], lm["ankle_z"]),
            (sgn * lm["leg_x"], lm["ball_y"], lm["foot_z"]),
            f"{side}LowerLeg", True, (0, 0, 1),
        )
        add_bone(
            f"{side}Toes",
            (sgn * lm["leg_x"], lm["ball_y"], lm["foot_z"]),
            (sgn * lm["leg_x"], lm["toe_y"], lm["foot_z"]),
            f"{side}Foot", True, (0, 0, 1),
        )

    # Measure T-pose horizontal deviation angle on LeftUpperArm -> LeftLowerArm
    u_arm = eb["LeftUpperArm"]
    l_arm = eb["LeftLowerArm"]
    arm_vec = l_arm.tail - u_arm.head
    horiz = math.hypot(arm_vec.x, arm_vec.y)
    tpose_angle_deg = math.degrees(math.atan2(abs(arm_vec.z), max(horiz, 1e-6)))

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, round(tpose_angle_deg, 3)


# ---------------------------------------------------------------------------
# Step 3: Zero-Failure 10x Voxel-Proxy Weight Binding
# ---------------------------------------------------------------------------

def build_voxel_proxy(source_mesh: bpy.types.Object, voxel_size: float) -> bpy.types.Object:
    deselect_all()
    proxy = source_mesh.copy()
    proxy.data = source_mesh.data.copy()
    proxy.name = "Voxel_Proxy"
    bpy.context.collection.objects.link(proxy)
    proxy.modifiers.clear()
    proxy.vertex_groups.clear()

    select_only(proxy)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Weld split vertices (critical for faceted meshes!)
    bm = bmesh.new()
    bm.from_mesh(proxy.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bm.to_mesh(proxy.data)
    bm.free()
    proxy.data.update()

    # Watertight voxel remesh
    mod = proxy.modifiers.new(name="VoxelRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = max(0.0035, voxel_size)
    mod.adaptivity = 0.0
    mod.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Light cleanup: ensure outward normals
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    print(
        f"[04_rig_humanoid] Built Voxel_Proxy: {len(proxy.data.vertices)} verts, "
        f"{len(proxy.data.polygons)} polys (voxel_size={mod.voxel_size:.4f}m)"
    )
    return proxy


def compute_weighted_fraction(mesh_obj: bpy.types.Object) -> float:
    n = len(mesh_obj.data.vertices)
    if n == 0:
        return 0.0
    weighted = 0
    for v in mesh_obj.data.vertices:
        if any(g.weight > 1e-4 for g in v.groups):
            weighted += 1
    return weighted / n


def bind_voxel_proxy_10x(arm_obj: bpy.types.Object, proxy: bpy.types.Object) -> str:
    """
    Temporarily scale Armature + Voxel_Proxy 10x, run ARMATURE_AUTO heat weights,
    fall back to ARMATURE_ENVELOPE only if heat fails, then scale cleanly back to 1.0x.
    """
    ensure_object_mode()

    # Scale both 10x and apply scale (prevents Blender Bone Heat floating-point failure)
    for obj in (arm_obj, proxy):
        select_only(obj)
        obj.scale = (10.0, 10.0, 10.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Attempt ARMATURE_AUTO (Heat Weights)
    deselect_all()
    proxy.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    method = "voxel_proxy_10x_heat"
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as e:
        print(f"[04_rig_humanoid] ARMATURE_AUTO raised exception: {e}")

    wfrac = compute_weighted_fraction(proxy)
    print(f"[04_rig_humanoid] Bone Heat weighted fraction on Voxel_Proxy: {wfrac * 100:.1f}%")

    if wfrac < 0.70:
        print("[04_rig_humanoid] Bone Heat failed or incomplete -> falling back to ARMATURE_ENVELOPE!")
        method = "voxel_proxy_10x_envelope_fallback"
        select_only(proxy)
        proxy.parent = None
        for mod in list(proxy.modifiers):
            if mod.type == "ARMATURE":
                proxy.modifiers.remove(mod)
        proxy.vertex_groups.clear()

        # Generous bone envelopes for reliable fallback
        select_only(arm_obj)
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm_obj.data.edit_bones:
            blen = max(eb.length, 0.2)
            eb.envelope_distance = blen * 0.85
            eb.head_radius = blen * 0.28
            eb.tail_radius = blen * 0.24
        bpy.ops.object.mode_set(mode="OBJECT")

        deselect_all()
        proxy.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")
        wfrac = compute_weighted_fraction(proxy)
        print(f"[04_rig_humanoid] Envelope fallback weighted fraction: {wfrac * 100:.1f}%")

    # Detach proxy from armature before scaling back to 1.0x
    select_only(proxy)
    proxy.parent = None
    for mod in list(proxy.modifiers):
        if mod.type == "ARMATURE":
            proxy.modifiers.remove(mod)

    # Scale both back to 1.0x cleanly
    for obj in (arm_obj, proxy):
        select_only(obj)
        obj.scale = (0.1, 0.1, 0.1)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)

    return method


# ---------------------------------------------------------------------------
# Step 4: Surgical Weight Cleanup, Smoothing, Transfer, 4-Bone Cap & Normalize
# ---------------------------------------------------------------------------

def get_bone_segments(arm_obj: bpy.types.Object) -> Dict[str, Tuple[Vector, Vector]]:
    segs = {}
    for b in arm_obj.data.bones:
        segs[b.name] = (b.head_local.copy(), b.tail_local.copy())
    return segs


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length
    t = clamp((p - a).dot(ab) / denom, 0.0, 1.0)
    proj = a + ab * t
    return (p - proj).length


def _smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def assign_geometric_finger_weight(
    co: Vector,
    lm: Dict[str, float],
    bone_segs: Dict[str, Tuple[Vector, Vector]],
    has_fingers: bool,
) -> Dict[str, float]:
    """Assign clean geometric hand/finger weights distal to wrist X-plane (0 voxel-heat bleed)."""
    H = lm["height"]
    wrist_x = lm["wrist_x"]
    hand_tip_x = lm["hand_tip_x"]
    arm_y = lm["arm_y"]
    arm_z = lm["arm_z"]
    hand_len = max(hand_tip_x - wrist_x, 0.04 * H)

    side = "Left" if co.x >= 0.0 else "Right"
    hand_b = f"{side}Hand"
    lower_b = f"{side}LowerArm"
    u = (abs(co.x) - wrist_x) / hand_len

    # Smooth 2-bone wrist transition across u in [-0.12, 0.14]
    if u < 0.14:
        t_w = _smoothstep((u + 0.12) / 0.26)
        if t_w <= 0.01:
            return {lower_b: 1.0}
        if t_w >= 0.99:
            return {hand_b: 1.0}
        return {lower_b: 1.0 - t_w, hand_b: t_w}

    if not has_fingers:
        return {hand_b: 1.0}

    dy = co.y - arm_y
    dz = co.z - arm_z
    th_b = f"{side}ThumbProximal"
    in_b = f"{side}IndexProximal"
    md_b = f"{side}MiddleProximal"

    d_th = point_to_segment_dist(co, *bone_segs[th_b]) if th_b in bone_segs else 1e9
    d_in = point_to_segment_dist(co, *bone_segs[in_b]) if in_b in bone_segs else 1e9
    d_md = point_to_segment_dist(co, *bone_segs[md_b]) if md_b in bone_segs else 1e9

    # Geometric finger-zone classification:
    # - Thumb (-Y/-Z lobe) -> ThumbProximal
    # - Index (-Y/+Z)      -> IndexProximal
    # - Middle/Ring/Pinky (+Y) -> MiddleProximal
    if (dy < -0.004 * H and dz < -0.003 * H) or (
        u < 0.78 and dy < 0.001 * H and dz < 0.002 * H and d_th < min(d_in, d_md) * 0.92
    ):
        finger_b = th_b
        u0, u1 = 0.14, 0.30
    elif dy < 0.002 * H or (dy < 0.004 * H and d_in <= d_md):
        finger_b = in_b
        u0, u1 = 0.34, 0.50
    else:
        finger_b = md_b
        u0, u1 = 0.34, 0.50

    if u <= u0:
        return {hand_b: 1.0}
    if u >= u1:
        return {finger_b: 1.0}
    t_kn = _smoothstep((u - u0) / max(u1 - u0, 1e-4))
    return {hand_b: 1.0 - t_kn, finger_b: t_kn}


def _build_rigid_subpart_overrides(
    mesh_obj: bpy.types.Object,
    lm: Dict[str, float],
) -> Dict[int, Dict[str, float]]:
    """Detect detached rigid sub-shells (hair, sneaker soles/shoes, satchel pouch) and return per-vert overrides."""
    H = lm["height"]
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    seen: set[int] = set()
    comps: list[list[int]] = []
    mat_w = mesh_obj.matrix_world

    for v in bm.verts:
        if v.index in seen:
            continue
        q = [v]
        seen.add(v.index)
        comp = []
        while q:
            u = q.pop()
            comp.append(u.index)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w.index not in seen:
                    seen.add(w.index)
                    q.append(w)
        comps.append(comp)
    bm.free()

    if len(comps) <= 1:
        return {}

    verts = mesh_obj.data.vertices
    overrides: Dict[int, Dict[str, float]] = {}
    ball_y = lm["ball_y"]
    ankle_z = lm["ankle_z"]
    foot_z = lm["foot_z"]

    for comp in comps:
        pts = [mat_w @ verts[vi].co for vi in comp]
        xs = [p.x for p in pts]
        zs = [p.z for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_z, max_z = min(zs), max(zs)
        mean_x = sum(xs) / len(pts)
        mean_z = sum(zs) / len(pts)
        z_span = max_z - min_z

        # Skip full-body shell
        if z_span > 0.58 * H:
            continue

        # 1. Hair shell -> 100% Head
        if min_z >= lm["neck_base_z"] - 0.02 * H and mean_z >= lm["head_base_z"]:
            for vi in comp:
                overrides[vi] = {"Head": 1.0}
            continue

        # 2. Sneaker sole / shoe shell (does not cross midline) -> strict L/R Foot/Toes (+ ankle blend)
        if max_z <= ankle_z + 0.045 * H and (min_x >= 0.002 or max_x <= -0.002):
            side = "Left" if mean_x >= 0.0 else "Right"
            for vi, p in zip(comp, pts):
                t_toe = _smoothstep((ball_y - p.y) / max(0.035 * H, 1e-4))
                z_fade = 1.0 - _smoothstep((p.z - (foot_z + 0.035 * H)) / max(0.035 * H, 1e-4))
                w_toe = t_toe * z_fade
                w_foot = 1.0 - w_toe
                if p.z > ankle_z - 0.01 * H:
                    t_ank = _smoothstep((p.z - (ankle_z - 0.01 * H)) / max(0.045 * H, 1e-4)) * 0.65
                    overrides[vi] = {
                        f"{side}LowerLeg": t_ank,
                        f"{side}Foot": w_foot * (1.0 - t_ank),
                        f"{side}Toes": w_toe * (1.0 - t_ank),
                    }
                else:
                    overrides[vi] = {f"{side}Foot": w_foot, f"{side}Toes": w_toe}
            continue

        # 3. Detached satchel pouch sub-shell -> rigid Hips+Spine centroid (no leg bleed / no shearing)
        if (
            abs(mean_x) > 0.11 * H
            and mean_z >= lm["crotch_z"] - 0.04 * H
            and max_z <= lm["chest_z"] + 0.04 * H
            and abs(mean_x) < lm["shoulder_x"] + 0.08 * H
            and (min_x > 0.005 or max_x < -0.005)
        ):
            t_sp = _smoothstep((mean_z - lm["spine_z"]) / max(lm["chest_z"] - lm["spine_z"], 1e-4)) * 0.5
            pouch_w = {"Hips": 1.0 - t_sp, "Spine": t_sp}
            for vi in comp:
                overrides[vi] = dict(pouch_w)

    return overrides


def surgical_weight_cleanup(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    lm: Dict[str, float],
    leg_margin: float = 0.003,
    max_influences: int = 4,
    clean_threshold: float = 0.01,
    apply_head_lock: bool = True,
    apply_arm_isolation: bool = True,
    apply_midline_hips_ramp: bool = True,
    apply_subpart_isolation: bool = False,
):
    """
    Surgically clean vertex weights in Python for rock-solid deformation:
    1. Strictly isolate Left (+X) vs Right (-X) legs (0.000mm cross-leg bleed!).
    2. Strictly isolate Left (+X) vs Right (-X) arms across midline.
    3. Isolate Arms vs Torso below armpit line (prevents arm raise/lower tearing torso/kurta).
    4. Lock rigid Head/Hair/Ears smoothly onto Head/Neck above the neck plane.
    5. Clean tiny weights < threshold, cap at <= 4 influences, normalize to 1.0, fix any unweighted verts.
    """
    ensure_object_mode()
    H = lm["height"]
    crotch_z = lm["crotch_z"]
    arm_z = lm["arm_z"]
    arm_z_low = lm["arm_z_low"]
    arm_z_high = lm["arm_z_high"]
    shoulder_x = lm["shoulder_x"]
    neck_base_z = lm["neck_base_z"]
    head_base_z = lm["head_base_z"]
    chest_z = lm["chest_z"]
    spine_z = lm["spine_z"]
    upper_chest_z = lm["upper_chest_z"]

    # Ensure all bone vertex groups exist
    bone_names = [b.name for b in arm_obj.data.bones if b.use_deform]
    vg_by_name: Dict[str, bpy.types.VertexGroup] = {}
    for bname in bone_names:
        vg = mesh_obj.vertex_groups.get(bname)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=bname)
        vg_by_name[bname] = vg

    # Remove any non-bone vertex groups
    valid_set = set(bone_names)
    for vg in list(mesh_obj.vertex_groups):
        if vg.name not in valid_set:
            mesh_obj.vertex_groups.remove(vg)

    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    bone_segs = get_bone_segments(arm_obj)
    has_fingers = any(fn in valid_set for fn in FINGER_BONE_NAMES)
    subpart_overrides = _build_rigid_subpart_overrides(mesh_obj, lm) if apply_subpart_isolation else {}
    wrist_x = lm["wrist_x"]
    hand_z_lo = lm["arm_z_low"] - 0.09 * H
    hand_z_hi = lm["arm_z_high"] + 0.09 * H
    mat_w = mesh_obj.matrix_world

    # Pre-read all weights into Python dict per vertex for clean, fast manipulation
    verts = mesh_obj.data.vertices
    n_verts = len(verts)

    # Clear & rewrite cleanly per vertex group at the end
    new_weights_by_group: Dict[str, List[Tuple[int, float]]] = {b: [] for b in bone_names}

    armpit_cut_z = arm_z_low - 0.012 * H
    armpit_blend_band = 0.035 * H
    leg_x = lm["leg_x"]
    midline_blend_w = max(0.035 * H, leg_x * 0.65)
    neck_z = lm["neck_z"]

    def smoothstep(t: float) -> float:
        t = clamp(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Pre-detect asymmetric hip/waist accessory protrusions above crotch_z (e.g. satchel/pouch above thigh hinge)
    # Only applied BEFORE proxy Laplacian smoothing (apply_midline_hips_ramp=True) with a wide C1 smoothstep ramp
    # so adjacent vertices never form a 1-edge step tear during 90 deg squats or running strides.
    hip_band_z0 = crotch_z
    hip_band_z1 = chest_z
    n_bands = 24
    pos_x_max = [0.0] * n_bands
    neg_x_max = [0.0] * n_bands
    if apply_midline_hips_ramp:
        for v in verts:
            c = mat_w @ v.co
            if hip_band_z0 <= c.z <= hip_band_z1:
                bi = min(n_bands - 1, max(0, int((c.z - hip_band_z0) / max(hip_band_z1 - hip_band_z0, 1e-4) * n_bands)))
                if c.x >= 0.0:
                    pos_x_max[bi] = max(pos_x_max[bi], c.x)
                else:
                    neg_x_max[bi] = max(neg_x_max[bi], -c.x)

    for vi, v in enumerate(verts):
        co = mat_w @ v.co
        x, y, z = co.x, co.y, co.z

        w: Dict[str, float] = {}
        for g in v.groups:
            bname = idx_to_name.get(g.group)
            if bname and g.weight > 1e-6:
                w[bname] = float(g.weight)

        # --- Rigid Sub-Part Override (detached hair, sneaker soles, satchel pouch) ---
        if vi in subpart_overrides:
            w = dict(subpart_overrides[vi])
            # Skip rules 0-4, proceed directly to Rule 5 clean/cap/normalize
        elif abs(x) >= wrist_x - 0.012 * H and hand_z_lo <= z <= hand_z_hi:
            # --- Geometric Hand & Finger-Zone Weights (0 voxel-heat bleed) ---
            w = assign_geometric_finger_weight(co, lm, bone_segs, has_fingers=has_fingers)
        else:
            # --- Rule 0: Smooth Asymmetric Hip/Waist Accessory Blend (pre-smooth pass only) ---
            if apply_midline_hips_ramp and hip_band_z0 <= z <= hip_band_z1:
                bi = min(n_bands - 1, max(0, int((z - hip_band_z0) / max(hip_band_z1 - hip_band_z0, 1e-4) * n_bands)))
                opp_max = neg_x_max[bi] if x >= 0.0 else pos_x_max[bi]
                this_max = pos_x_max[bi] if x >= 0.0 else neg_x_max[bi]
                if (this_max - opp_max) >= 0.015 * H and abs(x) > opp_max + 0.004 * H:
                    t_z = smoothstep((z - hip_band_z0) / max(0.045 * H, 1e-4))
                    t_x = smoothstep((abs(x) - (opp_max + 0.004 * H)) / max(0.030 * H, 1e-4))
                    lock_frac = 0.85 * t_z * t_x
                    if lock_frac > 0.01:
                        t_sp = smoothstep((z - spine_z) / max(chest_z - spine_z, 1e-4))
                        w_hip = lock_frac * (1.0 - t_sp * 0.5)
                        w_sp = lock_frac * (t_sp * 0.5)
                        for kb in list(w.keys()):
                            w[kb] *= (1.0 - lock_frac)
                        w["Hips"] = w.get("Hips", 0.0) + w_hip
                        if w_sp > 1e-6:
                            w["Spine"] = w.get("Spine", 0.0) + w_sp

            # --- Rule 1: STRICT Left (+X) vs Right (-X) Leg Isolation + Smooth Midline Hips Bridge ---
            if x < -leg_margin:
                for lb in LEFT_LEG_BONES:
                    val = w.pop(lb, 0.0)
                    if val > 0.0:
                        if z < crotch_z - 0.01 * H:
                            rb = MIRROR_MAP[lb]
                            w[rb] = w.get(rb, 0.0) + val
                        else:
                            w["Hips"] = w.get("Hips", 0.0) + val
            elif x > leg_margin:
                for rb in RIGHT_LEG_BONES:
                    val = w.pop(rb, 0.0)
                    if val > 0.0:
                        if z < crotch_z - 0.01 * H:
                            lb = MIRROR_MAP[rb]
                            w[lb] = w.get(lb, 0.0) + val
                        else:
                            w["Hips"] = w.get("Hips", 0.0) + val
            else:
                if z < crotch_z - 0.015 * H:
                    if x < 0.0:
                        for lb in LEFT_LEG_BONES:
                            val = w.pop(lb, 0.0)
                            if val > 0.0:
                                w[MIRROR_MAP[lb]] = w.get(MIRROR_MAP[lb], 0.0) + val
                    else:
                        for rb in RIGHT_LEG_BONES:
                            val = w.pop(rb, 0.0)
                            if val > 0.0:
                                w[MIRROR_MAP[rb]] = w.get(MIRROR_MAP[rb], 0.0) + val
                else:
                    for lb in LEFT_LEG_BONES:
                        rb = MIRROR_MAP[lb]
                        lv = w.pop(lb, 0.0)
                        rv = w.pop(rb, 0.0)
                        avg = 0.5 * (lv + rv)
                        if avg > 1e-6:
                            w[lb] = avg
                            w[rb] = avg

            if apply_midline_hips_ramp and z >= crotch_z - 0.010 * H and abs(x) < midline_blend_w:
                t_z = smoothstep((z - (crotch_z - 0.010 * H)) / max(0.030 * H, 1e-4))
                t_side = smoothstep((abs(x) - leg_margin) / max(midline_blend_w - leg_margin, 1e-4))
                keep_leg = 1.0 - t_z * (1.0 - t_side)
                for b in (LEFT_LEG_BONES | RIGHT_LEG_BONES):
                    if b in w:
                        keep = w[b] * keep_leg
                        removed = w[b] - keep
                        if keep < 1e-6:
                            w.pop(b, None)
                        else:
                            w[b] = keep
                        w["Hips"] = w.get("Hips", 0.0) + removed

            hip_fade_z0 = lm["hip_joint_z"]
            hip_fade_z1 = max(chest_z + 0.04 * H, hip_fade_z0 + 0.17 * H)
            if z > hip_fade_z0:
                keep_leg_z = 1.0 - smoothstep((z - hip_fade_z0) / max(hip_fade_z1 - hip_fade_z0, 1e-4))
                for b in (LEFT_LEG_BONES | RIGHT_LEG_BONES):
                    if b in w:
                        keep = w[b] * keep_leg_z
                        removed = w[b] - keep
                        if keep < 1e-6:
                            w.pop(b, None)
                        else:
                            w[b] = keep
                        target_b = "Hips" if z < chest_z else "Spine"
                        w[target_b] = w.get(target_b, 0.0) + removed

            # --- Rule 2: Strict Left/Right Arm Midline Isolation ---
            if x < -0.005:
                for b in LEFT_ARM_BONES:
                    val = w.pop(b, 0.0)
                    if val > 0.0:
                        w[MIRROR_MAP[b]] = w.get(MIRROR_MAP[b], 0.0) + val
            elif x > 0.005:
                for b in RIGHT_ARM_BONES:
                    val = w.pop(b, 0.0)
                    if val > 0.0:
                        w[MIRROR_MAP[b]] = w.get(MIRROR_MAP[b], 0.0) + val

            # --- Rule 3: Arm vs Torso Isolation (below armpit, above shoulder, & outer arms) ---
            if apply_arm_isolation:
                arm_x_cutoff = shoulder_x + 0.055 * H
                if abs(x) < arm_x_cutoff and z < armpit_cut_z + armpit_blend_band:
                    tz = smoothstep((z - armpit_cut_z) / max(armpit_blend_band, 1e-4))
                    tx = smoothstep((abs(x) - shoulder_x * 0.90) / max(arm_x_cutoff - shoulder_x * 0.90, 1e-4))
                    keep_frac = clamp(tz + (1.0 - tz) * tx, 0.0, 1.0)
                    if z < spine_z:
                        target_torso = "Hips"
                    elif z < chest_z:
                        target_torso = "Spine"
                    elif z < upper_chest_z:
                        target_torso = "Chest"
                    else:
                        target_torso = "UpperChest"

                    for b in (LEFT_ARM_OUTER | RIGHT_ARM_OUTER):
                        if b in w:
                            removed = w[b] * (1.0 - keep_frac)
                            w[b] *= keep_frac
                            if w[b] < 1e-6:
                                w.pop(b, None)
                            w[target_torso] = w.get(target_torso, 0.0) + removed

                if z < chest_z:
                    for b in (LEFT_ARM_BONES | RIGHT_ARM_BONES):
                        val = w.pop(b, 0.0)
                        if val > 0.0:
                            target_torso = "Hips" if z < spine_z else "Spine"
                            w[target_torso] = w.get(target_torso, 0.0) + val

                if z > arm_z_high and abs(x) < shoulder_x * 1.15:
                    fade_span = max(neck_z - arm_z_high, 0.03 * H)
                    keep_arm = 1.0 - smoothstep((z - arm_z_high) / fade_span)
                    for b in (LEFT_ARM_OUTER | RIGHT_ARM_OUTER):
                        if b in w:
                            removed = w[b] * (1.0 - keep_arm)
                            w[b] *= keep_arm
                            if w[b] < 1e-6:
                                w.pop(b, None)
                            target_b = "UpperChest" if z < neck_base_z else "Neck"
                            w[target_b] = w.get(target_b, 0.0) + removed

                if abs(x) > shoulder_x + 0.055 * H and (arm_z_low - 0.08 * H) <= z <= (arm_z_high + 0.06 * H):
                    arm_side_upper = "LeftUpperArm" if x > 0 else "RightUpperArm"
                    for b in (TORSO_BONES | HEAD_BONES | LEFT_LEG_BONES | RIGHT_LEG_BONES):
                        val = w.pop(b, 0.0)
                        if val > 0.0:
                            w[arm_side_upper] = w.get(arm_side_upper, 0.0) + val

            # --- Rule 4: Rigid Head / Hair / Ears Lock above Neck Plane ---
            if apply_head_lock:
                head_lock_z = head_base_z + 0.025 * H
                if z >= head_lock_z:
                    w = {"Head": 1.0}
                elif z >= neck_base_z and abs(x) < shoulder_x * 0.90:
                    t_head = smoothstep((z - neck_base_z) / max(head_lock_z - neck_base_z, 1e-4))
                    for b in (LEFT_ARM_OUTER | RIGHT_ARM_OUTER | LEFT_LEG_BONES | RIGHT_LEG_BONES | {"Hips", "Spine"}):
                        val = w.pop(b, 0.0)
                        if val > 0.0:
                            w["Head"] = w.get("Head", 0.0) + val * t_head
                            w["Neck"] = w.get("Neck", 0.0) + val * (1.0 - t_head)

        # --- Rule 5: Clean tiny weights, Cap <= 4, Ensure 0 Unweighted, Normalize ---
        # First check if empty -> assign nearest anatomically valid bone
        total = sum(w.values())
        if total < 1e-4:
            allowed = list(bone_names)
            if z < crotch_z:
                allowed = list(LEFT_LEG_BONES if x >= 0 else RIGHT_LEG_BONES)
            elif z >= head_base_z:
                allowed = ["Head", "Neck"]
            elif abs(x) > shoulder_x:
                allowed = list(LEFT_ARM_BONES if x >= 0 else RIGHT_ARM_BONES)
            else:
                allowed = list(TORSO_BONES)
            allowed = [bn for bn in allowed if bn in bone_segs] or list(bone_names)
            best_b = min(allowed, key=lambda bn: point_to_segment_dist(co, *bone_segs[bn]))
            w = {best_b: 1.0}
        else:
            # Drop weights below clean_threshold (only if something remains)
            filtered = {k: val for k, val in w.items() if val >= clean_threshold}
            if filtered:
                w = filtered
            # Limit total influences to max_influences (keep largest)
            if len(w) > max_influences:
                top = sorted(w.items(), key=lambda kv: kv[1], reverse=True)[:max_influences]
                w = dict(top)
            # Exact normalization to 1.0
            s = sum(w.values())
            if s > 1e-8:
                w = {k: val / s for k, val in w.items()}
            else:
                best_b = min(bone_names, key=lambda bn: point_to_segment_dist(co, *bone_segs[bn]))
                w = {best_b: 1.0}

        for bname, val in w.items():
            new_weights_by_group[bname].append((vi, val))

    # Wipe and write back cleanly
    all_idx = list(range(n_verts))
    for bname, vg in vg_by_name.items():
        vg.remove(all_idx)
        entries = new_weights_by_group[bname]
        for vi, val in entries:
            vg.add([vi], val, "REPLACE")


def smooth_weights_blender(mesh_obj: bpy.types.Object, iterations: int = 3):
    if iterations <= 0:
        return
    select_only(mesh_obj)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    try:
        bpy.ops.object.vertex_group_smooth(
            group_select_mode="ALL",
            factor=0.5,
            repeat=iterations,
            expand=0.0,
        )
    except Exception as e:
        print(f"[04_rig_humanoid] Warning: vertex_group_smooth failed ({e})")
    bpy.ops.object.mode_set(mode="OBJECT")


def transfer_weights_from_proxy(proxy: bpy.types.Object, target_mesh: bpy.types.Object):
    """Transfer all vertex groups from watertight Voxel_Proxy via DATA_TRANSFER (POLYINTERP_NEAREST)."""
    ensure_object_mode()
    target_mesh.vertex_groups.clear()

    # Pre-create matching vertex groups on target so NAME mapping always works cleanly
    for vg in proxy.vertex_groups:
        target_mesh.vertex_groups.new(name=vg.name)

    select_only(target_mesh)
    mod = target_mesh.modifiers.new(name="WeightTransfer", type="DATA_TRANSFER")
    mod.object = proxy
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0

    bpy.ops.object.modifier_apply(modifier=mod.name)


def audit_mesh_weights(mesh_obj: bpy.types.Object, valid_bones: set) -> dict:
    max_inf = 0
    unweighted = 0
    max_sum_err = 0.0
    n_verts = len(mesh_obj.data.vertices)
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}

    for v in mesh_obj.data.vertices:
        ws = [g.weight for g in v.groups if g.weight > 1e-6 and idx_to_name.get(g.group) in valid_bones]
        cnt = len(ws)
        if cnt > max_inf:
            max_inf = cnt
        if cnt == 0:
            unweighted += 1
            max_sum_err = max(max_sum_err, 1.0)
        else:
            err = abs(sum(ws) - 1.0)
            if err > max_sum_err:
                max_sum_err = err

    return {
        "verts": n_verts,
        "polys": len(mesh_obj.data.polygons),
        "max_weights_per_vert": max_inf,
        "unweighted_verts": unweighted,
        "weight_sum_max_err": round(max_sum_err, 6),
    }


def parent_mesh_to_armature(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object):
    ensure_object_mode()
    mesh_obj.parent = arm_obj
    mesh_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()

    # Ensure single clean Armature modifier (standard LBS matching Unity)
    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            mesh_obj.modifiers.remove(mod)
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False
    mod.use_deform_preserve_volume = False


def load_reference_armature(ref_blend: str, lm: Dict[str, float]) -> Tuple[bpy.types.Object, float, Dict[str, float]]:
    """Load an exact reference Armature (e.g. chotu_v4_hero) and sync landmark dict to its bones."""
    if not os.path.isfile(ref_blend):
        raise FileNotFoundError(f"Reference rig blend not found: {ref_blend}")
    with bpy.data.libraries.load(ref_blend, link=False) as (data_from, data_to):
        arm_cands = [n for n in data_from.objects if "armature" in n.lower()]
        if not arm_cands:
            raise RuntimeError(f"No Armature found in reference blend: {ref_blend}")
        data_to.objects = [arm_cands[0]]
    arm_obj = data_to.objects[0]
    bpy.context.collection.objects.link(arm_obj)
    arm_obj.name = "Armature"
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    if arm_obj.animation_data:
        arm_obj.animation_data_clear()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    bones = arm_obj.data.bones
    lm_out = dict(lm)
    if "LeftHand" in bones:
        lm_out["wrist_x"] = abs(bones["LeftHand"].head_local.x)
        lm_out["arm_z"] = bones["LeftHand"].head_local.z
        lm_out["arm_y"] = bones["LeftHand"].head_local.y
    if "LeftIndexProximal" in bones:
        lm_out["hand_tip_x"] = abs(bones["LeftIndexProximal"].tail_local.x)
    elif "LeftHand" in bones:
        lm_out["hand_tip_x"] = abs(bones["LeftHand"].tail_local.x)
    if "LeftUpperArm" in bones and "LeftLowerArm" in bones:
        lm_out["shoulder_x"] = abs(bones["LeftUpperArm"].head_local.x)
        lm_out["elbow_x"] = abs(bones["LeftLowerArm"].head_local.x)
        arm_vec = bones["LeftLowerArm"].tail_local - bones["LeftUpperArm"].head_local
        horiz = math.hypot(arm_vec.x, arm_vec.y)
        tpose_angle_deg = round(math.degrees(math.atan2(abs(arm_vec.z), max(horiz, 1e-6))), 3)
    else:
        tpose_angle_deg = 0.0
    if "LeftFoot" in bones:
        lm_out["ankle_z"] = bones["LeftFoot"].head_local.z
        lm_out["foot_z"] = bones["LeftFoot"].tail_local.z
        lm_out["ball_y"] = bones["LeftFoot"].tail_local.y
    if "LeftToes" in bones:
        lm_out["toe_y"] = bones["LeftToes"].tail_local.y
    if "Neck" in bones:
        lm_out["neck_base_z"] = bones["Neck"].head_local.z
        lm_out["head_base_z"] = bones["Neck"].tail_local.z
    if "Spine" in bones:
        lm_out["spine_z"] = bones["Spine"].head_local.z
    if "Chest" in bones:
        lm_out["chest_z"] = bones["Chest"].head_local.z
    if "UpperChest" in bones:
        lm_out["upper_chest_z"] = bones["UpperChest"].head_local.z
    return arm_obj, tpose_angle_deg, lm_out


def main():
    args = parse_args()
    budgets = load_budgets(args.budgets, args.profile)
    max_influences = int(budgets.get("max_weights", 4))

    # Optional standalone GLB import for direct unit testing
    if args.input_glb:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=args.input_glb)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        if len(meshes) > 1:
            deselect_all()
            for m in meshes:
                m.select_set(True)
            bpy.context.view_layer.objects.active = meshes[0]
            bpy.ops.object.join()
        m0 = [o for o in bpy.data.objects if o.type == "MESH"][0]
        m0.name = "Mesh_LOD0"
        select_only(m0)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        # Ground at Z=0, center X/Y=0
        pts = [m0.matrix_world @ v.co for v in m0.data.vertices]
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        zmin = min(p.z for p in pts)
        m0.location = (-cx, -cy, -zmin)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    lods = get_lod_meshes()
    lod0 = lods[0]
    print(f"[04_rig_humanoid] Target LOD meshes: {[o.name for o in lods]}")

    clean_existing_rig(lods)

    # Ensure clean transforms on all LODs
    for obj in lods:
        select_only(obj)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    # 1. Detect anatomical landmarks from Mesh_LOD0
    lm = detect_landmarks(lod0)
    if args.arm_span > 0.0:
        half_span = 0.5 * args.arm_span
        if half_span > lm["hand_tip_x"] + 0.02 * lm["height"]:
            # Wrist-capped base mesh: current tip is wrist_x, full reach is 0.5 * arm_span
            lm["wrist_x"] = round(min(lm["hand_tip_x"] / 0.96, lm["wrist_x"] + 0.10 * lm["height"]), 5)
            lm["hand_tip_x"] = round(half_span, 5)

    auto_fingers, finger_lm = detect_finger_spread(lod0, lm)
    use_fingers = bool(args.with_fingers or auto_fingers)
    if use_fingers and not args.ref_rig:
        lm["wrist_x"] = finger_lm["wrist_x"]

    print(f"[04_rig_humanoid] Landmarks: H={lm['height']}m, crotch={lm['crotch_z']}m, "
          f"arm_z={lm['arm_z']}m, neck={lm['neck_z']}m, leg_x={lm['leg_x']}m, "
          f"shoulder_x={lm['shoulder_x']}m, wrist_x={lm['wrist_x']}m, with_fingers={use_fingers} (auto={auto_fingers})")

    # 2. Build 22-bone (or 28-bone w/ fingers) Unity Mecanim Humanoid Armature
    if args.ref_rig:
        arm_obj, tpose_angle_deg, lm = load_reference_armature(os.path.abspath(args.ref_rig), lm)
        use_fingers = any(fn in arm_obj.data.bones for fn in FINGER_BONE_NAMES)
    else:
        arm_obj, tpose_angle_deg = build_humanoid_armature(lm, with_fingers=use_fingers, finger_lm=finger_lm)
    bone_names = [b.name for b in arm_obj.data.bones]
    print(f"[04_rig_humanoid] Built Armature with {len(bone_names)} bones (T-pose arm angle={tpose_angle_deg} deg)")

    # 3. Build watertight Voxel_Proxy & bind core 22 bones via 10x scaled Bone Heat
    #    (Temporarily exclude finger bones from Voxel_Proxy heat so there is ZERO voxel-heat finger bleed!)
    finger_disabled = []
    for fn in FINGER_BONE_NAMES:
        b = arm_obj.data.bones.get(fn)
        if b is not None and b.use_deform:
            b.use_deform = False
            finger_disabled.append(fn)

    voxel_size = max(0.0035, lm["height"] * args.voxel_res)
    proxy = build_voxel_proxy(lod0, voxel_size=voxel_size)
    rig_method = bind_voxel_proxy_10x(arm_obj, proxy)

    for fn in finger_disabled:
        b = arm_obj.data.bones.get(fn)
        if b is not None:
            b.use_deform = True

    # 4. Pre-clean + smooth weights on watertight Voxel_Proxy (handles split-vertex faceted LODs!)
    # Scale smooth iterations to dense Voxel_Proxy resolution so blend zone spans ~6cm at joints
    proxy_smooth_iters = max(3, args.smooth_iters * 4)
    surgical_weight_cleanup(
        proxy, arm_obj, lm,
        leg_margin=args.leg_margin,
        max_influences=max_influences,
        clean_threshold=0.005,
        apply_head_lock=True,
        apply_arm_isolation=True,
        apply_midline_hips_ramp=True,
        apply_subpart_isolation=False,
    )
    smooth_weights_blender(proxy, iterations=proxy_smooth_iters)
    # Re-enforce strict cross-side isolation after smoothing WITHOUT adding sharp post-smooth steps!
    surgical_weight_cleanup(
        proxy, arm_obj, lm,
        leg_margin=args.leg_margin,
        max_influences=max_influences,
        clean_threshold=0.01,
        apply_head_lock=True,
        apply_arm_isolation=True,
        apply_midline_hips_ramp=False,
        apply_subpart_isolation=False,
    )

    # 5. Transfer clean smoothed weights to Mesh_LOD0, Mesh_LOD1, Mesh_LOD2
    valid_bones = set(bone_names)
    lod_stats = {}
    overall_max_weights = 0
    overall_unweighted = 0
    overall_sum_err = 0.0

    for lod in lods:
        transfer_weights_from_proxy(proxy, lod)
        # Smooth weights on the actual target LOD topology (no-op on disconnected split verts,
        # silky-smooth on QuadriFlow/welded LODs!), then re-enforce strict isolation + geometric fingers + 4-bone cap!
        smooth_weights_blender(lod, iterations=max(3, args.smooth_iters))
        surgical_weight_cleanup(
            lod, arm_obj, lm,
            leg_margin=args.leg_margin,
            max_influences=max_influences,
            clean_threshold=0.01,
            apply_head_lock=True,
            apply_arm_isolation=True,
            apply_midline_hips_ramp=False,
            apply_subpart_isolation=True,
        )
        parent_mesh_to_armature(lod, arm_obj)
        stats = audit_mesh_weights(lod, valid_bones)
        lod_stats[lod.name] = stats
        overall_max_weights = max(overall_max_weights, stats["max_weights_per_vert"])
        overall_unweighted += stats["unweighted_verts"]
        overall_sum_err = max(overall_sum_err, stats["weight_sum_max_err"])
        print(f"[04_rig_humanoid] {lod.name}: verts={stats['verts']}, "
              f"max_w={stats['max_weights_per_vert']}, unwt={stats['unweighted_verts']}, "
              f"sum_err={stats['weight_sum_max_err']}")

    # 6. Remove temporary Voxel_Proxy
    bpy.data.objects.remove(proxy, do_unlink=True)

    # Ensure Armature is clean at origin, scale (1,1,1), Pose reset
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)

    # Save output .blend
    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[04_rig_humanoid] Saved rigged blend -> {out_blend}")

    # Write stage4.json report
    report = {
        "status": "ok" if (overall_unweighted == 0 and overall_max_weights <= max_influences) else "error",
        "asset_type": "humanoid",
        "rig_method": rig_method,
        "with_fingers": use_fingers,
        "auto_detected_fingers": auto_fingers,
        "bone_count": len(bone_names),
        "bone_names": bone_names,
        "max_weights_per_vert": overall_max_weights,
        "unweighted_verts": overall_unweighted,
        "weight_sum_max_err": round(overall_sum_err, 6),
        "tpose_arm_angle_deg": tpose_angle_deg,
        "smooth_iters": args.smooth_iters,
        "landmarks": lm,
        "lod_stats": lod_stats,
        "out_blend": out_blend,
    }

    if args.report:
        rep_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(rep_path), exist_ok=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[04_rig_humanoid] Wrote report -> {rep_path}")

    if overall_unweighted > 0 or overall_max_weights > max_influences:
        print("[04_rig_humanoid] ERROR: Weight contract violated!")
        sys.exit(1)


if __name__ == "__main__":
    main()
