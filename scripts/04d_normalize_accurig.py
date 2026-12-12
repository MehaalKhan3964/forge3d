"""
Stage 4d (AccuRIG Normalizer):
Normalizes a free Reallusion AccuRIG FBX into the exact Forge3D Stage 4 contract:
- Renames Reallusion CC_Base_* / RL_* / Mixamo bones to exact Unity Mecanim Humanoid names.
- Strips leaf, twist, facial, and extra bones while merging their weights into the nearest kept ancestor.
- Aligns scale/grounding to Mesh_LOD0, sets clean Armature at (0,0,0) scale (1,1,1).
- Transfers weights to Mesh_LOD0, Mesh_LOD1, Mesh_LOD2 via DATA_TRANSFER (POLYINTERP_NEAREST).
- Enforces strictly <= 4 weights/vert, 0 unweighted verts, normalized to 1.0 +- 0.001.

Usage:
    blender -b <stage3_blend> -P 04d_normalize_accurig.py -- <out_blend> \
        --accurig-fbx <accurig.fbx> [--budgets <budgets.json>] [--report <stage4.json>] \
        [--keep-fingers]
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Vector, Matrix


# Exact Unity Mecanim 22-bone canonical mapping from Reallusion AccuRIG / ActorCore / Mixamo names
CANONICAL_BONE_MAP: Dict[str, str] = {
    # Hips & Spine
    "cc_base_hip": "Hips",
    "rl_hip": "Hips",
    "hips": "Hips",
    "mixamorig:hips": "Hips",
    "cc_base_waist": "Spine",
    "rl_waist": "Spine",
    "spine": "Spine",
    "mixamorig:spine": "Spine",
    "cc_base_spine01": "Chest",
    "rl_spine01": "Chest",
    "spine1": "Chest",
    "chest": "Chest",
    "mixamorig:spine1": "Chest",
    "cc_base_spine02": "UpperChest",
    "rl_spine02": "UpperChest",
    "spine2": "UpperChest",
    "upperchest": "UpperChest",
    "mixamorig:spine2": "UpperChest",
    "cc_base_necktwist01": "Neck",
    "cc_base_neck": "Neck",
    "rl_neck": "Neck",
    "neck": "Neck",
    "mixamorig:neck": "Neck",
    "cc_base_head": "Head",
    "rl_head": "Head",
    "head": "Head",
    "mixamorig:head": "Head",
    # Left Arm
    "cc_base_l_clavicle": "LeftShoulder",
    "rl_l_clavicle": "LeftShoulder",
    "leftshoulder": "LeftShoulder",
    "mixamorig:leftshoulder": "LeftShoulder",
    "cc_base_l_upperarm": "LeftUpperArm",
    "rl_l_upperarm": "LeftUpperArm",
    "leftupperarm": "LeftUpperArm",
    "leftarm": "LeftUpperArm",
    "mixamorig:leftarm": "LeftUpperArm",
    "cc_base_l_forearm": "LeftLowerArm",
    "rl_l_forearm": "LeftLowerArm",
    "leftlowerarm": "LeftLowerArm",
    "leftforearm": "LeftLowerArm",
    "mixamorig:leftforearm": "LeftLowerArm",
    "cc_base_l_hand": "LeftHand",
    "rl_l_hand": "LeftHand",
    "lefthand": "LeftHand",
    "mixamorig:lefthand": "LeftHand",
    # Right Arm
    "cc_base_r_clavicle": "RightShoulder",
    "rl_r_clavicle": "RightShoulder",
    "rightshoulder": "RightShoulder",
    "mixamorig:rightshoulder": "RightShoulder",
    "cc_base_r_upperarm": "RightUpperArm",
    "rl_r_upperarm": "RightUpperArm",
    "rightupperarm": "RightUpperArm",
    "rightarm": "RightUpperArm",
    "mixamorig:rightarm": "RightUpperArm",
    "cc_base_r_forearm": "RightLowerArm",
    "rl_r_forearm": "RightLowerArm",
    "rightlowerarm": "RightLowerArm",
    "rightforearm": "RightLowerArm",
    "mixamorig:rightforearm": "RightLowerArm",
    "cc_base_r_hand": "RightHand",
    "rl_r_hand": "RightHand",
    "righthand": "RightHand",
    "mixamorig:righthand": "RightHand",
    # Left Leg
    "cc_base_l_thigh": "LeftUpperLeg",
    "rl_l_thigh": "LeftUpperLeg",
    "leftupperleg": "LeftUpperLeg",
    "leftupleg": "LeftUpperLeg",
    "mixamorig:leftupleg": "LeftUpperLeg",
    "cc_base_l_calf": "LeftLowerLeg",
    "rl_l_calf": "LeftLowerLeg",
    "leftlowerleg": "LeftLowerLeg",
    "leftleg": "LeftLowerLeg",
    "mixamorig:leftleg": "LeftLowerLeg",
    "cc_base_l_foot": "LeftFoot",
    "rl_l_foot": "LeftFoot",
    "leftfoot": "LeftFoot",
    "mixamorig:leftfoot": "LeftFoot",
    "cc_base_l_toebase": "LeftToes",
    "rl_l_toebase": "LeftToes",
    "lefttoes": "LeftToes",
    "lefttoebase": "LeftToes",
    "mixamorig:lefttoebase": "LeftToes",
    # Right Leg
    "cc_base_r_thigh": "RightUpperLeg",
    "rl_r_thigh": "RightUpperLeg",
    "rightupperleg": "RightUpperLeg",
    "rightupleg": "RightUpperLeg",
    "mixamorig:rightupleg": "RightUpperLeg",
    "cc_base_r_calf": "RightLowerLeg",
    "rl_r_calf": "RightLowerLeg",
    "rightlowerleg": "RightLowerLeg",
    "rightleg": "RightLowerLeg",
    "mixamorig:rightleg": "RightLowerLeg",
    "cc_base_r_foot": "RightFoot",
    "rl_r_foot": "RightFoot",
    "rightfoot": "RightFoot",
    "mixamorig:rightfoot": "RightFoot",
    "cc_base_r_toebase": "RightToes",
    "rl_r_toebase": "RightToes",
    "righttoes": "RightToes",
    "righttoebase": "RightToes",
    "mixamorig:righttoebase": "RightToes",
}

FINGER_RE = re.compile(
    r"^(?:cc_base_|rl_|mixamorig:)?([lr]|left|right)_?(thumb|index|mid|middle|ring|pinky|little)_?0?([123])$",
    re.IGNORECASE,
)

FINGER_NAME_NORM = {
    "thumb": "Thumb",
    "index": "Index",
    "mid": "Middle",
    "middle": "Middle",
    "ring": "Ring",
    "pinky": "Little",
    "little": "Little",
}
FINGER_SEG_NORM = {"1": "Proximal", "2": "Intermediate", "3": "Distal"}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Stage 4d Reallusion AccuRIG FBX Normalizer")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--accurig-fbx", required=True, help="Path to exported AccuRIG .fbx file")
    p.add_argument("--budgets", default=None, help="Path to budgets.json")
    p.add_argument("--report", default=None, help="Output stage4.json report path")
    p.add_argument("--keep-fingers", action="store_true", help="Keep 30 finger bones (<= 55 bone cap)")
    args, _unknown = p.parse_known_args(argv)
    return args


def load_budgets(path: Optional[str]) -> dict:
    defaults = {"max_weights": 4, "max_bones": 55, "stylized_max_bones": 28}
    if not path or not os.path.isfile(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        qa = data.get("qa", data.get("qa_thresholds", {}))
        if isinstance(qa, dict):
            defaults["max_weights"] = int(qa.get("max_weights", 4))
            defaults["max_bones"] = int(qa.get("max_bones_humanoid", 55))
            defaults["stylized_max_bones"] = int(qa.get("max_bones_stylized", 28))
    except Exception as e:
        print(f"[04d_normalize_accurig] Warning: could not parse budgets.json: {e}")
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


def map_bone_name(raw_name: str, keep_fingers: bool) -> Optional[str]:
    key = raw_name.strip().lower()
    # Ignore explicit leaf/end/nub/twist bones
    if any(tok in key for tok in ("_end", "_nub", "twist02", "twist01", "boneroot", "facial", "jaw", "eye", "tongue", "teeth", "sharebone")):
        # Exception: CC_Base_NeckTwist01 IS the primary Neck bone in AccuRIG!
        if key != "cc_base_necktwist01":
            return None
    if key in CANONICAL_BONE_MAP:
        return CANONICAL_BONE_MAP[key]
    if keep_fingers:
        m = FINGER_RE.match(key)
        if m:
            side_raw, fname, seg = m.groups()
            side = "Left" if side_raw.lower() in ("l", "left") else "Right"
            return f"{side}{FINGER_NAME_NORM[fname.lower()]}{FINGER_SEG_NORM[seg]}"
    return None


def get_lod_meshes() -> List[bpy.types.Object]:
    lods = []
    for name in ("Mesh_LOD0", "Mesh_LOD1", "Mesh_LOD2"):
        obj = bpy.data.objects.get(name)
        if obj and obj.type == "MESH":
            lods.append(obj)
    if lods:
        return lods
    skip = {"Source_High", "Bake_Cage", "Clean_Manifold"}
    cands = [o for o in bpy.data.objects if o.type == "MESH" and o.name not in skip and not o.name.endswith("_COL")]
    if not cands:
        raise RuntimeError("No target Mesh_LOD0..2 found in blend scene.")
    cands.sort(key=lambda o: len(o.data.polygons), reverse=True)
    return [cands[0]]


def world_bbox(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not pts:
        return Vector((0, 0, 0)), Vector((0, 0, 1))
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return bmin, bmax


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length


def normalize_weights_4bone(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, max_inf: int = 4, clean_thresh: float = 0.01):
    bone_names = [b.name for b in arm_obj.data.bones if b.use_deform]
    valid_set = set(bone_names)
    bone_segs = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.use_deform}

    for vg in list(mesh_obj.vertex_groups):
        if vg.name not in valid_set:
            mesh_obj.vertex_groups.remove(vg)
    vg_by_name = {}
    for bn in bone_names:
        vg = mesh_obj.vertex_groups.get(bn) or mesh_obj.vertex_groups.new(name=bn)
        vg_by_name[bn] = vg

    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    mat_w = mesh_obj.matrix_world
    buckets: Dict[str, List[Tuple[int, float]]] = {bn: [] for bn in bone_names}

    for vi, v in enumerate(mesh_obj.data.vertices):
        w = {}
        for g in v.groups:
            bn = idx_to_name.get(g.group)
            if bn and g.weight > 1e-6:
                w[bn] = float(g.weight)
        if sum(w.values()) < 1e-4:
            co = mat_w @ v.co
            best_b = min(bone_names, key=lambda bn: point_to_segment_dist(co, *bone_segs[bn]))
            w = {best_b: 1.0}
        else:
            filt = {k: val for k, val in w.items() if val >= clean_thresh}
            if filt:
                w = filt
            if len(w) > max_inf:
                w = dict(sorted(w.items(), key=lambda kv: kv[1], reverse=True)[:max_inf])
            s = sum(w.values())
            w = {k: val / s for k, val in w.items()}
        for bn, val in w.items():
            buckets[bn].append((vi, val))

    all_idx = list(range(len(mesh_obj.data.vertices)))
    for bn, vg in vg_by_name.items():
        vg.remove(all_idx)
        for vi, val in buckets[bn]:
            vg.add([vi], val, "REPLACE")


def audit_mesh_weights(mesh_obj: bpy.types.Object, valid_bones: set) -> dict:
    max_inf = 0
    unweighted = 0
    max_sum_err = 0.0
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    for v in mesh_obj.data.vertices:
        ws = [g.weight for g in v.groups if g.weight > 1e-6 and idx_to_name.get(g.group) in valid_bones]
        cnt = len(ws)
        max_inf = max(max_inf, cnt)
        if cnt == 0:
            unweighted += 1
            max_sum_err = max(max_sum_err, 1.0)
        else:
            max_sum_err = max(max_sum_err, abs(sum(ws) - 1.0))
    return {
        "verts": len(mesh_obj.data.vertices),
        "polys": len(mesh_obj.data.polygons),
        "max_weights_per_vert": max_inf,
        "unweighted_verts": unweighted,
        "weight_sum_max_err": round(max_sum_err, 6),
    }


def main():
    args = parse_args()
    budgets = load_budgets(args.budgets)
    max_inf = int(budgets["max_weights"])

    if not os.path.isfile(args.accurig_fbx):
        raise FileNotFoundError(f"AccuRIG FBX not found: {args.accurig_fbx}")

    lods = get_lod_meshes()
    lod0 = lods[0]

    # Clean existing rigs on target LODs
    ensure_object_mode()
    for lod in lods:
        if lod.parent and lod.parent.type == "ARMATURE":
            mat = lod.matrix_world.copy()
            lod.parent = None
            lod.matrix_world = mat
        for mod in list(lod.modifiers):
            if mod.type in ("ARMATURE", "DATA_TRANSFER"):
                lod.modifiers.remove(mod)
        lod.vertex_groups.clear()
    for obj in list(bpy.data.objects):
        if obj.type == "ARMATURE":
            bpy.data.objects.remove(obj, do_unlink=True)

    # Import AccuRIG FBX and capture newly imported objects
    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(
        filepath=os.path.abspath(args.accurig_fbx),
        automatic_bone_orientation=False,
        ignore_leaf_bones=True,
    )
    imported = [o for o in bpy.data.objects if o not in before_objs]
    arm_objs = [o for o in imported if o.type == "ARMATURE"]
    mesh_objs = [o for o in imported if o.type == "MESH"]

    if not arm_objs:
        raise RuntimeError(f"No Armature found inside AccuRIG FBX: {args.accurig_fbx}")
    if not mesh_objs:
        raise RuntimeError(f"No skinned Mesh found inside AccuRIG FBX: {args.accurig_fbx}")

    arm_obj = arm_objs[0]
    arm_obj.name = "Armature"

    # Join multiple imported AccuRIG meshes into a single weight-transfer source
    if len(mesh_objs) > 1:
        deselect_all()
        for mo in mesh_objs:
            mo.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.object.join()
        src_mesh = mesh_objs[0]
    else:
        src_mesh = mesh_objs[0]
    src_mesh.name = "AccuRIG_SrcMesh"

    # Align AccuRIG Armature + SrcMesh scale/grounding to exact Mesh_LOD0 world bbox
    lod_min, lod_max = world_bbox(lod0)
    src_min, src_max = world_bbox(src_mesh)
    lod_h = max(lod_max.z - lod_min.z, 1e-4)
    src_h = max(src_max.z - src_min.z, 1e-4)
    scale_ratio = lod_h / src_h

    # Apply uniform scale & grounding offset via parent Armature
    ensure_object_mode()
    arm_obj.scale = arm_obj.scale * scale_ratio
    bpy.context.view_layer.update()
    src_min2, src_max2 = world_bbox(src_mesh)
    lod_cx = 0.5 * (lod_min.x + lod_max.x)
    lod_cy = 0.5 * (lod_min.y + lod_max.y)
    src_cx = 0.5 * (src_min2.x + src_max2.x)
    src_cy = 0.5 * (src_min2.y + src_max2.y)
    arm_obj.location += Vector((lod_cx - src_cx, lod_cy - src_cy, lod_min.z - src_min2.z))
    bpy.context.view_layer.update()

    # Apply transforms cleanly to Armature & SrcMesh (strip modifiers on SrcMesh so bone renames don't mutate it unexpectedly)
    select_only(src_mesh)
    mat_src = src_mesh.matrix_world.copy()
    src_mesh.parent = None
    src_mesh.matrix_world = mat_src
    src_mesh.modifiers.clear()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    select_only(arm_obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)

    # Plan bone renames & strips (merging stripped bone weights into nearest kept ancestor!)
    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones

    raw_to_canonical: Dict[str, Optional[str]] = {}
    used_canonical = set()
    for b in eb:
        mapped = map_bone_name(b.name, keep_fingers=args.keep_fingers)
        if mapped and mapped not in used_canonical:
            raw_to_canonical[b.name] = mapped
            used_canonical.add(mapped)
        else:
            raw_to_canonical[b.name] = None

    # For every stripped bone, find its nearest kept ancestor (fallback: Hips)
    merge_target: Dict[str, str] = {}
    stripped_bones: List[str] = []
    for b in list(eb):
        if raw_to_canonical[b.name] is not None:
            continue
        stripped_bones.append(b.name)
        cur = b.parent
        target_canon = None
        while cur is not None:
            if raw_to_canonical.get(cur.name) is not None:
                target_canon = raw_to_canonical[cur.name]
                break
            cur = cur.parent
        if target_canon is None:
            target_canon = "Hips" if "Hips" in used_canonical else next(iter(used_canonical))
        merge_target[b.name] = target_canon

    # Reparent kept children across stripped parents, delete stripped bones, rename kept bones
    for b in list(eb):
        if raw_to_canonical[b.name] is not None:
            cur = b.parent
            while cur is not None and raw_to_canonical.get(cur.name) is None:
                cur = cur.parent
            b.parent = cur
            b.use_connect = False

    for bname in stripped_bones:
        b = eb.get(bname)
        if b is not None:
            eb.remove(b)

    # Two-phase rename to avoid name collisions
    temp_names = []
    for b in list(eb):
        canon = raw_to_canonical[b.name]
        tmp = f"__tmp_{canon}"
        b.name = tmp
        temp_names.append((tmp, canon))
    for tmp, canon in temp_names:
        b = eb[tmp]
        b.name = canon
        b.use_deform = True
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, 0.05))

    bpy.ops.object.mode_set(mode="OBJECT")

    # Remap and merge vertex groups on AccuRIG_SrcMesh to match canonical bone names
    idx_to_raw = {vg.index: vg.name for vg in src_mesh.vertex_groups}
    kept_names = [b.name for b in arm_obj.data.bones]
    merged_buckets: Dict[str, Dict[int, float]] = {bn: {} for bn in kept_names}

    for vi, v in enumerate(src_mesh.data.vertices):
        for g in v.groups:
            if g.weight <= 1e-6:
                continue
            rname = idx_to_raw.get(g.group)
            if not rname:
                continue
            target = raw_to_canonical.get(rname) or merge_target.get(rname) or (rname if rname in merged_buckets else None)
            if target and target in merged_buckets:
                merged_buckets[target][vi] = merged_buckets[target].get(vi, 0.0) + float(g.weight)

    src_mesh.vertex_groups.clear()
    for bn in kept_names:
        vg = src_mesh.vertex_groups.new(name=bn)
        for vi, wval in merged_buckets[bn].items():
            vg.add([vi], min(1.0, wval), "REPLACE")

    # Transfer normalized weights from AccuRIG_SrcMesh -> Mesh_LOD0, Mesh_LOD1, Mesh_LOD2
    valid_bones = set(kept_names)
    lod_stats = {}
    overall_max_w = 0
    overall_unwt = 0
    overall_err = 0.0

    for lod in lods:
        lod.vertex_groups.clear()
        for bn in kept_names:
            lod.vertex_groups.new(name=bn)
        select_only(lod)
        mod = lod.modifiers.new(name="AccuRIGTransfer", type="DATA_TRANSFER")
        mod.object = src_mesh
        mod.use_vert_data = True
        mod.data_types_verts = {"VGROUP_WEIGHTS"}
        mod.vert_mapping = "POLYINTERP_NEAREST"
        mod.layers_vgroup_select_src = "ALL"
        mod.layers_vgroup_select_dst = "NAME"
        mod.mix_mode = "REPLACE"
        mod.mix_factor = 1.0
        bpy.ops.object.modifier_apply(modifier=mod.name)

        normalize_weights_4bone(lod, arm_obj, max_inf=max_inf, clean_thresh=0.01)

        lod.parent = arm_obj
        lod.matrix_parent_inverse = arm_obj.matrix_world.inverted()
        amod = lod.modifiers.new(name="Armature", type="ARMATURE")
        amod.object = arm_obj
        amod.use_vertex_groups = True
        amod.use_bone_envelopes = False
        amod.use_deform_preserve_volume = False

        st = audit_mesh_weights(lod, valid_bones)
        lod_stats[lod.name] = st
        overall_max_w = max(overall_max_w, st["max_weights_per_vert"])
        overall_unwt += st["unweighted_verts"]
        overall_err = max(overall_err, st["weight_sum_max_err"])
        print(f"[04d_normalize_accurig] {lod.name}: verts={st['verts']}, max_w={st['max_weights_per_vert']}, unwt={st['unweighted_verts']}")

    # Remove temporary imported AccuRIG mesh & extras
    for obj in imported:
        if obj != arm_obj and obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)

    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[04d_normalize_accurig] Saved normalized AccuRIG blend -> {out_blend}")

    report = {
        "status": "ok" if (overall_unwt == 0 and overall_max_w <= max_inf) else "error",
        "asset_type": "humanoid",
        "rig_method": "accurig_normalized",
        "bone_count": len(kept_names),
        "bone_names": kept_names,
        "stripped_bone_count": len(stripped_bones),
        "max_weights_per_vert": overall_max_w,
        "unweighted_verts": overall_unwt,
        "weight_sum_max_err": round(overall_err, 6),
        "lod_stats": lod_stats,
        "out_blend": out_blend,
    }
    if args.report:
        rep_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(rep_path), exist_ok=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[04d_normalize_accurig] Wrote report -> {rep_path}")

    if report["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
