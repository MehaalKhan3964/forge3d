"""
Stage 4e (Modular Clothes / Equipment):
Skins modular wearable garments/armor/bags onto either:
  1) An existing rigged character's Armature + skin weights (`--ref-rig <char_stage4.blend>`)
     so Unity's ModularEquipmentAttacher can swap skinned gear seamlessly onto the character!
  2) A standalone 1-bone `Root` rig if `--ref-rig` is omitted.

Usage:
    blender -b <stage3_blend> -P 04e_rig_clothes.py -- <out_blend> \
        [--ref-rig <char_stage4.blend>] [--budgets <budgets.json>] [--report <stage4.json>] \
        [--smooth-iters 2]
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import bmesh
import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Stage 4e Modular Clothes Auto-Rigger")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--ref-rig", default="", help="Reference character stage4_rigged.blend to share bones & weights")
    p.add_argument("--budgets", default=None, help="Path to config/budgets.json")
    p.add_argument("--report", default=None, help="Output JSON report path")
    p.add_argument("--smooth-iters", type=int, default=5, help="Post-transfer weight smooth iterations")
    p.add_argument(
        "--slot",
        default="auto",
        choices=["auto", "top", "bottom", "shoes", "hands", "hair", "accessory"],
        help="Modular slot for strict bone-mask locking",
    )
    args, _unknown = p.parse_known_args(argv)
    return args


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
        o = bpy.data.objects.get(name)
        if o and o.type == "MESH":
            lods.append(o)
    if not lods:
        raise RuntimeError("No Mesh_LOD0..3 objects found in blend file.")
    return lods


def clean_existing_rig(lods: List[bpy.types.Object]):
    ensure_object_mode()
    for obj in lods:
        if obj.parent and obj.parent.type == "ARMATURE":
            mat = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mat
        for mod in list(obj.modifiers):
            if mod.type in ("ARMATURE", "DATA_TRANSFER"):
                obj.modifiers.remove(mod)
        obj.vertex_groups.clear()
    for o in list(bpy.data.objects):
        if o.type == "ARMATURE":
            bpy.data.objects.remove(o, do_unlink=True)


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length


def clean_cap_normalize_weights(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    max_influences: int = 4,
    clean_threshold: float = 0.01,
) -> dict:
    ensure_object_mode()
    deform_bones = [b for b in arm_obj.data.bones if b.use_deform] or list(arm_obj.data.bones)
    bone_names = [b.name for b in deform_bones]
    valid_set = set(bone_names)
    bone_segs = {
        b.name: (arm_obj.matrix_world @ b.head_local, arm_obj.matrix_world @ b.tail_local)
        for b in deform_bones
    }

    for vg in list(mesh_obj.vertex_groups):
        if vg.name not in valid_set:
            mesh_obj.vertex_groups.remove(vg)
    vg_by_name = {
        bn: (mesh_obj.vertex_groups.get(bn) or mesh_obj.vertex_groups.new(name=bn))
        for bn in bone_names
    }
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups if vg.name in valid_set}

    mat_w = mesh_obj.matrix_world
    verts = mesh_obj.data.vertices
    n_verts = len(verts)
    new_weights: Dict[str, List[tuple]] = {bn: [] for bn in bone_names}

    for vi, v in enumerate(verts):
        w = {}
        for g in v.groups:
            bn = idx_to_name.get(g.group)
            if bn and g.weight > 1e-6:
                w[bn] = float(g.weight)
        co = mat_w @ v.co
        if sum(w.values()) < 1e-5:
            best_b = min(bone_names, key=lambda bn: point_to_segment_dist(co, *bone_segs[bn]))
            w = {best_b: 1.0}
        else:
            filt = {k: val for k, val in w.items() if val >= clean_threshold}
            if filt:
                w = filt
            if len(w) > max_influences:
                w = dict(sorted(w.items(), key=lambda kv: kv[1], reverse=True)[:max_influences])
            s = sum(w.values())
            w = {k: val / s for k, val in w.items()} if s > 1e-8 else {bone_names[0]: 1.0}

        for bn, val in w.items():
            new_weights[bn].append((vi, val))

    all_idx = list(range(n_verts))
    for bn, vg in vg_by_name.items():
        vg.remove(all_idx)
        for vi, val in new_weights[bn]:
            vg.add([vi], val, "REPLACE")

    # Audit
    max_inf = 0
    unwt = 0
    max_err = 0.0
    idx_map = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    for v in verts:
        ws = [g.weight for g in v.groups if g.weight > 1e-6 and idx_map.get(g.group) in valid_set]
        if not ws:
            unwt += 1
            max_err = max(max_err, 1.0)
        else:
            max_inf = max(max_inf, len(ws))
            max_err = max(max_err, abs(sum(ws) - 1.0))

    return {
        "verts": n_verts,
        "polys": len(mesh_obj.data.polygons),
        "max_weights_per_vert": max_inf,
        "unweighted_verts": unwt,
        "weight_sum_max_err": round(max_err, 6),
    }


def parent_mesh_to_armature(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object):
    ensure_object_mode()
    mesh_obj.parent = arm_obj
    mesh_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            mesh_obj.modifiers.remove(mod)
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False
    mod.use_deform_preserve_volume = False


def load_reference_rig(ref_blend: str):
    if not os.path.isfile(ref_blend):
        raise FileNotFoundError(f"Reference rig blend not found: {ref_blend}")

    with bpy.data.libraries.load(ref_blend, link=False) as (data_from, data_to):
        arm_cands = [n for n in data_from.objects if "armature" in n.lower()]
        body_cands = [n for n in data_from.objects if n == "Mesh_LOD0"]
        if not arm_cands:
            raise RuntimeError(f"No Armature found inside reference blend: {ref_blend}")
        if not body_cands:
            raise RuntimeError(f"No Mesh_LOD0 found inside reference blend: {ref_blend}")
        data_to.objects = [arm_cands[0], body_cands[0]]

    ref_arm = None
    ref_body = None
    for ob in data_to.objects:
        if ob is None:
            continue
        bpy.context.scene.collection.objects.link(ob)
        if ob.type == "ARMATURE":
            ob.name = "Armature"
            ref_arm = ob
        elif ob.type == "MESH":
            ob.name = "_RefBody"
            ref_body = ob

    if ref_arm is None or ref_body is None:
        raise RuntimeError("Failed to link Armature and Mesh_LOD0 from reference blend")

    ref_arm.location = (0.0, 0.0, 0.0)
    ref_arm.rotation_euler = (0.0, 0.0, 0.0)
    ref_arm.scale = (1.0, 1.0, 1.0)
    if ref_arm.animation_data:
        ref_arm.animation_data_clear()
    for pb in ref_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return ref_arm, ref_body


FINGER_BONE_SETS = {
    "LeftThumbProximal", "LeftIndexProximal", "LeftMiddleProximal",
    "RightThumbProximal", "RightIndexProximal", "RightMiddleProximal",
}
ARM_BONE_SETS = {
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
} | FINGER_BONE_SETS
LEFT_LEG_BONES = {"LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes"}
RIGHT_LEG_BONES = {"RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"}
LEG_BONE_SETS = LEFT_LEG_BONES | RIGHT_LEG_BONES
TORSO_BONE_CHAIN = ["Hips", "Spine", "Chest", "UpperChest"]
MIRROR_LEG_MAP = {
    "LeftUpperLeg": "RightUpperLeg", "LeftLowerLeg": "RightLowerLeg",
    "LeftFoot": "RightFoot", "LeftToes": "RightToes",
    "RightUpperLeg": "LeftUpperLeg", "RightLowerLeg": "LeftLowerLeg",
    "RightFoot": "LeftFoot", "RightToes": "LeftToes",
}
MIRROR_ARM_MAP = {
    "LeftShoulder": "RightShoulder", "LeftUpperArm": "RightUpperArm",
    "LeftLowerArm": "RightLowerArm", "LeftHand": "RightHand",
    "RightShoulder": "LeftShoulder", "RightUpperArm": "LeftUpperArm",
    "RightLowerArm": "LeftLowerArm", "RightHand": "LeftHand",
    "LeftThumbProximal": "RightThumbProximal", "LeftIndexProximal": "RightIndexProximal",
    "LeftMiddleProximal": "RightMiddleProximal",
    "RightThumbProximal": "LeftThumbProximal", "RightIndexProximal": "LeftIndexProximal",
    "RightMiddleProximal": "LeftMiddleProximal",
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def extract_armature_landmarks(arm_obj: bpy.types.Object) -> dict:
    bones = arm_obj.data.bones
    mw = arm_obj.matrix_world
    pts = [mw @ b.head_local for b in bones] + [mw @ b.tail_local for b in bones]
    zmin = min((p.z for p in pts), default=0.0)
    zmax = max((p.z for p in pts), default=1.6)
    H = max(zmax - zmin, 0.4)

    def _bh(name, default_pt):
        return (mw @ bones[name].head_local) if name in bones else Vector(default_pt)

    def _bt(name, default_pt):
        return (mw @ bones[name].tail_local) if name in bones else Vector(default_pt)

    hips_z = _bh("Hips", (0, 0, 0.45 * H)).z
    spine_z = _bh("Spine", (0, 0, 0.52 * H)).z
    chest_z = _bh("Chest", (0, 0, 0.60 * H)).z
    upper_chest_z = _bh("UpperChest", (0, 0, 0.68 * H)).z
    neck_z = _bh("Neck", (0, 0, 0.75 * H)).z
    head_base_z = _bh("Head", (0, 0, 0.78 * H)).z

    crotch_z = hips_z - 0.03 * H
    hip_joint_z = hips_z - 0.015 * H
    if "LeftUpperLeg" in bones:
        hip_joint_z = _bh("LeftUpperLeg", (0, 0, 0.42 * H)).z
        crotch_z = min(crotch_z, hip_joint_z - 0.03 * H)

    sh_x = abs(_bh("LeftUpperArm", (0.14 * H, 0, 0.70 * H)).x)
    el_x = abs(_bh("LeftLowerArm", (0.24 * H, 0, 0.70 * H)).x)
    hand_h = _bh("LeftHand", (0.34 * H, 0, 0.70 * H))
    wrist_x = abs(hand_h.x)
    arm_y = hand_h.y
    arm_z = hand_h.z
    if "LeftIndexProximal" in bones:
        hand_tip_x = abs(_bt("LeftIndexProximal", (0.43 * H, arm_y, arm_z)).x)
    else:
        hand_tip_x = abs(_bt("LeftHand", (0.43 * H, arm_y, arm_z)).x)

    ankle_z = _bh("LeftFoot", (0, 0, 0.06 * H)).z
    foot_t = _bt("LeftFoot", (0, -0.07 * H, 0.015 * H))
    foot_z = foot_t.z
    ball_y = foot_t.y
    toe_y = _bt("LeftToes", (0, -0.11 * H, foot_z)).y

    bone_segs = {
        b.name: (mw @ b.head_local, mw @ b.tail_local)
        for b in bones if b.use_deform
    }
    return {
        "height": H,
        "hips_z": hips_z,
        "spine_z": spine_z,
        "chest_z": chest_z,
        "upper_chest_z": upper_chest_z,
        "neck_z": neck_z,
        "head_base_z": head_base_z,
        "hip_joint_z": hip_joint_z,
        "crotch_z": crotch_z,
        "shoulder_x": sh_x,
        "elbow_x": el_x,
        "wrist_x": wrist_x,
        "hand_tip_x": max(hand_tip_x, wrist_x + 0.04 * H),
        "arm_y": arm_y,
        "arm_z": arm_z,
        "ankle_z": ankle_z,
        "foot_z": foot_z,
        "ball_y": ball_y,
        "toe_y": toe_y,
        "has_fingers": any(fn in bones for fn in FINGER_BONE_SETS),
        "bone_segs": bone_segs,
    }


def resolve_slot(requested_slot: str, lod0: bpy.types.Object, lm: dict) -> str:
    if requested_slot and requested_slot != "auto":
        return requested_slot
    pts = [lod0.matrix_world @ v.co for v in lod0.data.vertices]
    if not pts:
        return "top"
    H = lm["height"]
    min_z = min(p.z for p in pts)
    max_z = max(p.z for p in pts)
    min_abs_x = min(abs(p.x) for p in pts)
    if min_z >= lm["neck_z"] - 0.03 * H:
        return "hair"
    if max_z <= lm["ankle_z"] + 0.08 * H:
        return "shoes"
    if min_abs_x >= lm["wrist_x"] - 0.06 * H and min_z >= lm["arm_z"] - 0.14 * H and max_z <= lm["arm_z"] + 0.14 * H:
        return "hands"
    if max_z <= lm["crotch_z"] + 0.16 * H and min_z <= lm["ankle_z"] + 0.07 * H:
        return "bottom"
    # Check asymmetric strap/satchel accessory
    xs = [p.x for p in pts]
    if abs(sum(xs) / len(xs)) > 0.06 * H and (min_z >= lm["crotch_z"] - 0.05 * H):
        return "accessory"
    return "top"


def _write_vertex_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, weights_per_vert: List[Dict[str, float]]):
    deform_bones = [b.name for b in arm_obj.data.bones if b.use_deform] or [b.name for b in arm_obj.data.bones]
    valid_set = set(deform_bones)
    mesh_obj.vertex_groups.clear()
    vg_by_name = {bn: mesh_obj.vertex_groups.new(name=bn) for bn in deform_bones}
    by_group: Dict[str, List[tuple]] = {bn: [] for bn in deform_bones}
    for vi, w in enumerate(weights_per_vert):
        for bn, val in w.items():
            if bn in valid_set and val > 1e-6:
                by_group[bn].append((vi, float(val)))
    for bn, entries in by_group.items():
        vg = vg_by_name[bn]
        for vi, val in entries:
            vg.add([vi], val, "REPLACE")


def assign_hands_slot_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, lm: dict):
    """Assign topological finger-cluster weights (Index/Middle/Thumb + Hand + wrist blend) without webbing splits."""
    from collections import deque

    H = lm["height"]
    wrist_x = lm["wrist_x"]
    hand_tip_x = lm["hand_tip_x"]
    arm_y = lm["arm_y"]
    arm_z = lm["arm_z"]
    hand_len = max(hand_tip_x - wrist_x, 0.04 * H)
    has_fingers = lm["has_fingers"]
    bone_segs = lm["bone_segs"]
    mw = mesh_obj.matrix_world

    # Pre-cluster distal finger tubes per side (u >= 0.62) so Index vs Middle/Ring/Pinky never split a single tube.
    finger_vert_bone: Dict[int, str] = {}
    finger_seed_coords: Dict[str, List[tuple]] = {"Left": [], "Right": []}
    if has_fingers:
        bm = bmesh.new()
        bm.from_mesh(mesh_obj.data)
        bm.verts.ensure_lookup_table()
        world_co = {v.index: (mw @ v.co) for v in bm.verts}
        for side in ("Left", "Right"):
            in_b = f"{side}IndexProximal"
            md_b = f"{side}MiddleProximal"
            th_b = f"{side}ThumbProximal"
            dist_set = {
                v.index
                for v in bm.verts
                if ((world_co[v.index].x >= 0.0) == (side == "Left"))
                and ((abs(world_co[v.index].x) - wrist_x) / hand_len) >= 0.62
            }
            vis = set()
            clusters = []
            for seed_i in sorted(dist_set):
                if seed_i in vis:
                    continue
                comp = []
                q = deque([seed_i])
                vis.add(seed_i)
                while q:
                    cur = q.popleft()
                    comp.append(cur)
                    for e in bm.verts[cur].link_edges:
                        nb = e.other_vert(bm.verts[cur]).index
                        if nb in dist_set and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                if len(comp) >= 6:
                    ys = sorted(world_co[i].y for i in comp)
                    max_u = max((abs(world_co[i].x) - wrist_x) / hand_len for i in comp)
                    med_y = ys[len(ys) // 2]
                    clusters.append((med_y, max_u, min(ys), comp))
            # Filter main fingers reaching well past knuckles (u >= 0.72), ordered anterior (-Y) -> posterior (+Y)
            main_clusters = sorted([c for c in clusters if c[1] >= 0.72], key=lambda item: item[0])
            if len(main_clusters) >= 2:
                idx_cluster = main_clusters[0]
                index_min_y = idx_cluster[2]
                for ci, (_my, _mu, _miny, comp) in enumerate(main_clusters):
                    bname = in_b if ci == 0 else md_b
                    for vi in comp:
                        finger_vert_bone[vi] = bname
                        finger_seed_coords[side].append((world_co[vi], bname))
                for _my, _mu, _miny, comp in clusters:
                    if comp[0] in finger_vert_bone:
                        continue
                    bname = th_b if _my < index_min_y - 0.002 * H else md_b
                    for vi in comp:
                        finger_vert_bone[vi] = bname
                        finger_seed_coords[side].append((world_co[vi], bname))
        bm.free()

    weights_list: List[Dict[str, float]] = []
    for v in mesh_obj.data.vertices:
        co = mw @ v.co
        side = "Left" if co.x >= 0.0 else "Right"
        hand_b = f"{side}Hand"
        lower_b = f"{side}LowerArm"
        u = (abs(co.x) - wrist_x) / hand_len

        if u < 0.14:
            t_w = _smoothstep((u + 0.12) / 0.26)
            if t_w <= 0.01:
                weights_list.append({lower_b: 1.0})
            elif t_w >= 0.99:
                weights_list.append({hand_b: 1.0})
            else:
                weights_list.append({lower_b: 1.0 - t_w, hand_b: t_w})
            continue

        if not has_fingers:
            weights_list.append({hand_b: 1.0})
            continue

        th_b = f"{side}ThumbProximal"
        in_b = f"{side}IndexProximal"
        md_b = f"{side}MiddleProximal"
        seeds = finger_seed_coords[side]

        if seeds:
            if v.index in finger_vert_bone:
                finger_b = finger_vert_bone[v.index]
                u0, u1 = (0.18, 0.36) if finger_b == th_b else (0.48, 0.64)
            else:
                d_th = point_to_segment_dist(co, *bone_segs[th_b]) if th_b in bone_segs else 1e9
                d_in = point_to_segment_dist(co, *bone_segs[in_b]) if in_b in bone_segs else 1e9
                d_md = point_to_segment_dist(co, *bone_segs[md_b]) if md_b in bone_segs else 1e9
                dy = co.y - arm_y
                dz = co.z - arm_z
                if (dy < -0.014 * H and dz < -0.004 * H) or (
                    u < 0.56 and dy < -0.008 * H and d_th < min(d_in, d_md) * 0.85
                ):
                    finger_b = th_b
                    u0, u1 = 0.18, 0.36
                else:
                    # Match palm/knuckle transition (u in [0.48, 0.64)) to the closest distal finger tube
                    best = min(seeds, key=lambda item: (item[0] - co).length_squared)
                    finger_b = best[1]
                    u0, u1 = 0.48, 0.64
        else:
            dy = co.y - arm_y
            dz = co.z - arm_z
            d_th = point_to_segment_dist(co, *bone_segs[th_b]) if th_b in bone_segs else 1e9
            d_in = point_to_segment_dist(co, *bone_segs[in_b]) if in_b in bone_segs else 1e9
            d_md = point_to_segment_dist(co, *bone_segs[md_b]) if md_b in bone_segs else 1e9
            if (dy < -0.004 * H and dz < -0.003 * H) or (
                u < 0.78 and dy < 0.001 * H and dz < 0.002 * H and d_th < min(d_in, d_md) * 0.92
            ):
                finger_b = th_b
                u0, u1 = 0.16, 0.34
            elif dy < 0.002 * H or (dy < 0.004 * H and d_in <= d_md):
                finger_b = in_b
                u0, u1 = 0.46, 0.62
            else:
                finger_b = md_b
                u0, u1 = 0.46, 0.62

        if u <= u0:
            weights_list.append({hand_b: 1.0})
        elif u >= u1:
            weights_list.append({finger_b: 1.0})
        else:
            t_kn = _smoothstep((u - u0) / max(u1 - u0, 1e-4))
            weights_list.append({hand_b: 1.0 - t_kn, finger_b: t_kn})

    _write_vertex_weights(mesh_obj, arm_obj, weights_list)
    select_only(mesh_obj)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    try:
        bpy.ops.object.vertex_group_smooth(
            group_select_mode="ALL",
            factor=0.30,
            repeat=1,
            expand=0.0,
        )
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    except Exception as exc:
        print(f"[04e_rig_clothes] Warning: hands smooth failed ({exc})")
    bpy.ops.object.mode_set(mode="OBJECT")


def assign_shoes_slot_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, lm: dict):
    """Split by X sign (LeftFoot/LeftToes vs RightFoot/RightToes) with clean ball-of-foot Z/Y blend."""
    H = lm["height"]
    ball_y = lm["ball_y"]
    ankle_z = lm["ankle_z"]
    foot_z = lm["foot_z"]
    mw = mesh_obj.matrix_world

    weights_list: List[Dict[str, float]] = []
    for v in mesh_obj.data.vertices:
        co = mw @ v.co
        side = "Left" if co.x >= 0.0 else "Right"
        t_toe = _smoothstep((ball_y - co.y) / max(0.035 * H, 1e-4))
        z_fade = 1.0 - _smoothstep((co.z - (foot_z + 0.035 * H)) / max(0.035 * H, 1e-4))
        w_toe = t_toe * z_fade
        w_foot = 1.0 - w_toe
        if co.z > ankle_z - 0.01 * H:
            t_ank = _smoothstep((co.z - (ankle_z - 0.01 * H)) / max(0.045 * H, 1e-4)) * 0.65
            weights_list.append({
                f"{side}LowerLeg": t_ank,
                f"{side}Foot": w_foot * (1.0 - t_ank),
                f"{side}Toes": w_toe * (1.0 - t_ank),
            })
        else:
            weights_list.append({f"{side}Foot": w_foot, f"{side}Toes": w_toe})
    _write_vertex_weights(mesh_obj, arm_obj, weights_list)


def assign_accessory_slot_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, lm: dict):
    """Strap -> torso bones only; detached pouch sub-shells -> rigid Hips+Spine centroid (no shearing)."""
    H = lm["height"]
    hips_z = lm["hips_z"]
    spine_z = lm["spine_z"]
    chest_z = lm["chest_z"]
    upper_chest_z = lm["upper_chest_z"]
    mw = mesh_obj.matrix_world
    verts = mesh_obj.data.vertices

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    seen = set()
    comps = []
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

    # Classify each connected shell as strap vs pouch sub-shell
    strap_verts = set()
    pouch_verts = []
    for comp in comps:
        pts = [mw @ verts[vi].co for vi in comp]
        xs = [p.x for p in pts]
        zs = [p.z for p in pts]
        z_span = max(zs) - min(zs)
        crosses_mid = (min(xs) < -0.02 * H) and (max(xs) > 0.02 * H)
        is_strap = (z_span > 0.18 * H and (max(zs) > chest_z or crosses_mid))
        if is_strap:
            strap_verts.update(comp)
        else:
            pouch_verts.extend(comp)

    pouch_weight = None
    if pouch_verts:
        pouch_cz = sum((mw @ verts[vi].co).z for vi in pouch_verts) / float(len(pouch_verts))
        t_sp = _smoothstep((pouch_cz - spine_z) / max(chest_z - spine_z, 1e-4)) * 0.55
        pouch_weight = {"Hips": 1.0 - t_sp, "Spine": t_sp}

    def _torso_z_weight(z: float) -> Dict[str, float]:
        if z <= hips_z:
            return {"Hips": 1.0}
        if z <= spine_z:
            t = _smoothstep((z - hips_z) / max(spine_z - hips_z, 1e-4))
            return {"Hips": 1.0 - t, "Spine": t}
        if z <= chest_z:
            t = _smoothstep((z - spine_z) / max(chest_z - spine_z, 1e-4))
            return {"Spine": 1.0 - t, "Chest": t}
        if z <= upper_chest_z:
            t = _smoothstep((z - chest_z) / max(upper_chest_z - chest_z, 1e-4))
            return {"Chest": 1.0 - t, "UpperChest": t}
        return {"UpperChest": 1.0}

    weights_list: List[Dict[str, float]] = []
    for vi, v in enumerate(verts):
        if vi not in strap_verts and pouch_weight is not None:
            weights_list.append(dict(pouch_weight))
        else:
            co = mw @ v.co
            weights_list.append(_torso_z_weight(co.z))
    _write_vertex_weights(mesh_obj, arm_obj, weights_list)


def enforce_slot_bone_mask(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, slot: str, lm: dict):
    """Apply strict slot bone locking on top/bottom after weight transfer + smooth."""
    bones = arm_obj.data.bones
    if "Hips" not in bones:
        return
    H = lm["height"]
    crotch_z = lm["crotch_z"]
    spine_z = lm["spine_z"]
    chest_z = lm["chest_z"]
    up_chest_b = "UpperChest" if "UpperChest" in bones else ("Chest" if "Chest" in bones else "Spine")
    chest_b = "Chest" if "Chest" in bones else "Spine"

    deform_names = [b.name for b in bones if b.use_deform]
    valid_set = set(deform_names)
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups if vg.name in valid_set}
    mw = mesh_obj.matrix_world
    leg_margin = 0.003

    weights_list: List[Dict[str, float]] = []
    for v in mesh_obj.data.vertices:
        co = mw @ v.co
        x, z = co.x, co.z
        w = {idx_to_name[g.group]: float(g.weight) for g in v.groups if g.group in idx_to_name and g.weight > 1e-6}

        if slot == "top":
            # Strip leg, foot, head, and finger weights
            for lb in LEG_BONE_SETS:
                val = w.pop(lb, 0.0)
                if val > 0.0:
                    w["Hips"] = w.get("Hips", 0.0) + val
            val_h = w.pop("Head", 0.0)
            if val_h > 0.0:
                tb = "Neck" if "Neck" in valid_set else up_chest_b
                w[tb] = w.get(tb, 0.0) + val_h
            for fb in FINGER_BONE_SETS:
                val_f = w.pop(fb, 0.0)
                if val_f > 0.0:
                    hb = "LeftHand" if fb.startswith("Left") else "RightHand"
                    w[hb] = w.get(hb, 0.0) + val_f
            # Strict L/R arm isolation across midline
            if x < -0.005:
                for ab in list(w.keys()):
                    if ab.startswith("Left") and ab in MIRROR_ARM_MAP:
                        v_ab = w.pop(ab)
                        w[MIRROR_ARM_MAP[ab]] = w.get(MIRROR_ARM_MAP[ab], 0.0) + v_ab
            elif x > 0.005:
                for ab in list(w.keys()):
                    if ab.startswith("Right") and ab in MIRROR_ARM_MAP:
                        v_ab = w.pop(ab)
                        w[MIRROR_ARM_MAP[ab]] = w.get(MIRROR_ARM_MAP[ab], 0.0) + v_ab
            # Below chest (waist/skirt): strip arm weights
            if z < chest_z:
                for ab in ARM_BONE_SETS:
                    val_a = w.pop(ab, 0.0)
                    if val_a > 0.0:
                        tb = "Hips" if z < spine_z else "Spine"
                        w[tb] = w.get(tb, 0.0) + val_a
            else:
                # Unified spatial torso-shoulder-arm blend across disconnected torso/vest/sleeve shells
                # so sleeve inner caps never separate from the torso shoulder socket when arms bend!
                arm_z = lm["arm_z"]
                sx = lm["shoulder_x"]
                ex = lm["elbow_x"]
                wx = lm["wrist_x"]
                upper_chest_z = lm["upper_chest_z"]
                ax = abs(x)
                side = "Left" if x >= 0.0 else "Right"

                if z < arm_z - 0.075 * H or ax < 0.05 * H:
                    for ab in (f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"):
                        val_a = w.pop(ab, 0.0)
                        if val_a > 0.0:
                            tb = up_chest_b if z >= upper_chest_z else (chest_b if z >= spine_z else "Spine")
                            w[tb] = w.get(tb, 0.0) + val_a
                elif ax <= sx + 0.08 * H:
                    z_arm = _smoothstep((z - (arm_z - 0.075 * H)) / max(0.060 * H, 1e-4))
                    # Smoothly ramp arm weight all the way to 1.0 by ax = sx + 0.08*H so zero cliff occurs!
                    eff_z_arm = z_arm + (1.0 - z_arm) * _smoothstep((ax - (sx + 0.012 * H)) / max(0.068 * H, 1e-4))
                    t_arm_x = _smoothstep((ax - (sx - 0.015 * H)) / max(0.095 * H, 1e-4))
                    w_arm = t_arm_x * eff_z_arm
                    t_sh_x = _smoothstep((ax - 0.05 * H) / max(0.055 * H, 1e-4)) * (
                        1.0 - _smoothstep((ax - (sx + 0.04 * H)) / max(0.040 * H, 1e-4))
                    )
                    w_sh = 0.48 * t_sh_x * (0.35 + 0.65 * eff_z_arm) * (1.0 - w_arm)
                    w_torso = max(0.0, 1.0 - w_arm - w_sh)
                    t_uc = _smoothstep((z - chest_z) / max(upper_chest_z - chest_z, 1e-4))
                    w = {}
                    if w_arm > 1e-4:
                        w[f"{side}UpperArm"] = w_arm
                    if w_sh > 1e-4 and f"{side}Shoulder" in valid_set:
                        w[f"{side}Shoulder"] = w_sh
                    else:
                        w_torso += w_sh
                    if w_torso > 1e-4:
                        w[up_chest_b] = w.get(up_chest_b, 0.0) + w_torso * t_uc
                        w[chest_b] = w.get(chest_b, 0.0) + w_torso * (1.0 - t_uc)
                else:
                    # Outer sleeve / cuff: clean 2-bone blend along arm axis
                    if ax <= ex - 0.045 * H:
                        w = {f"{side}UpperArm": 1.0}
                    elif ax < ex + 0.045 * H:
                        t_el = _smoothstep((ax - (ex - 0.045 * H)) / max(0.090 * H, 1e-4))
                        w = {f"{side}UpperArm": 1.0 - t_el, f"{side}LowerArm": t_el}
                    elif ax <= wx - 0.035 * H:
                        w = {f"{side}LowerArm": 1.0}
                    else:
                        t_wr = _smoothstep((ax - (wx - 0.035 * H)) / max(0.070 * H, 1e-4))
                        w = {f"{side}LowerArm": 1.0 - t_wr, f"{side}Hand": t_wr}

        elif slot == "bottom":
            # Strip arm, finger, head, neck, chest/upperchest weights
            for b in (ARM_BONE_SETS | {"Head", "Neck", "Chest", "UpperChest"}):
                val = w.pop(b, 0.0)
                if val > 0.0:
                    tb = "Spine" if z >= spine_z else "Hips"
                    w[tb] = w.get(tb, 0.0) + val
            # Strict L/R leg isolation (0.00mm cross-leg bleed)
            if x < -leg_margin:
                for lb in LEFT_LEG_BONES:
                    val = w.pop(lb, 0.0)
                    if val > 0.0:
                        if z < crotch_z - 0.01 * H:
                            rb = MIRROR_LEG_MAP[lb]
                            w[rb] = w.get(rb, 0.0) + val
                        else:
                            w["Hips"] = w.get("Hips", 0.0) + val
            elif x > leg_margin:
                for rb in RIGHT_LEG_BONES:
                    val = w.pop(rb, 0.0)
                    if val > 0.0:
                        if z < crotch_z - 0.01 * H:
                            lb = MIRROR_LEG_MAP[rb]
                            w[lb] = w.get(lb, 0.0) + val
                        else:
                            w["Hips"] = w.get("Hips", 0.0) + val
            else:
                if z < crotch_z - 0.015 * H:
                    if x < 0.0:
                        for lb in LEFT_LEG_BONES:
                            val = w.pop(lb, 0.0)
                            if val > 0.0:
                                w[MIRROR_LEG_MAP[lb]] = w.get(MIRROR_LEG_MAP[lb], 0.0) + val
                    else:
                        for rb in RIGHT_LEG_BONES:
                            val = w.pop(rb, 0.0)
                            if val > 0.0:
                                w[MIRROR_LEG_MAP[rb]] = w.get(MIRROR_LEG_MAP[rb], 0.0) + val
                else:
                    for lb in LEFT_LEG_BONES:
                        rb = MIRROR_LEG_MAP[lb]
                        lv = w.pop(lb, 0.0)
                        rv = w.pop(rb, 0.0)
                        avg = 0.5 * (lv + rv)
                        if avg > 1e-6:
                            w[lb] = avg
                            w[rb] = avg
            # Smoothly blend from below hip crease up across pelvis so hip edges never spike in 90-deg Squat or Run Stride
            hip_joint_z = lm.get("hip_joint_z", crotch_z + 0.025 * H)
            hip_fade_z0 = min(crotch_z, hip_joint_z - 0.045 * H)
            hip_fade_span = 0.115 * H
            if z > hip_fade_z0:
                keep_leg_z = 1.0 - _smoothstep((z - hip_fade_z0) / max(hip_fade_span, 1e-4))
                for b in list(LEG_BONE_SETS):
                    if b in w:
                        keep = w[b] * keep_leg_z
                        removed = w[b] - keep
                        if keep < 1e-5:
                            w.pop(b, None)
                        else:
                            w[b] = keep
                        w["Hips"] = w.get("Hips", 0.0) + removed

        weights_list.append(w)

    _write_vertex_weights(mesh_obj, arm_obj, weights_list)


def transfer_and_rig_slot(
    ref_body: bpy.types.Object,
    arm_obj: bpy.types.Object,
    target_mesh: bpy.types.Object,
    slot: str,
    lm: dict,
    smooth_iters: int,
):
    ensure_object_mode()
    if slot == "hair":
        _write_vertex_weights(target_mesh, arm_obj, [{"Head": 1.0} for _ in target_mesh.data.vertices])
        return
    if slot == "shoes":
        assign_shoes_slot_weights(target_mesh, arm_obj, lm)
        return
    if slot == "hands":
        assign_hands_slot_weights(target_mesh, arm_obj, lm)
        return
    if slot == "accessory":
        assign_accessory_slot_weights(target_mesh, arm_obj, lm)
        return

    # top / bottom: transfer from reference body, smooth, and lock slot bone mask
    target_mesh.vertex_groups.clear()
    for vg in ref_body.vertex_groups:
        target_mesh.vertex_groups.new(name=vg.name)

    select_only(target_mesh)
    mod = target_mesh.modifiers.new(name="ClothesWeightTransfer", type="DATA_TRANSFER")
    mod.object = ref_body
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0
    bpy.ops.object.modifier_apply(modifier=mod.name)

    enforce_slot_bone_mask(target_mesh, arm_obj, slot, lm)

    if smooth_iters > 0:
        select_only(target_mesh)
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        try:
            bpy.ops.object.vertex_group_smooth(
                group_select_mode="ALL",
                factor=0.55,
                repeat=smooth_iters,
                expand=0.0,
            )
        except Exception as exc:
            print(f"[04e_rig_clothes] Warning: smooth failed ({exc})")
        bpy.ops.object.mode_set(mode="OBJECT")

    enforce_slot_bone_mask(target_mesh, arm_obj, slot, lm)


def build_standalone_root_armature(lod0: bpy.types.Object) -> bpy.types.Object:
    pts = [lod0.matrix_world @ v.co for v in lod0.data.vertices]
    zmin = min((p.z for p in pts), default=0.0)
    zmax = max((p.z for p in pts), default=0.5)
    H = max(zmax - zmin, 0.2)

    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    root = arm_data.edit_bones.new("Root")
    root.head = Vector((0.0, 0.0, zmin))
    root.tail = Vector((0.0, 0.0, zmin + max(0.15, min(H * 0.5, 0.5))))
    root.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def main():
    t0 = time.perf_counter()
    args = parse_args()
    lods = get_lod_meshes()
    clean_existing_rig(lods)

    ref_body = None
    resolved_slot = args.slot
    lm = None
    if args.ref_rig:
        arm_obj, ref_body = load_reference_rig(os.path.abspath(args.ref_rig))
        rig_mode = "shared_humanoid_transfer"
        lm = extract_armature_landmarks(arm_obj)
        resolved_slot = resolve_slot(args.slot, lods[0], lm)
    else:
        arm_obj = build_standalone_root_armature(lods[0])
        rig_mode = "standalone_rigid"
        if resolved_slot == "auto":
            resolved_slot = "accessory"

    bpy.context.scene["forge3d_modular_slot"] = resolved_slot

    lod_stats = {}
    for lod in lods:
        if ref_body is not None and lm is not None:
            transfer_and_rig_slot(ref_body, arm_obj, lod, resolved_slot, lm, smooth_iters=args.smooth_iters)
        else:
            vg = lod.vertex_groups.new(name="Root")
            vg.add(list(range(len(lod.data.vertices))), 1.0, "REPLACE")
        stats = clean_cap_normalize_weights(lod, arm_obj, max_influences=4, clean_threshold=0.01)
        parent_mesh_to_armature(lod, arm_obj)
        lod_stats[lod.name] = stats

    if ref_body is not None and ref_body.name in bpy.data.objects:
        bpy.data.objects.remove(ref_body, do_unlink=True)

    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    report = {
        "stage": "04e_rig_clothes",
        "out_blend": out_blend,
        "rig_mode": rig_mode,
        "slot": resolved_slot,
        "ref_rig": os.path.abspath(args.ref_rig) if args.ref_rig else None,
        "bone_count": len(arm_obj.data.bones),
        "bone_names": [b.name for b in arm_obj.data.bones],
        "lods": lod_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if args.report:
        rep_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(rep_path), exist_ok=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(
        f"[04e_rig_clothes] OK in {report['elapsed_sec']}s | mode={rig_mode} slot={resolved_slot} | "
        f"bones={report['bone_count']} | LOD0 unwt={lod_stats['Mesh_LOD0']['unweighted_verts']}"
    )


if __name__ == "__main__":
    main()
