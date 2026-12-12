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

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Stage 4e Modular Clothes Auto-Rigger")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--ref-rig", default="", help="Reference character stage4_rigged.blend to share bones & weights")
    p.add_argument("--budgets", default=None, help="Path to config/budgets.json")
    p.add_argument("--report", default=None, help="Output JSON report path")
    p.add_argument("--smooth-iters", type=int, default=5, help="Post-transfer weight smooth iterations")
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
    for name in ("Mesh_LOD0", "Mesh_LOD1", "Mesh_LOD2"):
        o = bpy.data.objects.get(name)
        if o and o.type == "MESH":
            lods.append(o)
    if not lods:
        raise RuntimeError("No Mesh_LOD0..2 objects found in blend file.")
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


ARM_BONE_SETS = {
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
}
LEG_BONE_SETS = {
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
    "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes",
}


def strip_anatomical_limb_bleed(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object):
    """Redirect arm/leg/head bleed into nearest valid torso bone for sleeveless/waist-high/headless garments."""
    bones = arm_obj.data.bones
    if "Hips" not in bones:
        return
    arm_pts = [arm_obj.matrix_world @ b.head_local for b in bones] + [arm_obj.matrix_world @ b.tail_local for b in bones]
    arm_H = max((p.z for p in arm_pts), default=1.6) - min((p.z for p in arm_pts), default=0.0)
    arm_H = max(arm_H, 0.4)

    gpts = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    if not gpts:
        return
    gx_abs_max = max(abs(p.x) for p in gpts)
    gz_min = min(p.z for p in gpts)
    gz_max = max(p.z for p in gpts)

    sh_x = 0.16 * arm_H
    if "LeftUpperArm" in bones and "RightUpperArm" in bones:
        lx = abs((arm_obj.matrix_world @ bones["LeftUpperArm"].head_local).x)
        rx = abs((arm_obj.matrix_world @ bones["RightUpperArm"].head_local).x)
        sh_x = max(lx, rx)

    crotch_z = (arm_obj.matrix_world @ bones["Hips"].head_local).z
    if "LeftUpperLeg" in bones:
        crotch_z = min(crotch_z, (arm_obj.matrix_world @ bones["LeftUpperLeg"].head_local).z - 0.05 * arm_H)
    neck_z = (arm_obj.matrix_world @ bones["Neck"].head_local).z if "Neck" in bones else (min((p.z for p in arm_pts)) + 0.80 * arm_H)

    strip_arms = gx_abs_max < (sh_x + 0.08 * arm_H)
    strip_legs = gz_min > crotch_z
    strip_head = gz_max < (neck_z + 0.02 * arm_H)

    if not (strip_arms or strip_legs or strip_head):
        return

    spine_z = (arm_obj.matrix_world @ bones["Spine"].head_local).z if "Spine" in bones else crotch_z + 0.08 * arm_H
    chest_z = (arm_obj.matrix_world @ bones["Chest"].head_local).z if "Chest" in bones else spine_z + 0.08 * arm_H
    up_chest_b = "UpperChest" if "UpperChest" in bones else ("Chest" if "Chest" in bones else "Spine")
    chest_b = "Chest" if "Chest" in bones else "Spine"
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    vg_by_name = {bn: (mesh_obj.vertex_groups.get(bn) or mesh_obj.vertex_groups.new(name=bn)) for bn in [b.name for b in bones if b.use_deform]}

    updates: Dict[str, List[tuple]] = {bn: [] for bn in vg_by_name}
    removals: Dict[str, List[int]] = {bn: [] for bn in vg_by_name}

    for vi, v in enumerate(mesh_obj.data.vertices):
        z = (mesh_obj.matrix_world @ v.co).z
        w = {idx_to_name[g.group]: float(g.weight) for g in v.groups if g.group in idx_to_name and g.weight > 1e-6}
        changed = False
        if strip_arms:
            target = up_chest_b if z >= chest_z else (chest_b if z >= spine_z else "Spine")
            if target in vg_by_name:
                for ab in list(ARM_BONE_SETS):
                    val = w.pop(ab, 0.0)
                    if val > 0.0:
                        w[target] = w.get(target, 0.0) + val
                        removals[ab].append(vi)
                        changed = True
        if strip_legs and "Hips" in vg_by_name:
            for lb in list(LEG_BONE_SETS):
                val = w.pop(lb, 0.0)
                if val > 0.0:
                    w["Hips"] = w.get("Hips", 0.0) + val
                    removals[lb].append(vi)
                    changed = True
        if strip_head and "Head" in w:
            target = "Neck" if "Neck" in vg_by_name else up_chest_b
            val = w.pop("Head", 0.0)
            if val > 0.0 and target in vg_by_name:
                w[target] = w.get(target, 0.0) + val
                removals["Head"].append(vi)
                changed = True
        if changed:
            for bn, val in w.items():
                if bn in updates:
                    updates[bn].append((vi, val))

    for bn, vis in removals.items():
        if vis and bn in vg_by_name:
            vg_by_name[bn].remove(vis)
    for bn, pairs in updates.items():
        if pairs and bn in vg_by_name:
            vg = vg_by_name[bn]
            for vi, val in pairs:
                vg.add([vi], val, "REPLACE")


def transfer_and_smooth_weights(ref_body: bpy.types.Object, arm_obj: bpy.types.Object, target_mesh: bpy.types.Object, smooth_iters: int):
    ensure_object_mode()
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

    strip_anatomical_limb_bleed(target_mesh, arm_obj)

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

    strip_anatomical_limb_bleed(target_mesh, arm_obj)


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
    if args.ref_rig:
        arm_obj, ref_body = load_reference_rig(os.path.abspath(args.ref_rig))
        rig_mode = "shared_humanoid_transfer"
    else:
        arm_obj = build_standalone_root_armature(lods[0])
        rig_mode = "standalone_rigid"

    lod_stats = {}
    for lod in lods:
        if ref_body is not None:
            transfer_and_smooth_weights(ref_body, arm_obj, lod, smooth_iters=args.smooth_iters)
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
        f"[04e_rig_clothes] OK in {report['elapsed_sec']}s | mode={rig_mode} | "
        f"bones={report['bone_count']} | LOD0 unwt={lod_stats['Mesh_LOD0']['unweighted_verts']}"
    )


if __name__ == "__main__":
    main()
