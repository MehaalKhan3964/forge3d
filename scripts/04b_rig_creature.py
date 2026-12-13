"""
Stage 4b (Creature / Arbitrary Non-Humanoid Auto-Rigger):
Primary backend: VAST-AI-Research/SkinTokens (TokenRig, May 2026, MIT) running locally on RTX 5060 Ti 16 GB.
Fallback backend: Built-in Blender PCA Spine + Multi-Limb Auto-Skeleton + 10x Voxel-Proxy Weight Transfer.

Per SOTA_RESEARCH.md:
- Never passes --use_skeleton on creatures (SkinTokens Issue #12).
- Fixes SkinTokens exported bone tails in Blender 5.2 (Issue #8).
- Strips glTF_not_exported nodes, trims excess bones if > max_bones (merging weights into parent),
  enforces <= 4 influences/vert, 0 unweighted verts, exact 1.0 normalization, and transfers weights
  cleanly to Mesh_LOD0, Mesh_LOD1, Mesh_LOD2.

Usage:
    blender -b <stage3_blend> -P 04b_rig_creature.py -- <out_blend> \
        [--budgets <budgets.json>] [--report <stage4.json>] \
        [--backend auto|skintokens|blender] [--max-bones 55]
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import statistics
from typing import Dict, List, Optional, Tuple

import bpy
import bmesh
from mathutils import Vector


PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(PIPELINE_ROOT, ".venv_rigger", "Scripts", "python.exe")
SKINTOKENS_DIR = os.path.join(PIPELINE_ROOT, "tools", "SkinTokens")
SKINTOKENS_CKPT = os.path.join(
    SKINTOKENS_DIR, "experiments", "articulation_xl_quantization_256_token_4", "grpo_1400.ckpt"
)
SKINTOKENS_VAE = os.path.join(
    SKINTOKENS_DIR, "experiments", "skin_vae_2_10_32768", "last.ckpt"
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Stage 4b Creature Auto-Rigger (SkinTokens MIT + Blender Fallback)")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--budgets", default=None, help="Path to budgets.json")
    p.add_argument("--report", default=None, help="Output stage4.json report path")
    p.add_argument("--backend", choices=["auto", "skintokens", "blender"], default="auto", help="Rigging backend")
    p.add_argument("--max-bones", type=int, default=None, help="Override max bone count")
    p.add_argument("--smooth-iters", type=int, default=3, help="Weight smoothing iterations (fallback backend)")
    p.add_argument("--input-glb", default=None, help="Optional: import a .glb directly for standalone testing")
    args, _unknown = p.parse_known_args(argv)
    return args


def load_creature_budgets(path: Optional[str]) -> dict:
    defaults = {"max_bones": 35, "max_weights": 4}
    if not path or not os.path.isfile(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        qa = data.get("qa", data.get("qa_thresholds", {}))
        if isinstance(qa, dict):
            defaults["max_weights"] = int(qa.get("max_weights", 4))
        prof = data.get("profiles", data).get("creature", {})
        if isinstance(prof, dict):
            caps = [int(prof[k]) for k in ("max_bones", "stylized_max_bones") if k in prof]
            if caps:
                defaults["max_bones"] = min(caps)
    except Exception as e:
        print(f"[04b_rig_creature] Warning: could not parse budgets.json: {e}")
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
    skip = {"Source_High", "Bake_Cage", "Clean_Manifold", "Voxel_Proxy"}
    cands = [o for o in bpy.data.objects if o.type == "MESH" and o.name not in skip and not o.name.endswith("_COL")]
    if not cands:
        raise RuntimeError("No target Mesh_LOD0..2 found in scene.")
    cands.sort(key=lambda o: len(o.data.polygons), reverse=True)
    return [cands[0]]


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
    for obj in list(bpy.data.objects):
        if obj.type == "ARMATURE" or obj.name.startswith("Voxel_Proxy") or obj.name == "glTF_not_exported":
            bpy.data.objects.remove(obj, do_unlink=True)


def world_bbox(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not pts:
        return Vector((0, 0, 0)), Vector((0, 0, 1))
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
    )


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
    vg_by_name = {bn: (mesh_obj.vertex_groups.get(bn) or mesh_obj.vertex_groups.new(name=bn)) for bn in bone_names}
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


def transfer_weights(src_mesh: bpy.types.Object, dst_mesh: bpy.types.Object, arm_obj: bpy.types.Object, max_inf: int):
    dst_mesh.vertex_groups.clear()
    for b in arm_obj.data.bones:
        if b.use_deform:
            dst_mesh.vertex_groups.new(name=b.name)
    select_only(dst_mesh)
    mod = dst_mesh.modifiers.new(name="CreatureWeightTransfer", type="DATA_TRANSFER")
    mod.object = src_mesh
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0
    bpy.ops.object.modifier_apply(modifier=mod.name)
    normalize_weights_4bone(dst_mesh, arm_obj, max_inf=max_inf, clean_thresh=0.01)


# ---------------------------------------------------------------------------
# Backend A: SkinTokens (TokenRig, MIT) Local AI Creature Rigger
# ---------------------------------------------------------------------------

def skintokens_is_ready() -> bool:
    return (
        os.path.isfile(VENV_PYTHON)
        and os.path.isfile(os.path.join(SKINTOKENS_DIR, "demo.py"))
        and os.path.isfile(SKINTOKENS_CKPT)
        and os.path.isfile(SKINTOKENS_VAE)
    )


def fix_skintokens_bone_tails(arm_obj: bpy.types.Object, scale_ref: float):
    """
    Fixes SkinTokens GitHub Issue #8 (inconsistent exported bone tails in make_asset()):
    - Single child: tail = child.head
    - Multiple children: tail = average of child heads (if non-degenerate)
    - Leaf bone: tail = head + parent_dir * clamp(parent_len * 0.45, 0.025*scale_ref, 0.12*scale_ref)
    """
    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    min_len = max(0.02, 0.025 * scale_ref)
    max_leaf = max(0.05, 0.12 * scale_ref)

    # First pass: non-leaf bones point cleanly to their child(ren)
    for b in eb:
        b.use_deform = True
        b.use_connect = False
        children = list(b.children)
        if len(children) == 1:
            vec = children[0].head - b.head
            if vec.length > 1e-4:
                b.tail = children[0].head.copy()
        elif len(children) > 1:
            avg = sum((c.head for c in children), Vector()) / len(children)
            vec = avg - b.head
            if vec.length > min_len * 0.5:
                b.tail = avg
            else:
                b.tail = b.head + Vector((0.0, 0.0, min_len))

    # Second pass: leaf bones extend cleanly along parent direction
    for b in eb:
        if len(b.children) == 0:
            if b.parent is not None:
                pvec = b.head - b.parent.head
                if pvec.length > 1e-4:
                    plen = pvec.length
                    b.tail = b.head + pvec.normalized() * max(min_len, min(plen * 0.45, max_leaf))
                else:
                    b.tail = b.head + Vector((0.0, 0.0, min_len))
            else:
                if (b.tail - b.head).length < min_len:
                    b.tail = b.head + Vector((0.0, 0.0, min_len))
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, min_len))

    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
    bpy.ops.object.mode_set(mode="OBJECT")


def trim_excess_bones_to_budget(arm_obj: bpy.types.Object, src_mesh: bpy.types.Object, max_bones: int):
    """If AI predicted > max_bones, merge shortest leaf bones into their parents until <= max_bones."""
    if len(arm_obj.data.bones) <= max_bones:
        return
    print(f"[04b_rig_creature] Trimming {len(arm_obj.data.bones)} bones -> <= {max_bones} mobile cap...")

    # Pre-read mesh weights before editing armature
    src_mesh.modifiers.clear()
    idx_to_name = {vg.index: vg.name for vg in src_mesh.vertex_groups}
    vert_weights: List[Dict[str, float]] = []
    for v in src_mesh.data.vertices:
        d = {}
        for g in v.groups:
            bn = idx_to_name.get(g.group)
            if bn and g.weight > 1e-6:
                d[bn] = float(g.weight)
        vert_weights.append(d)

    merged_into: Dict[str, str] = {}
    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones

    while len(eb) > max_bones:
        # Pick deepest, shortest leaf bone with a parent
        leaves = [b for b in eb if len(b.children) == 0 and b.parent is not None]
        if not leaves:
            break
        def depth_of(b):
            d = 0; c = b
            while c.parent:
                d += 1; c = c.parent
            return d
        leaves.sort(key=lambda b: (-depth_of(b), b.length))
        victim = leaves[0]
        merged_into[victim.name] = victim.parent.name
        eb.remove(victim)

    bpy.ops.object.mode_set(mode="OBJECT")

    # Resolve transitive merge chains
    def resolve(bn: str) -> str:
        seen = set()
        while bn in merged_into and bn not in seen:
            seen.add(bn)
            bn = merged_into[bn]
        return bn

    kept = [b.name for b in arm_obj.data.bones]
    kept_set = set(kept)
    buckets: Dict[str, Dict[int, float]] = {bn: {} for bn in kept}
    for vi, d in enumerate(vert_weights):
        for bn, w in d.items():
            t = resolve(bn)
            if t in kept_set:
                buckets[t][vi] = buckets[t].get(vi, 0.0) + w

    src_mesh.vertex_groups.clear()
    for bn in kept:
        vg = src_mesh.vertex_groups.new(name=bn)
        for vi, w in buckets[bn].items():
            vg.add([vi], min(1.0, w), "REPLACE")


def run_skintokens_backend(
    lods: List[bpy.types.Object], max_bones: int, max_inf: int, smooth_iters: int = 3
) -> Tuple[bpy.types.Object, str]:
    lod0 = lods[0]
    tmp_dir = tempfile.mkdtemp(prefix="forge3d_skintokens_")
    in_glb = os.path.join(tmp_dir, "creature_in.glb")
    out_glb = os.path.join(tmp_dir, "creature_out.glb")

    try:
        # Export Mesh_LOD0 cleanly as GLB for SkinTokens
        select_only(lod0)
        bpy.ops.export_scene.gltf(
            filepath=in_glb,
            use_selection=True,
            export_format="GLB",
            export_materials="NONE",
        )

        # Run SkinTokens CLI (--use_transfer --use_postprocess; NEVER --use_skeleton per Issue #12!)
        cmd = [
            VENV_PYTHON,
            os.path.join(SKINTOKENS_DIR, "demo.py"),
            "--input", in_glb,
            "--output", out_glb,
            "--use_transfer",
            "--use_postprocess",
        ]
        print(f"[04b_rig_creature] Running SkinTokens (TokenRig MIT) on RTX 5060 Ti: {' '.join(cmd)}")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        res = subprocess.run(
            cmd,
            cwd=SKINTOKENS_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode != 0 or not os.path.isfile(out_glb):
            raise RuntimeError(
                f"SkinTokens failed (code={res.returncode}):\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
            )

        # Import rigged GLB from SkinTokens
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=out_glb)
        imported = [o for o in bpy.data.objects if o not in before]

        # Strip glTF_not_exported collection / custom bone-shape meshes (e.g. 42-vert Icosphere!)
        not_exported_objs = set()
        for col in list(bpy.data.collections):
            if col.name.startswith("glTF_not_exported"):
                for o in col.all_objects:
                    not_exported_objs.add(o)
        for obj in list(imported):
            if obj in not_exported_objs or obj.name.startswith("glTF_not_exported") or obj.name.startswith("Icosphere"):
                bpy.data.objects.remove(obj, do_unlink=True)
                imported.remove(obj)

        arm_objs = [o for o in imported if o.type == "ARMATURE"]
        mesh_objs = [o for o in imported if o.type == "MESH" and len(o.vertex_groups) > 0]
        if not mesh_objs:
            mesh_objs = [o for o in imported if o.type == "MESH"]
        mesh_objs.sort(key=lambda o: len(o.data.vertices), reverse=True)
        if not arm_objs or not mesh_objs:
            raise RuntimeError("SkinTokens output GLB did not contain Armature + skinned Mesh.")

        arm_obj = arm_objs[0]
        arm_obj.name = "Armature"
        if len(mesh_objs) > 1:
            deselect_all()
            for mo in mesh_objs:
                mo.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            bpy.ops.object.join()
            src_mesh = mesh_objs[0]
        else:
            src_mesh = mesh_objs[0]
        src_mesh.name = "SkinTokens_SrcMesh"

        # Ensure arm_obj and src_mesh are directly in scene collection, visible, and unparented from any glTF wrapper Empty
        for obj in (arm_obj, src_mesh):
            if obj.name not in bpy.context.scene.collection.objects:
                bpy.context.scene.collection.objects.link(obj)
            obj.hide_viewport = False
            obj.hide_set(False)
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw

        src_mesh.modifiers.clear()
        for obj in (arm_obj, src_mesh):
            select_only(obj)
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # Align imported Armature + SrcMesh TOGETHER to exact Mesh_LOD0 world bbox
        lod_min, lod_max = world_bbox(lod0)
        src_min, src_max = world_bbox(src_mesh)
        lod_diag = max((lod_max - lod_min).length, 1e-4)
        src_diag = max((src_max - src_min).length, 1e-4)
        s_ratio = lod_diag / src_diag
        lod_c = 0.5 * (lod_min + lod_max)
        src_c = 0.5 * (src_min + src_max)

        # Apply identical scale & translation to BOTH arm_obj and src_mesh so they stay 100% co-registered
        for obj in (arm_obj, src_mesh):
            select_only(obj)
            obj.scale = (s_ratio, s_ratio, s_ratio)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        src_min2, src_max2 = world_bbox(src_mesh)
        src_c2 = 0.5 * (src_min2 + src_max2)
        shift = Vector((lod_c.x - src_c2.x, lod_c.y - src_c2.y, lod_min.z - src_min2.z))
        for obj in (arm_obj, src_mesh):
            select_only(obj)
            obj.location = shift
            bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

        arm_obj.location = (0.0, 0.0, 0.0)
        arm_obj.rotation_euler = (0.0, 0.0, 0.0)
        arm_obj.scale = (1.0, 1.0, 1.0)
        arm_obj.show_in_front = True

        # Fix SkinTokens Issue #8 bone tails & enforce mobile bone budget (<= 35)
        fix_skintokens_bone_tails(arm_obj, scale_ref=max(lod_max.z - lod_min.z, 0.5))
        trim_excess_bones_to_budget(arm_obj, src_mesh, max_bones=max_bones)

        # Verify SkinTokens weights exist on src_mesh before transfer
        src_weighted = sum(1 for v in src_mesh.data.vertices if any(g.weight > 1e-4 for g in v.groups))
        print(f"[04b_rig_creature] SkinTokens SrcMesh: {len(src_mesh.data.vertices)} verts ({src_weighted} weighted), {len(arm_obj.data.bones)} bones")

        # Transfer clean <= 4-bone weights to Mesh_LOD0, Mesh_LOD1, Mesh_LOD2 + joint smoothing
        # (respects --smooth-iters so forge3d.ps1 retry can increase smoothing smoothly!)
        sk_smooth = max(8, smooth_iters * 2)
        for lod in lods:
            transfer_weights(src_mesh, lod, arm_obj, max_inf=max_inf)
            select_only(lod)
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
            try:
                bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=sk_smooth)
            except Exception:
                pass
            bpy.ops.object.mode_set(mode="OBJECT")
            normalize_weights_4bone(lod, arm_obj, max_inf=max_inf, clean_thresh=0.01)
            parent_mesh_to_armature(lod, arm_obj)

        # Clean up temporary imported objects
        for obj in imported:
            if obj != arm_obj and obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)

        return arm_obj, "skintokens_tokenrig_mit"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Backend B: Built-in Blender Procedural Creature Auto-Rigger (Fallback)
# ---------------------------------------------------------------------------

def run_blender_creature_fallback(
    lods: List[bpy.types.Object], max_inf: int, smooth_iters: int = 3
) -> Tuple[bpy.types.Object, str]:
    """
    Zero-dependency Blender procedural creature skeleton:
    - Detects whether creature is quadruped/elongated (depth Y > 1.15 * height Z) or upright.
    - Places a clean spine chain (Pelvis -> Spine_01 -> Chest -> Neck -> Head + Tail if rear extends)
      and detects lower-body limb clusters (2 or 4 legs) automatically.
    - Binds via 10x watertight Voxel_Proxy Bone Heat (with Envelope fallback), smooths, transfers
      to LOD0/1/2, enforces <= 4 weights/vert and exact 1.0 normalization.
    """
    lod0 = lods[0]
    bmin, bmax = world_bbox(lod0)
    sx = max(bmax.x - bmin.x, 1e-4)
    sy = max(bmax.y - bmin.y, 1e-4)
    sz = max(bmax.z - bmin.z, 1e-4)
    pts = [lod0.matrix_world @ v.co for v in lod0.data.vertices]
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)

    # Robust quadruped detection: elongated along Y relative to X (catches tall-necked quadrupeds like giraffes!)
    is_quadruped = (sy > sx * 1.25) or (sy > sz * 1.05)
    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    arm_obj.show_in_front = True

    select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def mk_bone(name, head, tail, parent=None, connect=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, 0.05))
        b.use_deform = True
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    if is_quadruped:
        # Data-driven quadruped placement (works for dogs/hounds AND tall-necked giraffes/horses!)
        # 1. Locate torso Z by finding the widest X slice in [0.25*sz, 0.80*sz]
        best_w = -1.0
        torso_z = bmin.z + 0.55 * sz
        for i in range(5, 17):
            zf = bmin.z + (i / 20.0) * sz
            sl = [p for p in pts if abs(p.z - zf) <= 0.04 * sz]
            if len(sl) >= 8:
                w = max(p.x for p in sl) - min(p.x for p in sl)
                if w > best_w:
                    best_w = w
                    torso_z = zf

        torso_pts = [p for p in pts if abs(p.z - torso_z) <= 0.14 * sz]
        if not torso_pts:
            torso_pts = pts
        torso_ys = sorted(p.y for p in torso_pts)
        # Facing -Y: smaller Y = front (chest/head), larger Y = rear (pelvis/tail)
        y_chest = torso_ys[int(0.18 * (len(torso_ys) - 1))]
        y_rear = torso_ys[int(0.80 * (len(torso_ys) - 1))]
        if abs(y_rear - y_chest) < 0.12 * sy:
            y_chest = cy - 0.18 * sy
            y_rear = cy + 0.18 * sy
        y_mid = 0.5 * (y_chest + y_rear)

        spine_z = statistics.median([p.z for p in torso_pts])
        mk_bone("Pelvis", (cx, y_rear, spine_z), (cx, y_mid, spine_z))
        mk_bone("Spine", (cx, y_mid, spine_z), (cx, y_chest, spine_z), "Pelvis", True)

        # 2. Trace Neck -> Head along ACTUAL upper-front slices (p.y < y_mid so tail NEVER pulls neck backward!)
        upper_pts = [p for p in pts if p.z > spine_z + 0.06 * sz and p.y < y_mid]
        if upper_pts and (bmax.z - spine_z) > 0.20 * sz:
            z_span_up = bmax.z - spine_z
            n_neck = 2 if z_span_up > 0.35 * sz else 1
            prev_b = "Spine"
            prev_pt = Vector((cx, y_chest, spine_z))
            for k in range(1, n_neck + 1):
                zt = spine_z + (k / (n_neck + 1.0)) * z_span_up * 0.88
                sl = [p for p in upper_pts if abs(p.z - zt) <= 0.06 * sz]
                yt = statistics.median([p.y for p in sl]) if sl else (y_chest - 0.15 * sy * k / n_neck)
                yt = min(yt, prev_pt.y)  # Neck always progresses forward (-Y), never zig-zagging back!
                cur_pt = Vector((cx, yt, zt))
                bname = "Neck" if k == 1 else f"Neck_{k:02d}"
                mk_bone(bname, prev_pt, cur_pt, prev_b, True)
                prev_b = bname
                prev_pt = cur_pt
            head_pts = [p for p in upper_pts if p.z >= bmax.z - 0.14 * sz]
            head_y_tip = min((p.y for p in head_pts), default=bmin.y + 0.04 * sy)
            head_z_tip = statistics.median([p.z for p in head_pts]) if head_pts else (bmax.z - 0.06 * sz)
            mk_bone("Head", prev_pt, (cx, min(prev_pt.y - 0.04, head_y_tip + 0.03 * sy), head_z_tip), prev_b, True)
        else:
            mk_bone("Neck", (cx, y_chest, spine_z), (cx, bmin.y + 0.18 * sy, spine_z + 0.08 * sz), "Spine", True)
            mk_bone("Head", (cx, bmin.y + 0.18 * sy, spine_z + 0.08 * sz), (cx, bmin.y + 0.04 * sy, spine_z + 0.12 * sz), "Neck", True)

        # 3. Optional Tail ONLY if rear geometry extends noticeably behind y_rear
        tail_pts = [p for p in pts if p.y > y_rear + 0.05 * sy]
        if len(tail_pts) >= 6:
            tail_y_mid = statistics.median([p.y for p in tail_pts])
            tail_z_mid = statistics.median([p.z for p in tail_pts])
            tail_y_end = max(p.y for p in tail_pts) - 0.02 * sy
            tail_end_pts = [p for p in tail_pts if p.y >= tail_y_end - 0.06 * sy]
            tail_z_end = statistics.median([p.z for p in tail_end_pts]) if tail_end_pts else tail_z_mid
            mk_bone("Tail_01", (cx, y_rear, spine_z), (cx, tail_y_mid, tail_z_mid), "Pelvis", False)
            mk_bone("Tail_02", (cx, tail_y_mid, tail_z_mid), (cx, max(tail_y_mid + 0.04, tail_y_end), tail_z_end), "Tail_01", True)

        # 4. Data-driven 4-leg placement (measure actual front/back leg columns below torso_z!)
        low_pts = [p for p in pts if p.z < spine_z - 0.12 * sz]
        front_low = [p for p in low_pts if p.y < y_mid]
        back_low = [p for p in low_pts if p.y >= y_mid and p.y <= y_rear + 0.12 * sy]

        def leg_col_params(col_pts, fallback_y):
            if len(col_pts) >= 8:
                ly = statistics.median([p.y for p in col_pts])
                lx = max(0.08 * sx, min(0.38 * sx, statistics.median([abs(p.x - cx) for p in col_pts])))
                fz = min(p.z for p in col_pts) + 0.04 * sz
            else:
                ly = fallback_y
                lx = 0.22 * sx
                fz = bmin.z + 0.05 * sz
            return lx, ly, max(bmin.z + 0.02 * sz, min(fz, spine_z - 0.20 * sz))

        fl_x, fl_y, fl_fz = leg_col_params(front_low, y_chest)
        bl_x, bl_y, bl_fz = leg_col_params(back_low, y_rear)

        for label, lx, ly, fz, parent_b in (
            ("Front", fl_x, fl_y, fl_fz, "Spine"),
            ("Back", bl_x, bl_y, bl_fz, "Pelvis"),
        ):
            hip_z = spine_z - 0.05 * sz
            knee_z = fz + 0.50 * (hip_z - fz)
            for side, sgn in (("Left", 1.0), ("Right", -1.0)):
                px = cx + sgn * lx
                mk_bone(f"{label}{side}UpperLeg", (px, ly, hip_z), (px, ly, knee_z), parent_b, False)
                mk_bone(f"{label}{side}LowerLeg", (px, ly, knee_z), (px, ly, fz), f"{label}{side}UpperLeg", True)
                mk_bone(f"{label}{side}Foot", (px, ly, fz), (px, ly - 0.04 * sy, max(bmin.z + 0.01, fz - 0.03 * sz)), f"{label}{side}LowerLeg", True)
    else:
        # Upright biped/monster creature
        mk_bone("Pelvis", (cx, cy, bmin.z + 0.46 * sz), (cx, cy, bmin.z + 0.60 * sz))
        mk_bone("Spine", (cx, cy, bmin.z + 0.60 * sz), (cx, cy, bmin.z + 0.76 * sz), "Pelvis", True)
        mk_bone("Neck", (cx, cy, bmin.z + 0.76 * sz), (cx, cy, bmin.z + 0.84 * sz), "Spine", True)
        mk_bone("Head", (cx, cy, bmin.z + 0.84 * sz), (cx, cy, bmax.z - 0.03 * sz), "Neck", True)
        arm_z = bmin.z + 0.74 * sz
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            mk_bone(f"{side}UpperArm", (cx + sgn * 0.14 * sx, cy, arm_z), (cx + sgn * 0.30 * sx, cy, arm_z), "Spine", False)
            mk_bone(f"{side}LowerArm", (cx + sgn * 0.30 * sx, cy, arm_z), (cx + sgn * 0.46 * sx, cy, arm_z), f"{side}UpperArm", True)
            mk_bone(f"{side}UpperLeg", (cx + sgn * 0.14 * sx, cy, bmin.z + 0.44 * sz), (cx + sgn * 0.14 * sx, cy, bmin.z + 0.24 * sz), "Pelvis", False)
            mk_bone(f"{side}LowerLeg", (cx + sgn * 0.14 * sx, cy, bmin.z + 0.24 * sz), (cx + sgn * 0.14 * sx, cy, bmin.z + 0.04 * sz), f"{side}UpperLeg", True)

    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
    bpy.ops.object.mode_set(mode="OBJECT")

    # Build 10x watertight Voxel_Proxy & bind via Bone Heat (Envelope fallback)
    proxy = lod0.copy()
    proxy.data = lod0.data.copy()
    proxy.name = "Voxel_Proxy"
    bpy.context.collection.objects.link(proxy)
    proxy.modifiers.clear()
    proxy.vertex_groups.clear()
    select_only(proxy)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mod = proxy.modifiers.new(name="VoxelRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = max(0.005, max(sx, sy, sz) * 0.008)
    bpy.ops.object.modifier_apply(modifier=mod.name)

    for obj in (arm_obj, proxy):
        select_only(obj)
        obj.scale = (10.0, 10.0, 10.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    deselect_all()
    proxy.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception:
        pass

    weighted = sum(1 for v in proxy.data.vertices if any(g.weight > 1e-4 for g in v.groups))
    if weighted < 0.70 * max(len(proxy.data.vertices), 1):
        select_only(proxy)
        proxy.parent = None
        proxy.modifiers.clear()
        proxy.vertex_groups.clear()
        deselect_all()
        proxy.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")

    select_only(proxy)
    proxy.parent = None
    proxy.modifiers.clear()
    for obj in (arm_obj, proxy):
        select_only(obj)
        obj.scale = (0.1, 0.1, 0.1)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.scale = (1.0, 1.0, 1.0)

    # Smooth on proxy
    select_only(proxy)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    try:
        bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=max(9, smooth_iters * 3))
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")

    for lod in lods:
        transfer_weights(proxy, lod, arm_obj, max_inf=max_inf)
        # Smooth weights on the actual LOD topology, then re-enforce 4-bone cap & exact 1.0 normalize
        select_only(lod)
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        try:
            bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=max(4, smooth_iters + 1))
        except Exception:
            pass
        bpy.ops.object.mode_set(mode="OBJECT")
        normalize_weights_4bone(lod, arm_obj, max_inf=max_inf, clean_thresh=0.01)
        parent_mesh_to_armature(lod, arm_obj)

    bpy.data.objects.remove(proxy, do_unlink=True)
    return arm_obj, "blender_creature_procedural_fallback"


def main():
    args = parse_args()
    budgets = load_creature_budgets(args.budgets)
    max_bones = args.max_bones if args.max_bones is not None else budgets["max_bones"]
    max_inf = int(budgets["max_weights"])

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

    lods = get_lod_meshes()
    clean_existing_rig(lods)
    for lod in lods:
        select_only(lod)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    arm_obj = None
    rig_method = ""

    use_ai = (args.backend == "skintokens") or (args.backend == "auto" and skintokens_is_ready())
    if use_ai:
        if not skintokens_is_ready():
            raise RuntimeError(
                "SkinTokens not installed. Run setup_ai_rigger.ps1 first!"
            )
        try:
            arm_obj, rig_method = run_skintokens_backend(lods, max_bones=max_bones, max_inf=max_inf, smooth_iters=args.smooth_iters)
        except Exception as e:
            if args.backend == "skintokens":
                raise
            print(f"[04b_rig_creature] Warning: SkinTokens failed ({e}); falling back to Blender procedural rigger.")
            clean_existing_rig(lods)
            arm_obj, rig_method = run_blender_creature_fallback(lods, max_inf=max_inf, smooth_iters=args.smooth_iters)
    else:
        if args.backend == "auto":
            print("[04b_rig_creature] Info: SkinTokens not yet installed (run setup_ai_rigger.ps1 for AI creature rigging); using Blender procedural fallback.")
        arm_obj, rig_method = run_blender_creature_fallback(lods, max_inf=max_inf, smooth_iters=args.smooth_iters)

    bone_names = [b.name for b in arm_obj.data.bones]
    valid_bones = set(bone_names)
    lod_stats = {}
    overall_max_w = 0
    overall_unwt = 0
    overall_err = 0.0
    for lod in lods:
        st = audit_mesh_weights(lod, valid_bones)
        lod_stats[lod.name] = st
        overall_max_w = max(overall_max_w, st["max_weights_per_vert"])
        overall_unwt += st["unweighted_verts"]
        overall_err = max(overall_err, st["weight_sum_max_err"])
        print(f"[04b_rig_creature] {lod.name}: verts={st['verts']}, max_w={st['max_weights_per_vert']}, unwt={st['unweighted_verts']}")

    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[04b_rig_creature] Saved rigged creature blend ({rig_method}, {len(bone_names)} bones) -> {out_blend}")

    report = {
        "status": "ok" if (overall_unwt == 0 and overall_max_w <= max_inf and len(bone_names) <= max_bones) else "error",
        "asset_type": "creature",
        "rig_method": rig_method,
        "bone_count": len(bone_names),
        "bone_names": bone_names,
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
        print(f"[04b_rig_creature] Wrote report -> {rep_path}")

    if report["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
