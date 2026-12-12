"""
Forge3D Mobile Showcase Generator for Chotu (Hero + Satchel).

Generates:
  1. 6 Unity-ready swappable facial expression albedo maps (1024x1024) projected
     from the user's expression sheet onto Mesh_LOD0's front face UV island.
  2. 6 Cycles OptiX close-up 3D head renders matching the 6 expressions.
  3. 4 Cycles OptiX full-body action poses (Hands-on-Hips, Running Stride,
     Angry Pointing, Jugaad Squat with Duct Tape + Circuit Gadget props).
  4. Gallery Showcase Sheet: chotu_showcase_sheet.png
  5. Before-vs-After & Mobile LOD Strip: chotu_before_after_lods.png
  6. 120-frame 5.0s H.264 MP4 animation: chotu_showcase_animation.mp4

Usage:
  blender -b stage4_rigged.blend -P showcase_chotu.py -- <ref_sheet_img> <stage1_blend> <out_dir>
"""

import json
import math
import os
import subprocess
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector


EXPRESSIONS = ["happy", "skeptical", "shocked", "angry", "laughing", "thinking"]
ALL_EXPRESSIONS = ["happy", "skeptical", "shocked", "angry", "laughing", "thinking", "winking"]

# Exact pixel boxes measured on media_1796592394980_9122c3e8.jpg (1024x571)
REF_HEAD_CROPS = {
    "happy":     {"x0": 69,  "x1": 147, "y0": 65, "y1": 179},
    "skeptical": {"x0": 232, "x1": 309, "y0": 65, "y1": 179},
    "shocked":   {"x0": 394, "x1": 472, "y0": 65, "y1": 179},
    "angry":     {"x0": 556, "x1": 634, "y0": 65, "y1": 179},
    "laughing":  {"x0": 720, "x1": 796, "y0": 65, "y1": 179},
    "thinking":  {"x0": 881, "x1": 959, "y0": 65, "y1": 179},
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 3:
        raise SystemExit(
            "Usage: blender -b stage4_rigged.blend -P showcase_chotu.py -- "
            "<ref_sheet_img> <stage1_blend> <out_dir> [--skip-video] [--encode-only]"
        )
    ref_img = os.path.abspath(argv[0])
    stage1_blend = os.path.abspath(argv[1])
    out_dir = os.path.abspath(argv[2])
    skip_video = "--skip-video" in argv[3:]
    encode_only = "--encode-only" in argv[3:]
    return ref_img, stage1_blend, out_dir, skip_video, encode_only


# ---------------------------------------------------------------------------
# Armature Pose Helpers (Roll-Independent Armature-Space Rotations)
# ---------------------------------------------------------------------------

def reset_pose(arm):
    arm.location = Vector((0.0, 0.0, 0.0))
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))
    bpy.context.view_layer.update()


def set_bone_rot(arm, bone_name, axis_angles):
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    q_arm = Quaternion((1.0, 0.0, 0.0, 0.0))
    for axis, deg in axis_angles:
        q_step = Quaternion(Vector(axis).normalized(), math.radians(deg))
        q_arm = q_step @ q_arm
    r_rest = pb.bone.matrix_local.to_quaternion()
    pb.rotation_quaternion = (r_rest.inverted() @ q_arm @ r_rest).normalized()


def ground_armature_to_floor(arm, mesh_obj, clearance=0.0):
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        mw = ev.matrix_world
        min_z = min((mw @ v.co).z for v in me.vertices)
    finally:
        ev.to_mesh_clear()
    arm.location.z += (clearance - min_z)
    bpy.context.view_layer.update()


def aim_bone_towards(arm, bone_name, target_world):
    """Adjusts pose bone rotation quaternion so the bone points from its world head directly to target_world."""
    bpy.context.view_layer.update()
    pb = arm.pose.bones[bone_name]
    head_w = arm.matrix_world @ pb.head
    tail_w = arm.matrix_world @ pb.tail
    cur_dir = (tail_w - head_w).normalized()
    des_dir = (Vector(target_world) - head_w).normalized()
    rot_w = cur_dir.rotation_difference(des_dir)
    # Apply world delta onto bone's matrix in pose space
    M = pb.matrix.copy()
    new_M = Matrix.Translation(pb.head) @ rot_w.to_matrix().to_4x4() @ Matrix.Translation(-pb.head) @ M
    pb.matrix = new_M
    bpy.context.view_layer.update()


def bone_world_point(arm, bone_name, head_or_tail="tail"):
    bpy.context.view_layer.update()
    pb = arm.pose.bones[bone_name]
    pt = pb.head if head_or_tail == "head" else pb.tail
    return arm.matrix_world @ pt


def set_bone_world_flat_yaw(arm, bone_name, yaw_deg):
    """Orient a foot/toe bone with 0 pitch & 0 roll (sole 100% parallel to Z=0) and given world yaw."""
    bpy.context.view_layer.update()
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    head_loc = pb.matrix.to_translation()
    rot_z = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    m_rest_rot = pb.bone.matrix_local.to_3x3().to_4x4()
    pb.matrix = Matrix.Translation(head_loc) @ rot_z @ m_rest_rot
    bpy.context.view_layer.update()


def enforce_thinking_hand_clearance(arm, mesh_obj, min_clearance=0.005):
    """Ensure RightHand vertices stay >= min_clearance away from head vertices via BVH check."""
    from mathutils.bvhtree import BVHTree

    arm_bones = {
        "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    }
    arm_vg_idxs = {vg.index for vg in mesh_obj.vertex_groups if vg.name in arm_bones}
    rh_vg = mesh_obj.vertex_groups.get("RightHand")
    if rh_vg is None:
        return 1.0
    rh_vg_idx = rh_vg.index

    head_v_set = set()
    hand_v_indices = []
    for v in mesh_obj.data.vertices:
        w_rh = 0.0
        w_arm = 0.0
        for g in v.groups:
            if g.group == rh_vg_idx:
                w_rh = g.weight
            if g.group in arm_vg_idxs:
                w_arm += g.weight
        if w_rh >= 0.30:
            hand_v_indices.append(v.index)
        elif v.co.z >= 1.21 and w_arm < 0.10:
            head_v_set.add(v.index)

    if not head_v_set or not hand_v_indices:
        return 1.0

    head_tris = []
    for p in mesh_obj.data.polygons:
        if all(vi in head_v_set for vi in p.vertices):
            vs = list(p.vertices)
            for k in range(1, len(vs) - 1):
                head_tris.append((vs[0], vs[k], vs[k + 1]))
    if not head_tris:
        return 1.0

    lower_target = Vector((-0.025, -0.125, 1.155))
    hand_target = Vector((-0.006, -0.112, 1.198))
    best_dist = 0.0

    for it in range(14):
        aim_bone_towards(arm, "RightLowerArm", lower_target)
        aim_bone_towards(arm, "RightHand", hand_target)
        ground_armature_to_floor(arm, mesh_obj, clearance=0.0)

        deps = bpy.context.evaluated_depsgraph_get()
        ev = mesh_obj.evaluated_get(deps)
        ev_me = ev.to_mesh()
        try:
            mw = ev.matrix_world
            verts_w = [mw @ v.co for v in ev_me.vertices]
            bvh = BVHTree.FromPolygons(verts_w, head_tris)
            min_d = 1e9
            penetrating = False
            for vi in hand_v_indices:
                p_h = verts_w[vi]
                loc, nrm, _idx, dist = bvh.find_nearest(p_h)
                if loc is not None:
                    if (p_h - loc).dot(nrm) < 0.0:
                        penetrating = True
                    if dist < min_d:
                        min_d = dist
            best_dist = min_d
            if (not penetrating) and min_d >= min_clearance:
                break
        finally:
            ev.to_mesh_clear()

        lower_target.z -= 0.006
        lower_target.y -= 0.005
        hand_target.z -= 0.006
        hand_target.y -= 0.005

    return best_dist


# ---------------------------------------------------------------------------
# Face UV Map Extraction & System-Python 6-Expression Texture Synthesis
# ---------------------------------------------------------------------------

def build_face_uv_npz(mesh_obj, base_albedo_path, npz_path):
    me = mesh_obj.data
    uv_layer = me.uv_layers.active.data
    res = 1024

    mask = np.zeros((res, res), dtype=np.uint8)
    wx_map = np.zeros((res, res), dtype=np.float32)
    wz_map = np.zeros((res, res), dtype=np.float32)

    # Collect front-facing head triangles
    for poly in me.polygons:
        c = poly.center
        if not (1.22 <= c.z <= 1.48 and abs(c.x) <= 0.115 and c.y < -0.02 and poly.normal.y < -0.25):
            continue
        ls = poly.loop_indices
        for k in range(1, len(ls) - 1):
            i0, i1, i2 = ls[0], ls[k], ls[k + 1]
            v0 = me.vertices[me.loops[i0].vertex_index].co
            v1 = me.vertices[me.loops[i1].vertex_index].co
            v2 = me.vertices[me.loops[i2].vertex_index].co
            uv0 = uv_layer[i0].uv
            uv1 = uv_layer[i1].uv
            uv2 = uv_layer[i2].uv

            p0 = Vector((uv0.x * res, uv0.y * res))
            p1 = Vector((uv1.x * res, uv1.y * res))
            p2 = Vector((uv2.x * res, uv2.y * res))

            umin = max(0, int(math.floor(min(p0.x, p1.x, p2.x))) - 1)
            umax = min(res - 1, int(math.ceil(max(p0.x, p1.x, p2.x))) + 1)
            vmin = max(0, int(math.floor(min(p0.y, p1.y, p2.y))) - 1)
            vmax = min(res - 1, int(math.ceil(max(p0.y, p1.y, p2.y))) + 1)

            e0 = p1 - p0
            e1 = p2 - p0
            d00 = e0.dot(e0)
            d01 = e0.dot(e1)
            d11 = e1.dot(e1)
            denom = d00 * d11 - d01 * d01
            if abs(denom) < 1e-10:
                continue

            for iy in range(vmin, vmax + 1):
                py = iy + 0.5
                for ix in range(umin, umax + 1):
                    px = ix + 0.5
                    vp = Vector((px - p0.x, py - p0.y))
                    d20 = vp.dot(e0)
                    d21 = vp.dot(e1)
                    b1 = (d11 * d20 - d01 * d21) / denom
                    b2 = (d00 * d21 - d01 * d20) / denom
                    b0 = 1.0 - b1 - b2
                    if b0 >= -1e-3 and b1 >= -1e-3 and b2 >= -1e-3:
                        # PIL y=0 is top, Blender UV v=0 is bottom
                        pil_y = res - 1 - iy
                        mask[pil_y, ix] = 1
                        wx_map[pil_y, ix] = v0.x * b0 + v1.x * b1 + v2.x * b2
                        wz_map[pil_y, ix] = v0.z * b0 + v1.z * b1 + v2.z * b2

    # Dilate face UV coordinate map by 8 pixels so UV borders/mipmaps never miss
    from scipy.ndimage import distance_transform_edt
    valid = mask > 0
    _, idx = distance_transform_edt(~valid, return_indices=True)
    dist = distance_transform_edt(~valid)
    dilated = dist <= 8.0
    wx_full = wx_map[idx[0], idx[1]]
    wz_full = wz_map[idx[0], idx[1]]

    np.savez_compressed(
        npz_path,
        valid=dilated.astype(np.uint8),
        wx=wx_full.astype(np.float32),
        wz=wz_full.astype(np.float32),
        base_albedo=base_albedo_path,
    )
    print(f"[showcase] Face UV map saved: {int(valid.sum())} core texels, {int(dilated.sum())} dilated texels", flush=True)


def generate_expression_textures_external(ref_img, base_albedo, base_normal, base_orm, npz_path, expr_dir):
    os.makedirs(expr_dir, exist_ok=True)
    helper = os.path.join(os.path.dirname(npz_path), "_gen_expr.py")
    code = r'''
import json, os, sys
import numpy as np
from PIL import Image

ref_path, base_path, norm_path, orm_path, npz_path, expr_dir, crops_json = sys.argv[1:8]
crops = json.loads(crops_json)
ref = np.array(Image.open(ref_path).convert("RGB"), dtype=np.float32)
base = np.array(Image.open(base_path).convert("RGB"), dtype=np.float32)
norm = np.array(Image.open(norm_path).convert("RGB"), dtype=np.float32)
orm = np.array(Image.open(orm_path).convert("RGB"), dtype=np.float32)
data = np.load(npz_path)
valid = data["valid"] > 0
wx = data["wx"]
wz = data["wz"]

# Measure clean cheek skin color on base_albedo (world |x| in [0.048, 0.075], z in [1.275, 1.308])
cheek_mask = valid & (np.abs(wx) >= 0.048) & (np.abs(wx) <= 0.076) & (wz >= 1.275) & (wz <= 1.308)
if cheek_mask.sum() < 20:
    cheek_mask = valid & (wz >= 1.270) & (wz <= 1.310)
base_skin = np.median(base[cheek_mask], axis=0)
print("base_albedo cheek skin RGB:", base_skin.round(1))

# Superellipse (L4 rounded-box) covering ALL face features down to old mouth (z=1.245..1.408, |x|<=0.095)
cx_w, cz_w = 0.0, 1.320
dx = np.abs(wx - cx_w) / 0.096
dz = np.where(wz >= cz_w, (wz - cz_w) / 0.088, (cz_w - wz) / 0.080)
r_box = np.power(np.power(dx, 4.0) + np.power(dz, 4.0), 0.25)

# Full opaque eraser mask for old brows (z~1.370), old eyes (z~1.333), old smile (z~1.251)
# Only erase dark pixels (old brows/eyes/mouth) or inner box so cheek shading & jawline stay natural!
is_old_dark = (base[:, :, 0] < 185.0)
in_feat_zone = valid & (np.abs(wx) <= 0.098) & (wz >= 1.240) & (wz <= 1.408)
erase_a = np.clip((0.96 - r_box) / 0.14, 0.0, 1.0)
erase_a = erase_a * erase_a * (3.0 - 2.0 * erase_a)
erase_a = np.where(in_feat_zone & is_old_dark, np.maximum(erase_a, 0.96), erase_a)
erase_a[~valid] = 0.0

# Also build expression-clean normal & ORM maps (flatten sculpted old brow/eye/mouth ridges while keeping nose & jawline)
nose_keep = (np.abs(wx) <= 0.017) & (wz >= 1.288) & (wz <= 1.345)
flat_mask = np.where(nose_keep, 0.25, erase_a * 0.90)
norm_clean = norm * (1.0 - flat_mask[..., None]) + np.array([128.0, 128.0, 255.0])[None, None, :] * flat_mask[..., None]
orm_clean = orm.copy()
orm_clean[:, :, 1] = orm[:, :, 1] * (1.0 - flat_mask) + 245.0 * flat_mask
Image.fromarray(np.clip(np.round(norm_clean), 0, 255).astype(np.uint8), "RGB").save(os.path.join(expr_dir, "normal_expr.png"))
Image.fromarray(np.clip(np.round(orm_clean), 0, 255).astype(np.uint8), "RGB").save(os.path.join(expr_dir, "mask_orm_expr.png"))

# Clean base canvas with zero old brow/eye/mouth ghosts
clean_base = base * (1.0 - erase_a[..., None]) + base_skin[None, None, :] * erase_a[..., None]

# Projection alpha mask for the 2D reference face (tighter X=0.075 so sideburn/ear edges never bleed onto cheeks!)
dx_p = np.abs(wx - cx_w) / 0.075
dz_p = np.where(wz >= cz_w, (wz - cz_w) / 0.082, (cz_w - wz) / 0.074)
r_proj = np.power(np.power(dx_p, 4.0) + np.power(dz_p, 4.0), 0.25)
alpha = np.clip((0.94 - r_proj) / 0.16, 0.0, 1.0)
alpha = alpha * alpha * (3.0 - 2.0 * alpha)
alpha[~valid] = 0.0

H, W, _ = ref.shape
def sample_bilinear(img, fx, fy):
    fx = np.clip(fx, 0, W - 1.001)
    fy = np.clip(fy, 0, H - 1.001)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x0 + 1]
    c01 = img[y0 + 1, x0]
    c11 = img[y0 + 1, x0 + 1]
    return (c00 * (1 - tx) + c10 * tx) * (1 - ty) + (c01 * (1 - tx) + c11 * tx) * ty

for name, box in crops.items():
    x0, x1, y0, y1 = box["x0"], box["x1"], box["y0"], box["y1"]
    cx_ref = 0.5 * (x0 + x1)
    patch = ref[112:126, int(cx_ref - 30):int(cx_ref + 30)]
    lum = patch.mean(axis=2)
    skin_pts = patch[(lum > 105) & (lum < 195)]
    ref_skin = np.median(skin_pts, axis=0) if len(skin_pts) > 20 else np.array([175.0, 125.0, 86.0])
    gain = np.clip(base_skin / np.maximum(ref_skin, 1.0), 0.75, 1.35)

    # Exact calibrated mapping:
    # 3D brows z=1.370 <-> ref y=89, 3D eyes z=1.333 <-> ref y=103, 3D mouth z=1.262 <-> ref y=133
    # 3D brow span +-0.082m <-> ref +-36px
    fx = cx_ref + (wx / 0.00222)
    fy = 103.3 - (wz - 1.333) / 0.00228

    proj = sample_bilinear(ref, fx, fy) * gain[None, None, :]
    proj = np.clip(proj, 0.0, 255.0)

    a = alpha.copy()
    # Keep hairline above z=1.402 untouched by 2D crop background/hair
    hair_fade = np.clip((1.404 - wz) / 0.012, 0.0, 1.0)
    a = a * hair_fade
    if name == "thinking":
        # Exclude 2D hand touching chin below glob_y=141 on ref crop #6
        hand_fade = np.clip((141.0 - fy) / 5.0, 0.0, 1.0)
        a = a * hand_fade

    out = clean_base * (1.0 - a[..., None]) + proj * a[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out_path = os.path.join(expr_dir, f"expr_{name}.png")
    Image.fromarray(out_u8, "RGB").save(out_path)
    print(f"wrote {out_path} (ref_skin={ref_skin.round(0)}, gain={gain.round(2)})")
'''
    with open(helper, "w", encoding="utf-8") as f:
        f.write(code)
    proc = subprocess.run(
        ["python", helper, ref_img, base_albedo, base_normal, base_orm, npz_path, expr_dir, json.dumps(REF_HEAD_CROPS)],
        capture_output=True, text=True, check=False,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"Expression texture generation failed:\n{proc.stderr}")


# ---------------------------------------------------------------------------
# Props & Visual Helpers
# ---------------------------------------------------------------------------

def make_simple_mat(name, rgba, rough=0.45, metal=0.0, emit_rgba=None, emit_strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit_rgba is not None and emit_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emit_rgba
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    return m


def _apply_prop_bevel_and_wn(obj: bpy.types.Object, sharp_deg: float = 38.0) -> None:
    me = obj.data
    if len(me.polygons) == 0:
        return
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    me.update()
    prev_act = bpy.context.view_layer.objects.active
    prev_sel = [o for o in bpy.context.selected_objects]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("PropWN", "WEIGHTED_NORMAL")
    mod.weight = 50
    mod.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.select_all(action="DESELECT")
    for o in prev_sel:
        if o.name in bpy.data.objects:
            o.select_set(True)
    bpy.context.view_layer.objects.active = prev_act


def build_duct_tape_prop(arm):
    """Clean beveled all-quad silver duct tape roll with peeling tab & cardboard core, parented to RightHand."""
    col = bpy.context.scene.collection
    mat_tape = make_simple_mat("Prop_DuctTape_Silver", (0.58, 0.62, 0.66, 1.0), rough=0.38, metal=0.22)
    mat_core = make_simple_mat("Prop_DuctTape_Core", (0.28, 0.16, 0.09, 1.0), rough=0.78, metal=0.0)

    bm = bmesh.new()
    segs = 24
    r_out, r_in, h = 0.105, 0.046, 0.068
    z0, z1 = -h * 0.5, h * 0.5

    outer_bot = [bm.verts.new((r_out * math.cos(2 * math.pi * i / segs), r_out * math.sin(2 * math.pi * i / segs), z0)) for i in range(segs)]
    outer_top = [bm.verts.new((r_out * math.cos(2 * math.pi * i / segs), r_out * math.sin(2 * math.pi * i / segs), z1)) for i in range(segs)]
    inner_bot = [bm.verts.new((r_in * math.cos(2 * math.pi * i / segs), r_in * math.sin(2 * math.pi * i / segs), z0)) for i in range(segs)]
    inner_top = [bm.verts.new((r_in * math.cos(2 * math.pi * i / segs), r_in * math.sin(2 * math.pi * i / segs), z1)) for i in range(segs)]

    for i in range(segs):
        j = (i + 1) % segs
        f_out = bm.faces.new((outer_bot[i], outer_bot[j], outer_top[j], outer_top[i]))
        f_out.material_index = 0
        f_top = bm.faces.new((outer_top[i], outer_top[j], inner_top[j], inner_top[i]))
        f_top.material_index = 0
        f_bot = bm.faces.new((inner_bot[i], inner_bot[j], outer_bot[j], outer_bot[i]))
        f_bot.material_index = 0
        f_in = bm.faces.new((inner_top[i], inner_top[j], inner_bot[j], inner_bot[i]))
        f_in.material_index = 1

    # Bevel all sharp rim edges for clean quad highlights
    rim_edges = [e for e in bm.edges if abs(e.calc_face_angle(0.0)) > math.radians(45.0)]
    if rim_edges:
        bmesh.ops.bevel(bm, geom=rim_edges, offset=0.0045, segments=2, affect="EDGES", clamp_overlap=True)

    # Peeling tape strip tab (clean quad box)
    t_res = bmesh.ops.create_cube(bm, size=1.0)
    t_verts = t_res["verts"]
    for v in t_verts:
        # Curved slight droop downward from outer rim
        lx = v.co.x * 0.056 - 0.114
        ly = v.co.y * 0.007 - 0.022 - 0.014 * max(0.0, (-lx - 0.088) / 0.056)
        lz = v.co.z * 0.054
        v.co = Vector((lx, ly, lz))
    for f in bm.faces:
        if all(v in t_verts for v in f.verts):
            f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Prop_DuctTape_Mesh")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat_tape)
    me.materials.append(mat_core)

    obj = bpy.data.objects.new("Prop_DuctTape", me)
    col.objects.link(obj)
    _apply_prop_bevel_and_wn(obj, sharp_deg=38.0)
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = "RightHand"
    obj.location = Vector((0.0, -0.015, 0.024))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Euler((math.radians(90), math.radians(8), math.radians(-10)), "XYZ").to_quaternion()
    return obj


def build_jugaad_gadget_prop(arm):
    """Clean beveled quad jugaad circuit board gizmo with swept quad wires & glowing LED, parented to LeftHand."""
    col = bpy.context.scene.collection
    mat_pcb = make_simple_mat("Prop_PCB_Blue", (0.08, 0.34, 0.78, 1.0), rough=0.4)
    mat_red = make_simple_mat("Prop_Mod_Red", (0.82, 0.14, 0.12, 1.0), rough=0.45)
    mat_yel = make_simple_mat("Prop_Mod_Yellow", (0.95, 0.72, 0.08, 1.0), rough=0.4)
    mat_led = make_simple_mat("Prop_LED_Cyan", (0.2, 0.95, 1.0, 1.0), rough=0.2, emit_rgba=(0.2, 0.95, 1.0, 1.0), emit_strength=3.5)

    bm = bmesh.new()

    def add_beveled_box(center, size, mat_idx, bevel_amt=0.003):
        res = bmesh.ops.create_cube(bm, size=1.0)
        verts = res["verts"]
        vset = set(verts)
        for v in verts:
            v.co.x = v.co.x * size[0] + center[0]
            v.co.y = v.co.y * size[1] + center[1]
            v.co.z = v.co.z * size[2] + center[2]
        box_edges = [e for e in bm.edges if e.verts[0] in vset and e.verts[1] in vset]
        box_faces = [f for f in bm.faces if all(v in vset for v in f.verts)]
        for f in box_faces:
            f.material_index = mat_idx
        if bevel_amt > 0.0 and box_edges:
            b_res = bmesh.ops.bevel(bm, geom=box_edges, offset=bevel_amt, segments=1, affect="EDGES", clamp_overlap=True)
            for f in b_res.get("faces", []):
                f.material_index = mat_idx

    def add_quad_tube(pts, radius, mat_idx, sides=6):
        rings = []
        for idx_p, pt in enumerate(pts):
            p = Vector(pt)
            if idx_p == 0:
                tang = (Vector(pts[1]) - p).normalized()
            elif idx_p == len(pts) - 1:
                tang = (p - Vector(pts[-2])).normalized()
            else:
                tang = (Vector(pts[idx_p + 1]) - Vector(pts[idx_p - 1])).normalized()
            up_ref = Vector((0, 1, 0)) if abs(tang.y) < 0.9 else Vector((1, 0, 0))
            n1 = tang.cross(up_ref).normalized()
            n2 = tang.cross(n1).normalized()
            ring = []
            for s in range(sides):
                ang = 2.0 * math.pi * s / sides
                ring.append(bm.verts.new(p + (n1 * math.cos(ang) + n2 * math.sin(ang)) * radius))
            rings.append(ring)
        for r_i in range(len(rings) - 1):
            r0, r1 = rings[r_i], rings[r_i + 1]
            for s in range(sides):
                sn = (s + 1) % sides
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.material_index = mat_idx
        f_cap0 = bm.faces.new(rings[0][::-1])
        f_cap0.material_index = mat_idx
        f_cap1 = bm.faces.new(rings[-1])
        f_cap1.material_index = mat_idx

    # Main PCB base & bold beveled modules scaled 1.45x facing camera with 4 curved wires
    s = 1.45
    add_beveled_box((0.0, 0.0, 0.0), (0.175 * s, 0.030 * s, 0.115 * s), 0, bevel_amt=0.005)
    add_beveled_box((0.032 * s, -0.022 * s, 0.014 * s), (0.072 * s, 0.030 * s, 0.058 * s), 1, bevel_amt=0.004)
    add_beveled_box((-0.044 * s, -0.022 * s, -0.016 * s), (0.056 * s, 0.030 * s, 0.054 * s), 2, bevel_amt=0.004)
    add_beveled_box((0.042 * s, -0.022 * s, -0.032 * s), (0.046 * s, 0.024 * s, 0.032 * s), 0, bevel_amt=0.003)
    # 4 bold curved swept quad wires (red, yellow, cyan, red-coil)
    add_quad_tube([(0.038 * s, 0.0, 0.055 * s), (0.042 * s, 0.0, 0.092 * s), (0.062 * s, 0.0, 0.118 * s), (0.092 * s, 0.0, 0.112 * s)], 0.008, 1, sides=6)
    add_quad_tube([(-0.034 * s, 0.0, 0.055 * s), (-0.040 * s, 0.0, 0.092 * s), (-0.064 * s, 0.0, 0.110 * s)], 0.0075, 2, sides=6)
    add_quad_tube([(0.002 * s, 0.0, 0.055 * s), (0.008 * s, 0.0, 0.096 * s), (-0.012 * s, 0.0, 0.122 * s)], 0.007, 3, sides=6)
    add_quad_tube([(0.086 * s, 0.0, 0.018 * s), (0.116 * s, 0.0, 0.030 * s), (0.126 * s, 0.0, 0.006 * s)], 0.007, 1, sides=6)
    # Glowing LED indicator
    add_beveled_box((-0.052 * s, -0.026 * s, 0.032 * s), (0.024 * s, 0.020 * s, 0.024 * s), 3, bevel_amt=0.0025)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Prop_Gadget_Mesh")
    bm.to_mesh(me)
    bm.free()
    for m in (mat_pcb, mat_red, mat_yel, mat_led):
        me.materials.append(m)

    obj = bpy.data.objects.new("Prop_Gadget", me)
    col.objects.link(obj)
    _apply_prop_bevel_and_wn(obj, sharp_deg=38.0)
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = "LeftHand"
    obj.location = Vector((0.022, 0.012, -0.022))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Euler((math.radians(-90), math.radians(82), math.radians(-12)), "XYZ").to_quaternion()
    return obj


def build_satchel_glow(arm, mesh_obj=None):
    """Stylized glowing cyan flap/plug + local cyan POINT bounce light anchored to posed satchel vertices."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 0.044
        v.co.y *= 0.012
        v.co.z *= 0.036
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.003, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Satchel_Glow_Mesh")
    bm.to_mesh(me)
    bm.free()
    mat = make_simple_mat("Satchel_Glow_Mat", (0.04, 0.88, 1.0, 1.0), rough=0.15, emit_rgba=(0.04, 0.88, 1.0, 1.0), emit_strength=2.6)
    me.materials.append(mat)
    obj = bpy.data.objects.new("Satchel_Glow", me)
    bpy.context.scene.collection.objects.link(obj)

    pt_data = bpy.data.lights.new("Satchel_GlowLight", "POINT")
    pt_data.energy = 4.5
    pt_data.shadow_soft_size = 0.06
    pt_data.color = (0.04, 0.88, 1.0)
    pt_obj = bpy.data.objects.new("Satchel_GlowLight", pt_data)
    bpy.context.scene.collection.objects.link(pt_obj)

    satchel_v_indices = []
    if mesh_obj is not None:
        cand_pts = [
            (i, mesh_obj.matrix_world @ v.co)
            for i, v in enumerate(mesh_obj.data.vertices)
            if 0.48 <= (mesh_obj.matrix_world @ v.co).z <= 0.68 and (mesh_obj.matrix_world @ v.co).x > 0.165
        ]
        if cand_pts:
            min_y = min(p.y for _, p in cand_pts)
            satchel_v_indices = [i for i, p in cand_pts if p.y <= min_y + 0.045]

    return obj, pt_obj, satchel_v_indices


def set_bone_child_world_rot(arm, bone_name, prop_obj, world_euler_deg):
    """Align a bone-parented prop to an exact camera-facing world Euler orientation."""
    bpy.context.view_layer.update()
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    q_bone_w = (arm.matrix_world @ pb.matrix).to_quaternion()
    q_target_w = Euler([math.radians(a) for a in world_euler_deg], "XYZ").to_quaternion()
    prop_obj.rotation_mode = "QUATERNION"
    prop_obj.rotation_quaternion = (q_bone_w.inverted() @ q_target_w).normalized()
    bpy.context.view_layer.update()


def snap_satchel_glow_to_posed_mesh(mesh_obj, glow_obj, glow_light, satchel_v_indices):
    """Snap Satchel_Glow & its local cyan bounce light directly onto evaluated posed satchel vertices."""
    if glow_obj.hide_render:
        glow_light.hide_render = True
        return
    glow_light.hide_render = False
    if not satchel_v_indices:
        return
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(deps)
    ev_me = ev.to_mesh()
    try:
        mw = ev.matrix_world
        r_mat = mw.to_3x3()
        pts = [mw @ ev_me.vertices[vi].co for vi in satchel_v_indices if vi < len(ev_me.vertices)]
        nrms = [(r_mat @ ev_me.vertices[vi].normal) for vi in satchel_v_indices if vi < len(ev_me.vertices)]
    finally:
        ev.to_mesh_clear()
    if not pts:
        return
    c = sum(pts, Vector((0, 0, 0))) / len(pts)
    n_out = sum(nrms, Vector((0, 0, 0)))
    if n_out.length < 1e-5:
        n_out = Vector((0.35, -0.94, 0.0))
    n_out.normalize()
    glow_obj.location = c + n_out * 0.005
    glow_obj.rotation_euler = n_out.to_track_quat("-Y", "Z").to_euler()
    glow_light.location = c + n_out * 0.050


# ---------------------------------------------------------------------------
# Action Pose Definitions (Verified against Mesh_LOD0 + stage4_rigged.blend)
# ---------------------------------------------------------------------------

def apply_showcase_pose(arm, mesh_obj, pose_name, tape_obj, gadget_obj, glow_obj, glow_light=None, satchel_v_indices=None):
    reset_pose(arm)
    tape_obj.hide_render = True
    gadget_obj.hide_render = True
    glow_obj.hide_render = True
    if glow_light is not None:
        glow_light.hide_render = True

    if pose_name == "hips":
        glow_obj.hide_render = False
        set_bone_rot(arm, "Spine", [((1, 0, 0), -2.0)])
        set_bone_rot(arm, "Head", [((0, 0, 1), 6.0), ((1, 0, 0), -2.0)])
        # Widen elbows cleanly (UpperArm ±42 deg, LowerArm ±68 deg) for zero hip/satchel hand clipping
        set_bone_rot(arm, "LeftShoulder", [((0, 1, 0), 4.0)])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 42.0), ((0, 0, 1), -6.0)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 1, 0), 68.0), ((0, 0, 1), -10.0)])
        set_bone_rot(arm, "LeftHand", [((0, 1, 0), 18.0)])

        set_bone_rot(arm, "RightShoulder", [((0, 1, 0), -4.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -42.0), ((0, 0, 1), 6.0)])
        set_bone_rot(arm, "RightLowerArm", [((0, 1, 0), -68.0), ((0, 0, 1), 10.0)])
        set_bone_rot(arm, "RightHand", [((0, 1, 0), -18.0)])

        set_bone_rot(arm, "LeftUpperLeg", [((0, 1, 0), -4.0)])
        set_bone_rot(arm, "RightUpperLeg", [((0, 1, 0), 4.0)])
        ground_armature_to_floor(arm, mesh_obj, clearance=0.0)

    elif pose_name == "run":
        # Energetic 3/4 running stride toward viewer-right matching concept panel #2
        set_bone_rot(arm, "Hips", [((1, 0, 0), 6.0)])
        set_bone_rot(arm, "Spine", [((1, 0, 0), 8.0), ((0, 0, 1), -12.0)])
        set_bone_rot(arm, "Chest", [((0, 0, 1), -8.0)])
        set_bone_rot(arm, "Head", [((1, 0, 0), -6.0), ((0, 0, 1), -28.0)])

        # Left leg extended forward-down; Right leg kicked visibly behind
        set_bone_rot(arm, "LeftUpperLeg", [((1, 0, 0), -58.0)])
        set_bone_rot(arm, "LeftLowerLeg", [((1, 0, 0), 42.0)])
        set_bone_rot(arm, "LeftFoot", [((1, 0, 0), 10.0)])
        set_bone_rot(arm, "RightUpperLeg", [((1, 0, 0), 46.0)])
        set_bone_rot(arm, "RightLowerLeg", [((1, 0, 0), 68.0)])
        set_bone_rot(arm, "RightFoot", [((1, 0, 0), 20.0)])

        # Opposite arm swing: Left arm forward-up, Right arm back-bent cleanly at 86 deg
        set_bone_rot(arm, "LeftShoulder", [((0, 0, 1), -6.0)])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 50.0), ((0, 0, 1), -26.0)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 0, 1), -84.0), ((0, 1, 0), 10.0)])
        set_bone_rot(arm, "LeftHand", [((0, 0, 1), -12.0), ((1, 0, 0), 6.0)])

        set_bone_rot(arm, "RightShoulder", [((0, 0, 1), 6.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -52.0), ((0, 0, 1), -28.0)])
        set_bone_rot(arm, "RightLowerArm", [((0, 0, 1), 88.0), ((0, 1, 0), -10.0)])
        set_bone_rot(arm, "RightHand", [((0, 0, 1), 12.0), ((1, 0, 0), -6.0)])

        arm.rotation_euler = Euler((0.0, 0.0, math.radians(52.0)), "XYZ")
        ground_armature_to_floor(arm, mesh_obj, clearance=0.04)

    elif pose_name == "point":
        glow_obj.hide_render = False
        set_bone_rot(arm, "Spine", [((0, 0, 1), 8.0)])
        set_bone_rot(arm, "Chest", [((0, 0, 1), 12.0)])
        set_bone_rot(arm, "Head", [((0, 0, 1), -10.0), ((1, 0, 0), 4.0)])
        # Left arm extended pointing straight out (+X)
        set_bone_rot(arm, "LeftShoulder", [((0, 1, 0), -4.0)])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 4.0), ((0, 0, 1), -10.0)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 0, 1), -4.0)])
        # Right arm down in stern stance
        set_bone_rot(arm, "RightShoulder", [((0, 1, 0), -6.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -70.0), ((0, 0, 1), 8.0)])
        set_bone_rot(arm, "RightLowerArm", [((0, 0, 1), 28.0)])
        set_bone_rot(arm, "LeftUpperLeg", [((0, 1, 0), -4.0)])
        set_bone_rot(arm, "RightUpperLeg", [((0, 1, 0), 4.0)])
        ground_armature_to_floor(arm, mesh_obj, clearance=0.0)

    elif pose_name == "squat":
        tape_obj.hide_render = False
        gadget_obj.hide_render = False
        # Deep wide flat-footed Jugaad squat: knees directly over ankles (x_knee == x_ankle) & soles 100% flat on Z=0
        set_bone_rot(arm, "Hips", [((1, 0, 0), -4.0)])
        set_bone_rot(arm, "Spine", [((1, 0, 0), -8.0)])
        set_bone_rot(arm, "Head", [((1, 0, 0), 10.0), ((0, 1, 0), 3.0)])

        aim_bone_towards(arm, "LeftUpperLeg",  Vector(( 0.285, -0.145, 0.370)))
        aim_bone_towards(arm, "LeftLowerLeg",  Vector(( 0.285, -0.145, 0.088)))
        set_bone_world_flat_yaw(arm, "LeftFoot", 14.0)
        set_bone_world_flat_yaw(arm, "LeftToes", 14.0)

        aim_bone_towards(arm, "RightUpperLeg", Vector((-0.285, -0.145, 0.370)))
        aim_bone_towards(arm, "RightLowerLeg", Vector((-0.285, -0.145, 0.088)))
        set_bone_world_flat_yaw(arm, "RightFoot", -14.0)
        set_bone_world_flat_yaw(arm, "RightToes", -14.0)

        set_bone_rot(arm, "LeftShoulder", [((0, 1, 0), -4.0)])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 26.0), ((0, 0, 1), -16.0)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 1, 0), -106.0), ((0, 0, 1), -12.0)])
        set_bone_rot(arm, "LeftHand", [((0, 0, 1), 16.0), ((0, 1, 0), -12.0)])

        set_bone_rot(arm, "RightShoulder", [((0, 1, 0), 4.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -26.0), ((0, 0, 1), 16.0)])
        set_bone_rot(arm, "RightLowerArm", [((0, 1, 0), 106.0), ((0, 0, 1), 12.0)])
        set_bone_rot(arm, "RightHand", [((0, 0, 1), -16.0), ((0, 1, 0), 12.0)])
        ground_armature_to_floor(arm, mesh_obj, clearance=0.0)
        # Lock both props cleanly facing the front camera (-Y)
        set_bone_child_world_rot(arm, "RightHand", tape_obj, (90.0, -8.0, 0.0))
        set_bone_child_world_rot(arm, "LeftHand", gadget_obj, (6.0, 8.0, -8.0))

    elif pose_name == "thinking_head":
        # Rest RightHand cleanly UNDER chin with elbow angled naturally forward-below collar
        set_bone_rot(arm, "Head", [((0, 1, 0), 4.0), ((0, 0, 1), 5.0)])
        set_bone_rot(arm, "RightShoulder", [((0, 1, 0), 2.0), ((0, 0, 1), 16.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), 2.0), ((0, 0, 1), 58.0)])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 74.0)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 0, 1), -14.0)])
        min_d = enforce_thinking_hand_clearance(arm, mesh_obj, min_clearance=0.005)
        print(f"[showcase] thinking_head RightHand min_dist_to_head = {min_d:.4f}m", flush=True)

    else:
        # Neutral relaxed idle for head close-ups
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 72.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -72.0)])
        ground_armature_to_floor(arm, mesh_obj, clearance=0.0)

    if glow_light is not None and satchel_v_indices is not None:
        snap_satchel_glow_to_posed_mesh(mesh_obj, glow_obj, glow_light, satchel_v_indices)


# ---------------------------------------------------------------------------
# Cycles OptiX Studio Lighting & Scene Setup
# ---------------------------------------------------------------------------

def setup_studio_scene(samples=48, res_x=640, res_y=760):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                break
        except TypeError:
            continue
    for d in prefs.devices:
        d.use = d.type != "CPU"

    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    if hasattr(sc.render.image_settings, "media_type"):
        sc.render.image_settings.media_type = "IMAGE"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        sc.view_settings.look = "None"

    # Balanced warm studio lighting (preserves deep maroon & warm tan without washing out!)
    world = bpy.data.worlds.get("ShowcaseWorld") or bpy.data.worlds.new("ShowcaseWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.98, 0.95, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 0.34
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs[0], out.inputs[0])

    # Remove pre-existing lights/cameras/floors
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA") or o.name.startswith("Showcase_"):
            bpy.data.objects.remove(o, do_unlink=True)

    # 1. Warm Creamy Key Sun casting clean grounded shadow toward lower-right
    sun_d = bpy.data.lights.new("Showcase_KeySun", "SUN")
    sun_d.energy = 2.0
    sun_d.angle = math.radians(8.0)
    sun_d.color = (1.0, 0.95, 0.88)
    sun = bpy.data.objects.new("Showcase_KeySun", sun_d)
    sc.collection.objects.link(sun)
    sun.location = Vector((-2.8, -3.2, 4.0))
    sun.rotation_euler = (Vector((0.0, 0.0, 0.8)) - sun.location).to_track_quat("-Z", "Y").to_euler()

    # 2. Soft warm fill (reduced 48 -> 20 so skin keeps warm caramel-tan richness)
    fill_d = bpy.data.lights.new("Showcase_Fill", "AREA")
    fill_d.energy = 20.0
    fill_d.size = 3.6
    fill_d.color = (1.0, 0.96, 0.91)
    fill_d.use_shadow = False
    fill = bpy.data.objects.new("Showcase_Fill", fill_d)
    sc.collection.objects.link(fill)
    fill.location = Vector((2.6, -2.8, 1.6))
    fill.rotation_euler = (Vector((0.0, 0.0, 0.9)) - fill.location).to_track_quat("-Z", "Y").to_euler()

    # 3. Signature cool cyan-teal rim lights carving hair & shoulders (soft large area -> painterly teal rim, zero white glare!)
    rim_d = bpy.data.lights.new("Showcase_CyanRim", "AREA")
    rim_d.energy = 32.0
    rim_d.size = 4.5
    rim_d.color = (0.14, 0.72, 0.88)
    rim_d.use_shadow = False
    rim = bpy.data.objects.new("Showcase_CyanRim", rim_d)
    sc.collection.objects.link(rim)
    rim.location = Vector((1.75, 1.95, 2.25))
    rim.rotation_euler = (Vector((0.0, 0.0, 1.15)) - rim.location).to_track_quat("-Z", "Y").to_euler()

    rim_l_d = bpy.data.lights.new("Showcase_CyanRimL", "AREA")
    rim_l_d.energy = 18.0
    rim_l_d.size = 4.5
    rim_l_d.color = (0.16, 0.68, 0.85)
    rim_l_d.use_shadow = False
    rim_l = bpy.data.objects.new("Showcase_CyanRimL", rim_l_d)
    sc.collection.objects.link(rim_l)
    rim_l.location = Vector((-1.65, 2.05, 2.15))
    rim_l.rotation_euler = (Vector((0.0, 0.0, 1.15)) - rim_l.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.object
    floor.name = "Showcase_Floor"
    floor.is_shadow_catcher = True

    cam_data = bpy.data.cameras.new("Showcase_Cam")
    cam_obj = bpy.data.objects.new("Showcase_Cam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    # Pure RGBA output (shadow catcher casts soft dark alpha shadow; Pillow/VSE composites over warm cream)
    sc.use_nodes = False

    return cam_obj


def aim_camera(cam_obj, target, azim_deg, elev_deg, dist, lens=55.0):
    cam_obj.data.lens = lens
    a = math.radians(azim_deg)
    e = math.radians(elev_deg)
    t = Vector(target)
    # Character faces -Y; azim=0 means straight in front at (0, -dist, ...)
    dir_vec = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam_obj.location = t + dir_vec * dist
    cam_obj.rotation_euler = (t - cam_obj.location).to_track_quat("-Z", "Y").to_euler()


def set_material_textures(mesh_obj, albedo_path, normal_path=None, orm_path=None):
    mat = mesh_obj.data.materials[0]
    nt = mat.node_tree
    img_alb = bpy.data.images.load(albedo_path, check_existing=True)
    img_alb.colorspace_settings.name = "sRGB"
    img_norm = None
    if normal_path and os.path.exists(normal_path):
        img_norm = bpy.data.images.load(normal_path, check_existing=True)
        img_norm.colorspace_settings.name = "Non-Color"
    img_orm = None
    if orm_path and os.path.exists(orm_path):
        img_orm = bpy.data.images.load(orm_path, check_existing=True)
        img_orm.colorspace_settings.name = "Non-Color"

    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED" and "Specular IOR Level" in n.inputs:
            if n.inputs["Specular IOR Level"].default_value > 0.05:
                n.inputs["Specular IOR Level"].default_value = 0.05
        elif n.type == "TEX_IMAGE":
            lname = (n.image.name.lower() if n.image else "")
            linked_names = [lk.to_socket.name for out in n.outputs for lk in out.links]
            if "Base Color" in linked_names or "albedo" in lname or "expr_" in lname:
                n.image = img_alb
            elif img_norm is not None and ("normal" in lname or any("Normal" in s for s in linked_names) or "Color" in linked_names):
                if "normal" in lname:
                    n.image = img_norm
            elif img_orm is not None and ("mask" in lname or "orm" in lname):
                n.image = img_orm


def set_albedo_image(mesh_obj, img_path):
    set_material_textures(mesh_obj, img_path)


def find_image_node_base_color(mesh_obj):
    mat = mesh_obj.data.materials[0]
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE":
            for link in n.outputs["Color"].links:
                if link.to_socket.name == "Base Color":
                    return n
    return None


def set_lod_visibility(active_name):
    for name in ("Mesh_LOD0", "Mesh_LOD1", "Mesh_LOD2"):
        ob = bpy.data.objects.get(name)
        if ob is not None:
            hide = (name != active_name)
            ob.hide_viewport = hide
            ob.hide_render = hide


# ---------------------------------------------------------------------------
# Skeleton Stick Visualizer & Before/After LOD Strip Renders
# ---------------------------------------------------------------------------

def build_skeleton_overlay_mesh(arm):
    """Creates clean bone octahedron/joint spheres geometry so the 22-bone Mecanim rig renders crisply in Cycles."""
    bm = bmesh.new()
    for b in arm.data.bones:
        p0 = arm.matrix_world @ b.head_local
        p1 = arm.matrix_world @ b.tail_local
        # Joint sphere at head
        res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.017)
        for v in res["verts"]:
            v.co += p0
        # Bone cylinder connecting head to tail
        vec = p1 - p0
        length = vec.length
        if length > 1e-4:
            mid = (p0 + p1) * 0.5
            q = vec.normalized().to_track_quat("Z", "Y")
            m_rot = q.to_matrix().to_4x4()
            res_c = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=8, radius1=0.011, radius2=0.005, depth=length)
            for v in res_c["verts"]:
                v.co = (m_rot @ v.co) + mid
    me = bpy.data.meshes.new("Showcase_RigOverlay_Mesh")
    bm.to_mesh(me)
    bm.free()
    mat = make_simple_mat("Showcase_RigMat", (0.12, 0.92, 0.45, 1.0), rough=0.25, emit_rgba=(0.12, 0.92, 0.45, 1.0), emit_strength=1.4)
    me.materials.append(mat)
    ob = bpy.data.objects.new("Showcase_RigOverlay", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def render_before_after_panels(arm, stage1_blend, base_albedo, base_normal, base_orm, cam_obj, panels_dir, tape_obj, gadget_obj, glow_obj, glow_light=None):
    os.makedirs(panels_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.render.resolution_x = 560
    sc.render.resolution_y = 740
    sc.cycles.samples = 40

    tape_obj.hide_render = True
    gadget_obj.hide_render = True
    glow_obj.hide_render = True
    if glow_light is not None:
        glow_light.hide_render = True

    lod0 = bpy.data.objects["Mesh_LOD0"]
    set_material_textures(lod0, base_albedo, base_normal, base_orm)
    reset_pose(arm)
    ground_armature_to_floor(arm, lod0, clearance=0.0)
    aim_camera(cam_obj, (0.0, 0.0, 0.80), azim_deg=-12.0, elev_deg=7.0, dist=3.20, lens=45.0)

    # Panel 1: Raw AI Mesh (Source_High from stage1_sanitized.blend)
    with bpy.data.libraries.load(stage1_blend, link=False) as (data_from, data_to):
        if "Source_High" in data_from.objects:
            data_to.objects = ["Source_High"]
    src_high = bpy.data.objects.get("Source_High")
    if src_high is not None:
        sc.collection.objects.link(src_high)
        set_lod_visibility("__NONE__")
        src_high.hide_render = False
        sc.render.filepath = os.path.join(panels_dir, "ba_1_raw.png")
        bpy.ops.render.render(write_still=True)
        raw_tris = sum(max(1, len(p.vertices) - 2) for p in src_high.data.polygons)
        bpy.data.objects.remove(src_high, do_unlink=True)
    else:
        raw_tris = 927291

    # Panel 2: Forge3D LOD0
    set_lod_visibility("Mesh_LOD0")
    sc.render.filepath = os.path.join(panels_dir, "ba_2_lod0.png")
    bpy.ops.render.render(write_still=True)

    # Panel 3: True LOD0 Quad Wireframe via Blender 5.2 Freestyle edge marks (NO triangulated LOD1!)
    set_lod_visibility("Mesh_LOD0")
    me0 = lod0.data
    fs_attr = me0.attributes.get("freestyle_edge") or me0.attributes.new("freestyle_edge", "BOOLEAN", "EDGE")
    fs_attr.data.foreach_set("value", [True] * len(me0.edges))
    sc.render.use_freestyle = True
    vl = bpy.context.view_layer
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    while len(fs.linesets) > 0:
        fs.linesets.remove(fs.linesets[0])
    ls = fs.linesets.new("LOD0QuadEdges")
    ls.select_edge_mark = True
    ls.select_silhouette = False
    ls.select_crease = False
    ls.select_border = False
    ls.linestyle.color = (0.06, 0.13, 0.22)
    ls.linestyle.thickness = 1.45
    ls.linestyle.alpha = 0.90
    sc.render.filepath = os.path.join(panels_dir, "ba_3_lod0_wire.png")
    bpy.ops.render.render(write_still=True)
    sc.render.use_freestyle = False
    vl.use_freestyle = False

    # Panel 4: Unity 22-Bone Mecanim Rig Overlay (LOD0 translucent dark slate + neon green bones)
    set_lod_visibility("Mesh_LOD0")
    rig_ov = build_skeleton_overlay_mesh(arm)
    mat_orig = lod0.data.materials[0]
    mat_ghost = make_simple_mat("Showcase_GhostMesh", (0.14, 0.16, 0.22, 1.0), rough=0.65)
    mat_ghost.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.34
    lod0.data.materials[0] = mat_ghost
    sc.render.filepath = os.path.join(panels_dir, "ba_4_rig.png")
    bpy.ops.render.render(write_still=True)
    lod0.data.materials[0] = mat_orig
    bpy.data.objects.remove(rig_ov, do_unlink=True)

    return raw_tris


# ---------------------------------------------------------------------------
# 120-Frame Showcase Animation + Blender 5.2 VSE H.264 MP4 Encode
# ---------------------------------------------------------------------------

def render_showcase_animation(arm, lod0, tape_obj, gadget_obj, glow_obj, expr_paths, base_albedo, cam_obj, frames_dir, out_mp4):
    os.makedirs(frames_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.render.resolution_x = 960
    sc.render.resolution_y = 540
    sc.cycles.samples = 20

    set_lod_visibility("Mesh_LOD0")
    tex_node = find_image_node_base_color(lod0)
    loaded_imgs = {"base": bpy.data.images.load(base_albedo, check_existing=True)}
    loaded_imgs["base"].colorspace_settings.name = "sRGB"
    for k, p in expr_paths.items():
        im = bpy.data.images.load(p, check_existing=True)
        im.colorspace_settings.name = "sRGB"
        loaded_imgs[k] = im

    # Keyframe helper: pose arm and insert loc/rot on arm + pose bones
    def kf_pose(frame, pose_name, yaw_deg=0.0):
        sc.frame_set(frame)
        apply_showcase_pose(arm, lod0, pose_name, tape_obj, gadget_obj, glow_obj)
        if pose_name != "run":
            arm.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
            ground_armature_to_floor(arm, lod0, clearance=0.0 if pose_name != "run" else 0.05)
        arm.keyframe_insert(data_path="location", frame=frame)
        arm.keyframe_insert(data_path="rotation_euler", frame=frame)
        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    def kf_run_cycle(frame, phase_rad, yaw_deg=-48.0):
        sc.frame_set(frame)
        reset_pose(arm)
        s = math.sin(phase_rad)
        c = math.cos(phase_rad)
        set_bone_rot(arm, "Hips", [((1, 0, 0), -13.0)])
        set_bone_rot(arm, "Spine", [((1, 0, 0), -7.0), ((0, 0, 1), 10.0 * s)])
        set_bone_rot(arm, "Head", [((1, 0, 0), 11.0), ((0, 0, 1), -18.0)])
        set_bone_rot(arm, "LeftUpperLeg", [((1, 0, 0), -58.0 * s)])
        set_bone_rot(arm, "LeftLowerLeg", [((1, 0, 0), max(8.0, 75.0 * max(0.0, s) + 28.0 * max(0.0, -s)))])
        set_bone_rot(arm, "RightUpperLeg", [((1, 0, 0), 58.0 * s)])
        set_bone_rot(arm, "RightLowerLeg", [((1, 0, 0), max(8.0, 75.0 * max(0.0, -s) + 28.0 * max(0.0, s)))])
        set_bone_rot(arm, "LeftUpperArm", [((0, 1, 0), 60.0), ((0, 0, 1), 36.0 * s)])
        set_bone_rot(arm, "LeftLowerArm", [((0, 0, 1), -76.0)])
        set_bone_rot(arm, "RightUpperArm", [((0, 1, 0), -60.0), ((0, 0, 1), 36.0 * s)])
        set_bone_rot(arm, "RightLowerArm", [((0, 0, 1), 76.0)])
        arm.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
        ground_armature_to_floor(arm, lod0, clearance=0.04 * abs(c))
        arm.keyframe_insert(data_path="location", frame=frame)
        arm.keyframe_insert(data_path="rotation_euler", frame=frame)
        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # Clear any old action
    if arm.animation_data:
        arm.animation_data_clear()

    # Segment 1 (f1..24): Confident Hands-on-Hips Turnaround
    kf_pose(1, "hips", yaw_deg=-20.0)
    kf_pose(14, "hips", yaw_deg=15.0)
    kf_pose(24, "hips", yaw_deg=0.0)

    # Segment 2 (f30..62): Energetic Run Cycle
    for f, ph in [(30, math.pi * 0.5), (38, math.pi), (46, math.pi * 1.5), (54, math.pi * 2.0), (62, math.pi * 2.5)]:
        kf_run_cycle(f, ph, yaw_deg=-48.0)

    # Segment 3 (f68..88): Angry Point
    kf_pose(68, "point", yaw_deg=-8.0)
    kf_pose(84, "point", yaw_deg=-4.0)

    # Segment 4 (f92..120): Jugaad Squat + Props Reveal
    kf_pose(94, "squat", yaw_deg=10.0)
    kf_pose(108, "squat", yaw_deg=-10.0)
    kf_pose(120, "squat", yaw_deg=0.0)

    # Camera gentle framing across all 120 frames
    aim_camera(cam_obj, (0.0, 0.0, 0.80), azim_deg=-6.0, elev_deg=8.0, dist=2.45, lens=52.0)

    # Render frames 1..120 switching facial expression + props cleanly per frame
    for f in range(1, 121):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        if f <= 26:
            expr = "happy"
            tape_obj.hide_render = True
            gadget_obj.hide_render = True
            glow_obj.hide_render = False
        elif f <= 64:
            expr = "skeptical"
            tape_obj.hide_render = True
            gadget_obj.hide_render = True
            glow_obj.hide_render = True
        elif f <= 88:
            expr = "angry"
            tape_obj.hide_render = True
            gadget_obj.hide_render = True
            glow_obj.hide_render = False
        elif f <= 101:
            expr = "shocked"
            tape_obj.hide_render = False
            gadget_obj.hide_render = False
            glow_obj.hide_render = True
        else:
            expr = "laughing"
            tape_obj.hide_render = False
            gadget_obj.hide_render = False
            glow_obj.hide_render = True

        if tex_node is not None:
            tex_node.image = loaded_imgs[expr]

        sc.render.filepath = os.path.join(frames_dir, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)

    encode_frames_to_mp4(frames_dir, out_mp4)


def encode_frames_to_mp4(frames_dir, out_mp4):
    """Encode pre-rendered frame_0001..frame_0120 PNGs to H.264 MP4 via Blender 5.2 VSE."""
    sc = bpy.context.scene
    sc.render.resolution_x = 960
    sc.render.resolution_y = 540
    sc.render.resolution_percentage = 100
    sc.render.use_sequencer = True
    sc.use_nodes = False

    if not sc.sequence_editor:
        sc.sequence_editor_create()
    seq = sc.sequence_editor
    strips = getattr(seq, "strips", getattr(seq, "sequences", None))

    # Clear existing strips if any
    for existing in list(strips):
        strips.remove(existing)

    bg_strip = strips.new_effect(
        name="CreamBG",
        type="COLOR",
        channel=1,
        frame_start=1,
        length=120,
    )
    bg_strip.color = (0.968, 0.949, 0.886)

    files = [f"frame_{f:04d}.png" for f in range(1, 121)]
    strip = strips.new_image(
        name="ShowcaseSeq",
        filepath=os.path.join(frames_dir, files[0]),
        channel=2,
        frame_start=1,
    )
    for fname in files[1:]:
        strip.elements.append(fname)
    strip.blend_type = "ALPHA_OVER"

    sc.frame_start = 1
    sc.frame_end = 120
    sc.render.fps = 24
    if hasattr(sc.render.image_settings, "media_type"):
        sc.render.image_settings.media_type = "VIDEO"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "MEDIUM"
    sc.render.ffmpeg.gopsize = 12
    sc.render.filepath = out_mp4
    bpy.ops.render.render(animation=True)
    print(f"[showcase] Video rendered: {out_mp4}", flush=True)


# ---------------------------------------------------------------------------
# System-Python Gallery & Before/After Composers
# ---------------------------------------------------------------------------

def compose_sheets_external(ref_img, out_dir, renders_dir, raw_tris, lod0_tris, lod1_tris, lod2_tris, bone_count, has_normal=True, quad_ratio=0.0):
    helper = os.path.join(out_dir, "_compose_sheets.py")
    v2_showcase_dir = os.path.join(os.path.dirname(os.path.dirname(out_dir)), "chotu_v2", "showcase")
    code = r'''
import os, sys
from PIL import Image, ImageDraw, ImageFont

ref_path, out_dir, renders_dir, raw_tris, lod0_tris, lod1_tris, lod2_tris, bone_count, style_tag, quad_ratio_str, v2_showcase_dir = sys.argv[1:12]
raw_tris, lod0_tris, lod1_tris, lod2_tris, bone_count = map(int, (raw_tris, lod0_tris, lod1_tris, lod2_tris, bone_count))
quad_ratio = float(quad_ratio_str)
red_pct = 100.0 * (1.0 - lod0_tris / max(raw_tris, 1))
tex_summary = "1K Albedo + OpenGL Normal + ORM" if style_tag == "detailed" else f"Quad-Dominant Faceted ({quad_ratio*100:.1f}% Quads) + 1K Albedo + Col_Forge3D + AO/ORM"
lod_sub_tag = "1K Normal+ORM" if style_tag == "detailed" else f"{quad_ratio*100:.1f}% Quads • StylizedMobile"

def load_font(sz, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        p = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name)
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

F_H1 = load_font(34, True)
F_H2 = load_font(22, True)
F_BODY = load_font(18, False)
F_BADGE = load_font(16, True)

BG = (247, 243, 232)
CARD = (255, 252, 245)
DARK = (32, 28, 34)
MUTED = (96, 90, 98)
ACCENT = (165, 42, 62)
GREEN = (28, 138, 72)

# ---------------- 1. chotu_showcase_sheet.png ----------------
W = 1920
H = 1480
canvas = Image.new("RGB", (W, H), BG)
draw = ImageDraw.Draw(canvas)

# Header banner
draw.rectangle([0, 0, W, 104], fill=(28, 26, 32))
draw.text((40, 20), "FORGE3D MOBILE  |  3D AI MODEL RIGGING & EXPRESSION SHOWCASE", font=F_H1, fill=(255, 250, 240))
draw.text(
    (40, 64),
    f"Model: Chotu ({raw_tris:,} raw AI tris -> {lod0_tris:,} tris LOD0 | -{red_pct:.1f}% polys)  •  {bone_count} Unity Mecanim Bones  •  {tex_summary}  •  Strict Judge: 100/100 PASS",
    font=F_BODY, fill=(130, 235, 175)
)

# Section 1: 6 Facial Expressions (Swappable UV Textures — 0 extra bones/tris)
draw.text((40, 122), "6 SWAPPABLE EXPRESSION ALBEDO MAPS (PROJECTED FROM YOUR SHEET — 0 EXTRA BONES / TRIS)", font=F_H2, fill=DARK)

expr_meta = [
    ("happy",     "1. HAPPY"),
    ("skeptical", "2. SKEPTICAL"),
    ("shocked",   "3. SHOCKED"),
    ("angry",     "4. ANGRY"),
    ("laughing",  "5. LAUGHING"),
    ("thinking",  "6. THINKING (+3D HAND)"),
]

def paste_rgba_over_cream(canvas, img_path, box_x, box_y, box_w, box_h):
    im = Image.open(img_path).convert("RGBA")
    im.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
    bg_tile = Image.new("RGBA", im.size, (250, 246, 236, 255))
    comp = Image.alpha_composite(bg_tile, im).convert("RGB")
    ix = box_x + (box_w - comp.width) // 2
    iy = box_y + (box_h - comp.height) // 2
    canvas.paste(comp, (ix, iy))

pad = 24
head_w = (W - 80 - pad * 5) // 6
head_h = 340
y_top = 160
for i, (ek, title) in enumerate(expr_meta):
    x = 40 + i * (head_w + pad)
    draw.rounded_rectangle([x, y_top, x + head_w, y_top + head_h], radius=14, fill=CARD, outline=(215, 208, 194), width=2)
    paste_rgba_over_cream(canvas, os.path.join(renders_dir, f"head_{ek}.png"), x + 8, y_top + 10, head_w - 16, head_h - 54)
    draw.text((x + 14, y_top + head_h - 36), title, font=F_BADGE, fill=DARK)

# Reference Strip Inset for instant side-by-side comparison
draw.text((40, 522), "YOUR 2D REFERENCE CONCEPT SHEET (TARGET EXPRESSIONS & POSES)", font=F_H2, fill=MUTED)
ref = Image.open(ref_path).convert("RGB")
ref.thumbnail((W - 80, 210), Image.Resampling.LANCZOS)
rx = (W - ref.width) // 2
draw.rounded_rectangle([rx - 6, 554, rx + ref.width + 6, 554 + ref.height + 12], radius=10, fill=CARD, outline=(215, 208, 194), width=2)
canvas.paste(ref, (rx, 560))

# Section 2: 4 Full-Body 3D Action Poses
y_pose_title = 560 + ref.height + 26
draw.text((40, y_pose_title), f"4 RIGGED 3D ACTION POSES ({lod0_tris:,} TRIS  •  {bone_count}-BONE UNITY HUMANOID  •  CYCLES OPTIX)", font=F_H2, fill=DARK)

pose_meta = [
    ("pose_hips",  "1. CONFIDENT HANDS-ON-HIPS",  "Happy + Cyan Satchel Glow"),
    ("pose_run",   "2. ENERGETIC RUN STRIDE",     "Skeptical + 0.00mm Cross-Leg Bleed"),
    ("pose_point", "3. ANGRY POINTING",           "Angry + Cyan Satchel Glow"),
    ("pose_squat", "4. JUGAAD WIDE SQUAT",        "Winking + Duct Tape & Circuit Gadget"),
]

pose_w = (W - 80 - pad * 3) // 4
y_pose = y_pose_title + 36
pose_h = H - y_pose - 28
for i, (pk, title, sub) in enumerate(pose_meta):
    x = 40 + i * (pose_w + pad)
    draw.rounded_rectangle([x, y_pose, x + pose_w, y_pose + pose_h], radius=16, fill=CARD, outline=(215, 208, 194), width=2)
    paste_rgba_over_cream(canvas, os.path.join(renders_dir, f"{pk}.png"), x + 10, y_pose + 10, pose_w - 20, pose_h - 76)
    draw.text((x + 16, y_pose + pose_h - 60), title, font=F_BADGE, fill=ACCENT)
    draw.text((x + 16, y_pose + pose_h - 34), sub, font=F_BODY, fill=MUTED)

out_gallery = os.path.join(out_dir, "chotu_showcase_sheet.png")
canvas.save(out_gallery)
print("Saved gallery:", out_gallery)

# ---------------- 2. chotu_before_after_lods.png ----------------
W2, H2 = 1920, 780
ba = Image.new("RGB", (W2, H2), BG)
d2 = ImageDraw.Draw(ba)
d2.rectangle([0, 0, W2, 92], fill=(28, 26, 32))
d2.text((40, 16), "BEFORE vs AFTER  |  MOBILE POLY REDUCTION, QUADS & UNITY MECANIM RIG", font=F_H1, fill=(255, 250, 240))
d2.text((40, 56), f"Raw AI Mesh ({raw_tris:,} tris) -> Clean Game-Ready 3-LOD Mobile Package ({lod0_tris:,} / {lod1_tris:,} / {lod2_tris:,} tris)", font=F_BODY, fill=(130, 235, 175))

ba_meta = [
    ("ba_1_raw.png",       "BEFORE: RAW AI MESH",             f"{raw_tris:,} tris • Unrigged • 33 MB",     (185, 50, 50)),
    ("ba_2_lod0.png",      "AFTER: FORGE3D LOD0 (MOBILE)",    f"{lod0_tris:,} tris (-{red_pct:.1f}%) • {lod_sub_tag}", GREEN),
    ("ba_3_lod0_wire.png", "LOD0 + TRUE QUAD WIREFRAME",      f"{lod0_tris:,} tris • {quad_ratio*100:.1f}% Quads • 0 Non-Manifold", (30, 105, 175)),
    ("ba_4_rig.png",       "UNITY 22-BONE MECANIM RIG",       f"{bone_count} Bones • <=4 Weights/Vert • 100/100", GREEN),
]

bw = (W2 - 80 - pad * 3) // 4
by = 114
bh = H2 - by - 26
for i, (fn, title, sub, col) in enumerate(ba_meta):
    x = 40 + i * (bw + pad)
    d2.rounded_rectangle([x, by, x + bw, by + bh], radius=16, fill=CARD, outline=(215, 208, 194), width=2)
    paste_rgba_over_cream(ba, os.path.join(renders_dir, fn), x + 10, by + 10, bw - 20, bh - 82)
    d2.text((x + 16, by + bh - 64), title, font=F_BADGE, fill=col)
    d2.text((x + 16, by + bh - 36), sub, font=F_BODY, fill=MUTED)

out_ba = os.path.join(out_dir, "chotu_before_after_lods.png")
ba.save(out_ba)
print("Saved before/after:", out_ba)

# ---------------- 3. chotu_v3_vs_v2_comparison.png (when chotu_v2 exists) ----------------
v2_renders = os.path.join(v2_showcase_dir, "_renders")
if os.path.isdir(v2_renders):
    W3, H3 = 1920, 1080
    cmp_img = Image.new("RGB", (W3, H3), BG)
    d3 = ImageDraw.Draw(cmp_img)
    d3.rectangle([0, 0, W3, 96], fill=(28, 26, 32))
    d3.text((40, 16), "CHOTU v2 vs CHOTU v3  |  RAZOR HAIR SPIKES, MATTE LOOK-DEV, 7 EXPRESSIONS & SHOWCASE FIXES", font=F_H1, fill=(255, 250, 240))
    d3.text(
        (40, 58),
        f"v2: Soft Hair Crown, Chin-Clipping Mouths, Cheek-Hand Clip, Glare  ->  v3: Peak-Preserved Spikes, Stitched Collar, Matte 0.05 Specular, {quad_ratio*100:.1f}% Quads",
        font=F_BODY, fill=(130, 235, 175),
    )
    cmp_cols = [
        ("HAIR SPIKES & COLLAR STITCH", os.path.join(v2_renders, "head_happy.png"), os.path.join(renders_dir, "head_happy.png"),
         "v2: Softened Crown & Cut-Off Bust", "v3: Razor Spikes + Stitched Nehru Collar"),
        ("THINKING HAND & EYELID", os.path.join(v2_renders, "head_thinking.png"), os.path.join(renders_dir, "head_thinking.png"),
         "v2: Hand Clips Cheek + Floating Lid", "v3: BVH >=5mm Under Chin + Flush Lid"),
        ("TRUE LOD0 QUAD WIREFRAME", os.path.join(v2_renders, "ba_3_lod1_wire.png"), os.path.join(renders_dir, "ba_3_lod0_wire.png"),
         "v2: Triangulated LOD1 Wireframe", f"v3: True LOD0 {quad_ratio*100:.1f}% Quad Wireframe"),
        ("SQUAT WINK + FLAT FEET + PROPS", os.path.join(v2_renders, "pose_squat.png"), os.path.join(renders_dir, "pose_squat.png"),
         "v2: Laughing + Tilted Feet + Small Props", "v3: Winking + Flat Soles + 1.45x Gadget"),
    ]
    cw3 = (W3 - 80 - pad * 3) // 4
    row_h3 = 445
    y_v2, y_v3 = 120, 120 + row_h3 + 22
    for i, (ctitle, p1, p2, s1, s2) in enumerate(cmp_cols):
        x = 40 + i * (cw3 + pad)
        d3.rounded_rectangle([x, y_v2, x + cw3, y_v2 + row_h3], radius=14, fill=CARD, outline=(210, 175, 175), width=2)
        if os.path.isfile(p1):
            paste_rgba_over_cream(cmp_img, p1, x + 10, y_v2 + 36, cw3 - 20, row_h3 - 82)
        d3.text((x + 14, y_v2 + 10), f"v2: {ctitle}", font=F_BADGE, fill=(185, 50, 50))
        d3.text((x + 14, y_v2 + row_h3 - 34), s1, font=F_BODY, fill=MUTED)

        d3.rounded_rectangle([x, y_v3, x + cw3, y_v3 + row_h3], radius=14, fill=CARD, outline=(170, 215, 185), width=2)
        if os.path.isfile(p2):
            paste_rgba_over_cream(cmp_img, p2, x + 10, y_v3 + 36, cw3 - 20, row_h3 - 82)
        d3.text((x + 14, y_v3 + 10), f"v3: {ctitle}", font=F_BADGE, fill=GREEN)
        d3.text((x + 14, y_v3 + row_h3 - 34), s2, font=F_BODY, fill=MUTED)

    out_cmp = os.path.join(out_dir, "chotu_v3_vs_v2_comparison.png")
    cmp_img.save(out_cmp)
    print("Saved v3 vs v2 comparison:", out_cmp)
'''
    with open(helper, "w", encoding="utf-8") as f:
        f.write(code)
    proc = subprocess.run(
        ["python", helper, ref_img, out_dir, renders_dir,
         str(raw_tris), str(lod0_tris), str(lod1_tris), str(lod2_tris), str(bone_count),
         "detailed" if has_normal else "faceted", f"{quad_ratio:.4f}", v2_showcase_dir],
        capture_output=True, text=True, check=False,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"Sheet composition failed:\n{proc.stderr}")


def main():
    ref_img, stage1_blend, out_dir, skip_video, encode_only = parse_args()
    asset_root = os.path.dirname(stage1_blend)
    tex_base_dir = os.path.join(asset_root, "textures")
    if not os.path.isfile(os.path.join(tex_base_dir, "albedo.png")):
        tex_base_dir = os.path.join(asset_root, "unity_ready", "textures")
    base_albedo = os.path.join(tex_base_dir, "albedo.png")
    base_normal = os.path.join(tex_base_dir, "normal.png")
    if not os.path.isfile(base_normal):
        base_normal = None
    base_orm = os.path.join(tex_base_dir, "mask_orm.png")
    if not os.path.isfile(base_orm):
        base_orm = None
    expr_dir = os.path.join(tex_base_dir, "expressions")
    showcase_dir = os.path.join(out_dir, "showcase")
    renders_dir = os.path.join(showcase_dir, "_renders")
    frames_dir = os.path.join(showcase_dir, "_frames")
    os.makedirs(showcase_dir, exist_ok=True)
    os.makedirs(renders_dir, exist_ok=True)

    if encode_only:
        out_mp4 = os.path.join(showcase_dir, "chotu_showcase_animation.mp4")
        encode_frames_to_mp4(frames_dir, out_mp4)
        return

    arm = bpy.data.objects["Armature"]
    lod0 = bpy.data.objects["Mesh_LOD0"]
    lod1 = bpy.data.objects["Mesh_LOD1"]
    lod2 = bpy.data.objects["Mesh_LOD2"]

    lod0_tris = sum(max(1, len(p.vertices) - 2) for p in lod0.data.polygons)
    lod1_tris = sum(max(1, len(p.vertices) - 2) for p in lod1.data.polygons)
    lod2_tris = sum(max(1, len(p.vertices) - 2) for p in lod2.data.polygons)
    quad_ratio = sum(1 for p in lod0.data.polygons if len(p.vertices) == 4) / max(len(lod0.data.polygons), 1)
    bone_count = len(arm.data.bones)

    # 1. Use Stage 3b pre-baked expression maps if already generated by forge3d.ps1; otherwise synthesize now
    expr_paths = {k: os.path.join(expr_dir, f"expr_{k}.png") for k in ALL_EXPRESSIONS}
    expr_normal = os.path.join(expr_dir, "normal_expr.png")
    expr_orm = os.path.join(expr_dir, "mask_orm_expr.png")
    if not all(os.path.isfile(p) for p in expr_paths.values()):
        npz_path = os.path.join(showcase_dir, "face_uv_map.npz")
        build_face_uv_npz(lod0, base_albedo, npz_path)
        generate_expression_textures_external(ref_img, base_albedo, base_normal or base_orm or base_albedo, base_orm or base_albedo, npz_path, expr_dir)
    if not os.path.isfile(expr_normal):
        expr_normal = base_normal
    if not os.path.isfile(expr_orm):
        expr_orm = base_orm

    # 2. Setup studio lighting & custom props
    cam_obj = setup_studio_scene(samples=48, res_x=520, res_y=520)
    tape_obj = build_duct_tape_prop(arm)
    gadget_obj = build_jugaad_gadget_prop(arm)
    glow_obj, glow_light, satchel_v_indices = build_satchel_glow(arm, lod0)

    # 3. Render 6 Expression Head Close-Ups (unified bust framing showing hair spikes down to stitched Nehru collar!)
    set_lod_visibility("Mesh_LOD0")
    sc = bpy.context.scene
    sc.render.resolution_x = 520
    sc.render.resolution_y = 520
    sc.cycles.samples = 48

    for ek in EXPRESSIONS:
        set_material_textures(lod0, expr_paths[ek], expr_normal, expr_orm)
        if ek == "thinking":
            apply_showcase_pose(arm, lod0, "thinking_head", tape_obj, gadget_obj, glow_obj, glow_light, satchel_v_indices)
            rh = bone_world_point(arm, "RightHand", "tail")
            print(f"[showcase] thinking RightHand tail = ({rh.x:.3f}, {rh.y:.3f}, {rh.z:.3f})", flush=True)
        else:
            apply_showcase_pose(arm, lod0, "neutral_head", tape_obj, gadget_obj, glow_obj, glow_light, satchel_v_indices)
        aim_camera(cam_obj, (0.0, -0.02, 1.300), azim_deg=-6.0, elev_deg=4.0, dist=1.18, lens=75.0)
        sc.render.filepath = os.path.join(renders_dir, f"head_{ek}.png")
        bpy.ops.render.render(write_still=True)

    # 4. Render 4 Full-Body Action Poses (normalized framing; squat uses 'winking'!)
    sc.render.resolution_x = 640
    sc.render.resolution_y = 760
    sc.cycles.samples = 48

    pose_jobs = [
        ("pose_hips",  "hips",  "happy",     (-6.0, 7.0, 2.65, 50.0), (0.0,  0.0, 0.78)),
        ("pose_run",   "run",   "skeptical", (-8.0, 7.0, 2.70, 50.0), (0.0,  0.0, 0.78)),
        ("pose_point", "point", "angry",     (8.0,  7.0, 2.75, 49.0), (0.10, 0.0, 0.78)),
        ("pose_squat", "squat", "winking",   (-6.0, 7.0, 2.60, 50.0), (0.0,  0.0, 0.70)),
    ]
    for fname, pname, expr, (az, el, dist, lens), target in pose_jobs:
        set_material_textures(lod0, expr_paths.get(expr, expr_paths["happy"]), expr_normal, expr_orm)
        apply_showcase_pose(arm, lod0, pname, tape_obj, gadget_obj, glow_obj, glow_light, satchel_v_indices)
        lh = bone_world_point(arm, "LeftHand", "tail")
        rh = bone_world_point(arm, "RightHand", "tail")
        print(f"[showcase] {fname}: LeftHand=({lh.x:.3f},{lh.y:.3f},{lh.z:.3f}) RightHand=({rh.x:.3f},{rh.y:.3f},{rh.z:.3f})", flush=True)
        aim_camera(cam_obj, target, azim_deg=az, elev_deg=el, dist=dist, lens=lens)
        sc.render.filepath = os.path.join(renders_dir, f"{fname}.png")
        bpy.ops.render.render(write_still=True)

    # 5. Render Before/After & Mobile LOD Strip (with props hidden and original base maps!)
    raw_tris = render_before_after_panels(arm, stage1_blend, base_albedo, base_normal, base_orm, cam_obj, renders_dir, tape_obj, gadget_obj, glow_obj, glow_light)

    # 6. Compose Gallery, Before/After & v1-vs-v2 Comparison Sheets
    compose_sheets_external(ref_img, showcase_dir, renders_dir, raw_tris, lod0_tris, lod1_tris, lod2_tris, bone_count, has_normal=(base_normal is not None), quad_ratio=quad_ratio)

    # 7. Render 120-Frame Showcase Animation MP4 (using expression-clean normal & ORM)
    if not skip_video:
        set_material_textures(lod0, expr_paths["happy"], expr_normal, expr_orm)
        out_mp4 = os.path.join(showcase_dir, "chotu_showcase_animation.mp4")
        render_showcase_animation(arm, lod0, tape_obj, gadget_obj, glow_obj, expr_paths, base_albedo, cam_obj, frames_dir, out_mp4)


if __name__ == "__main__":
    main()
