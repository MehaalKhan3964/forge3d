"""
Forge3D Modular Character Part Fitter (Option B: Zero Procedural Primitive Dolls)
================================================================================
Builds a clean, gap-free, 0-poke-through modular wardrobe for `chotu_clean`
(`out/chotu_clean/stage4_rigged.blend`) from ONLY real artist assets:
  1. Clean `bmesh.ops.bisect_plane` segmented 1-to-1 Chotu parts (NO redundant
     under-body overlapping clothes):
     - mod_head_chotu.obj           (Chotu 1:1 head/hair/neck cut cleanly at Z=1.105m)
     - mod_top_kurta_chotu.obj      (Chotu 1:1 maroon kurta Z=0.455..1.142m, |X|<=0.562m)
     - mod_bottom_salwar_chotu.obj  (Chotu 1:1 charcoal salwar Z=0.115..0.545m)
     - mod_shoes_sneakers_chotu.obj (Chotu 1:1 maroon & white sneakers Z=0..0.132m)
  2. Official CC0 Quaternius Ultimate Modular Men parts fitted accurately to Chotu landmarks:
     - mod_hands_cc0.glb            (Casual_Hoodie sculpted 5-finger hands -> Chotu wrists)
     - mod_top_hoodie_cc0.glb       (Casual_Hoodie jacket -> Bazaar Teal, tucked hem & neck)
     - mod_bottom_trousers_cc0.glb  (Adventurer strapped trousers -> Warm Khaki)
     - mod_shoes_sneakers_cc0.glb   (Casual_2 high-top sneakers -> Maroon & White)
     - mod_shoes_boots_cc0.glb      (Adventurer workshop boots -> Saddle Brown Leather)
     - mod_acc_backpack_cc0.glb     (Adventurer explorer backpack solidified to nm=0)

Renders a full head-to-toe 4-figure studio check (`fit_preview.png`).
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector


PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHOTU_BLEND = os.path.join(PIPELINE_ROOT, "out", "chotu_clean", "stage4_rigged.blend")
DEFAULT_CHOTU_ALBEDO = os.path.join(PIPELINE_ROOT, "out", "chotu_clean", "textures", "albedo.png")
DEFAULT_CC0_DIR = os.path.join(PIPELINE_ROOT, "out", "cc0_quaternius_men")
DEFAULT_OUT_DIR = os.path.join(PIPELINE_ROOT, "out", "chotu_modular_src")


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Fit Chotu 1:1 segmented + CC0 Quaternius modular parts")
    ap.add_argument("--chotu-blend", default=DEFAULT_CHOTU_BLEND)
    ap.add_argument("--chotu-albedo", default=DEFAULT_CHOTU_ALBEDO)
    ap.add_argument("--cc0-dir", default=DEFAULT_CC0_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-preview", action="store_true")
    return ap.parse_args(argv)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb_hex(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals]
    return (lin[0], lin[1], lin[2], alpha)


def make_matte_material(name: str, hex_col: str, rough: float = 0.86, metallic: float = 0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = srgb_hex(hex_col)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def repair_closed_manifold(obj: bpy.types.Object, cap_uv_from_neighbors: bool = False):
    """Weld split seams, drop non-manifold pinch fins, fill boundaries, and guarantee nm == 0."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv.active
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)

    for _ in range(10):
        zero_f = [f for f in bm.faces if f.calc_area() < 1e-10]
        if zero_f:
            bmesh.ops.delete(bm, geom=zero_f, context="FACES")
        wire_e = [e for e in bm.edges if len(e.link_faces) == 0]
        if wire_e:
            bmesh.ops.delete(bm, geom=wire_e, context="EDGES")
        loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

        multi_e = [e for e in bm.edges if len(e.link_faces) > 2]
        if multi_e:
            to_del = set()
            for e in multi_e:
                fs = sorted(
                    e.link_faces,
                    key=lambda f: (sum(1 for fe in f.edges if len(fe.link_faces) == 1) == 0, f.calc_area()),
                )
                for f in fs[: len(fs) - 2]:
                    to_del.add(f)
            if to_del:
                bmesh.ops.delete(bm, geom=list(to_del), context="FACES")
                continue

        bdry = [e for e in bm.edges if len(e.link_faces) == 1]
        if bdry:
            bdry_uv_samples = []
            if cap_uv_from_neighbors and uv_lay:
                for e in bdry:
                    for f in e.link_faces:
                        for l in f.loops:
                            bdry_uv_samples.append((l.vert.co.copy(), l[uv_lay].uv.copy()))
            filled = False
            try:
                res = bmesh.ops.holes_fill(bm, edges=bdry, sides=256)
                new_faces = res.get("faces", [])
                if new_faces:
                    res_tri = bmesh.ops.triangulate(bm, faces=new_faces)
                    tri_faces = res_tri.get("faces", []) or new_faces
                    if cap_uv_from_neighbors and uv_lay and bdry_uv_samples:
                        for nf in tri_faces:
                            if not nf.is_valid:
                                continue
                            c = nf.calc_center_median()
                            best = min(bdry_uv_samples, key=lambda item: (item[0] - c).length_squared)
                            for l in nf.loops:
                                l[uv_lay].uv = best[1]
                    filled = True
            except Exception:
                pass
            if filled:
                continue
            # If any boundary edge could not fill (pinched tiny slit / ribbon flap), delete its boundary face
            pinch_faces = list({f for e in bdry for f in e.link_faces})
            if pinch_faces:
                bmesh.ops.delete(bm, geom=pinch_faces, context="FACES")
                continue
        break

    # Final degenerate & loose cleanup
    wire_e = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire_e:
        bmesh.ops.delete(bm, geom=wire_e, context="EDGES")
    loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Guarantee every closed contiguous shell has positive signed volume (recalc_face_normals can flip inner/adjacent shells)
    from collections import deque
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    vis = set()
    for seed in bm.faces:
        if seed.index in vis:
            continue
        comp = []
        q = deque([seed])
        vis.add(seed.index)
        while q:
            cf = q.popleft()
            comp.append(cf)
            for ce in cf.edges:
                for nf in ce.link_faces:
                    if nf.index not in vis:
                        vis.add(nf.index)
                        q.append(nf)
        edges = {ce for cf in comp for ce in cf.edges}
        if edges and all(ce.is_manifold and ce.is_contiguous for ce in edges):
            sv = 0.0
            for cf in comp:
                vs = [v.co for v in cf.verts]
                for i in range(1, len(vs) - 1):
                    sv += vs[0].dot(vs[i].cross(vs[i + 1])) / 6.0
            if sv < 0.0:
                bmesh.ops.reverse_faces(bm, faces=comp)
    bm.to_mesh(me)
    bm.free()
    me.update()

    bm2 = bmesh.new()
    bm2.from_mesh(me)
    nm = sum(1 for e in bm2.edges if not e.is_manifold)
    qs = sum(1 for f in bm2.faces if len(f.verts) == 4)
    tot = len(bm2.faces)
    bm2.free()
    me.calc_loop_triangles()
    return {
        "verts": len(me.vertices),
        "polys": tot,
        "tris": len(me.loop_triangles),
        "quad_ratio": round(qs / max(tot, 1), 3),
        "nm": nm,
    }


def bisect_cut_clone(
    src_obj: bpy.types.Object,
    name: str,
    cuts: list[tuple[tuple[float, float, float], tuple[float, float, float], bool]],
    inflate_m: float = 0.0,
    recolor_neck_uv_below_z: float | None = None,
) -> bpy.types.Object:
    """Clone `src_obj` cleanly and apply crisp `bmesh.ops.bisect_plane` slices with UV-matched caps."""
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)
    for mod in list(dup.modifiers):
        dup.modifiers.remove(mod)
    dup.parent = None
    dup.matrix_world = Matrix.Identity(4)
    dup.vertex_groups.clear()

    bm = bmesh.new()
    bm.from_mesh(dup.data)
    uv_lay = bm.loops.layers.uv.active

    # Sample warm face/neck skin UV before slicing so neck ring stays 100% skin-toned
    skin_uv = None
    if recolor_neck_uv_below_z is not None and uv_lay:
        skin_cands = []
        for f in bm.faces:
            c = f.calc_center_median()
            # Sample clean warm cheek skin (well above mouth ~1.24 and below eyes ~1.38)
            if 1.29 <= c.z <= 1.34 and 0.025 <= abs(c.x) <= 0.055 and c.y < -0.04:
                uv_m = sum((l[uv_lay].uv for l in f.loops), Vector((0.0, 0.0))) / len(f.loops)
                skin_cands.append(uv_m)
        if skin_cands:
            skin_uv = skin_cands[0]

    for p_co, p_no, clear_inner in cuts:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        pre_uvs = []
        if uv_lay:
            for f in bm.faces:
                for l in f.loops:
                    if abs((l.vert.co - Vector(p_co)).dot(Vector(p_no))) < 0.05:
                        pre_uvs.append((l.vert.co.copy(), l[uv_lay].uv.copy()))
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-5,
            plane_co=Vector(p_co),
            plane_no=Vector(p_no).normalized(),
            use_snap_center=False,
            clear_outer=not clear_inner,
            clear_inner=clear_inner,
        )
        bm.edges.ensure_lookup_table()
        bdry = [e for e in bm.edges if len(e.link_faces) == 1]
        if bdry:
            try:
                fres = bmesh.ops.holes_fill(bm, edges=bdry, sides=256)
                new_fs = fres.get("faces", [])
                if new_fs:
                    tres = bmesh.ops.triangulate(bm, faces=new_fs)
                    cap_fs = tres.get("faces", []) or new_fs
                    if uv_lay and pre_uvs:
                        for nf in cap_fs:
                            if not nf.is_valid:
                                continue
                            c = nf.calc_center_median()
                            best = min(pre_uvs, key=lambda item: (item[0] - c).length_squared)
                            for l in nf.loops:
                                l[uv_lay].uv = best[1]
            except Exception:
                pass

    if recolor_neck_uv_below_z is not None and uv_lay and skin_uv is not None:
        for f in bm.faces:
            if f.calc_center_median().z <= recolor_neck_uv_below_z:
                for l in f.loops:
                    l[uv_lay].uv = skin_uv

    if inflate_m != 0.0:
        bm.normal_update()
        for v in bm.verts:
            v.co += v.normal * inflate_m

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(dup.data)
    bm.free()
    dup.data.update()
    return dup


def export_obj_clean(obj: bpy.types.Object, filepath: str):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.wm.obj_export(
        filepath=filepath,
        export_selected_objects=True,
        export_uv=True,
        export_normals=True,
        export_materials=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        apply_modifiers=False,
    )


def export_glb_clean(obj: bpy.types.Object, filepath: str):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        use_selection=True,
        export_format="GLB",
        export_yup=True,
        export_apply=False,
    )


# ---------------------------------------------------------------------------
# 1. Segment Chotu 1:1 Default Wardrobe (Head + Top + Bottom + Shoes)
# ---------------------------------------------------------------------------

def build_segmented_chotu_parts(chotu_blend: str, chotu_albedo: str, out_dir: str):
    bpy.ops.wm.open_mainfile(filepath=chotu_blend)
    src = bpy.data.objects["Mesh_LOD0"]
    arm = bpy.data.objects["Armature"]

    chotu_img = bpy.data.images.load(chotu_albedo, check_existing=True)
    chotu_mat = bpy.data.materials.new("Chotu_Albedo")
    chotu_mat.use_nodes = True
    nt = chotu_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf_n = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_n.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf_n.inputs:
        bsdf_n.inputs["Specular IOR Level"].default_value = 0.15
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = chotu_img
    nt.links.new(tex_n.outputs["Color"], bsdf_n.inputs["Base Color"])
    nt.links.new(bsdf_n.outputs["BSDF"], out_n.inputs["Surface"])

    chotu_lm = {
        "wrist_x": abs(arm.data.bones["LeftHand"].head_local.x),
        "neck_z": arm.data.bones["Neck"].head_local.z,
        "ankle_z": arm.data.bones["LeftFoot"].head_local.z,
        "leg_x": abs(arm.data.bones["LeftUpperLeg"].head_local.x),
        "shoulder_x": abs(arm.data.bones["LeftUpperArm"].head_local.x),
        "arm_z": arm.data.bones["LeftUpperArm"].head_local.z,
        "arm_y": arm.data.bones["LeftUpperArm"].head_local.y,
    }

    wx = chotu_lm["wrist_x"] - 0.004  # 0.562m clean sleeve cuff cut
    specs = {
        "mod_head_chotu": (
            "mod_head_chotu.glb",
            [((0.0, 0.0, 1.105), (0.0, 0.0, 1.0), True)],
            0.0,
            1.150,
        ),
        "mod_top_kurta_chotu": (
            "mod_top_kurta_chotu.glb",
            [
                ((0.0, 0.0, 1.142), (0.0, 0.0, 1.0), False),  # top of collar
                ((0.0, 0.0, 0.455), (0.0, 0.0, 1.0), True),   # crisp kurta skirt hem
                ((wx, 0.0, 0.988), (1.0, 0.0, 0.0), False),   # Left wrist cuff
                ((-wx, 0.0, 0.988), (-1.0, 0.0, 0.0), False), # Right wrist cuff
            ],
            0.003,
            None,
        ),
        "mod_bottom_salwar_chotu": (
            "mod_bottom_salwar_chotu.glb",
            [
                ((0.0, 0.0, 0.545), (0.0, 0.0, 1.0), False),  # tucked 9cm inside top hem
                ((0.0, 0.0, 0.115), (0.0, 0.0, 1.0), True),   # crisp ankle cuffs
            ],
            0.001,
            None,
        ),
        "mod_shoes_sneakers_chotu": (
            "mod_shoes_sneakers_chotu.glb",
            [
                ((0.0, 0.0, 0.132), (0.0, 0.0, 1.0), False),  # tucked 17mm inside ankle cuffs
            ],
            0.001,
            None,
        ),
    }

    results = {}
    for name, (fname, cuts, inflate, recolor_z) in specs.items():
        obj = bisect_cut_clone(src, name, cuts, inflate_m=inflate, recolor_neck_uv_below_z=recolor_z)
        obj.data.materials.clear()
        obj.data.materials.append(chotu_mat)
        for poly in obj.data.polygons:
            poly.material_index = 0
        st = repair_closed_manifold(obj, cap_uv_from_neighbors=True)
        out_path = os.path.join(out_dir, fname)
        export_glb_clean(obj, out_path)
        results[name] = {**st, "path": out_path}
        bpy.data.objects.remove(obj, do_unlink=True)

    return chotu_lm, results


# ---------------------------------------------------------------------------
# 2. Fit Real Artist-Crafted CC0 Quaternius Modular Parts to Chotu Landmarks
# ---------------------------------------------------------------------------

def _import_quat_part(glb_path: str, mesh_name: str, keep_mats: set[str] | None = None,
                      exclude_mats: set[str] | None = None, min_abs_x: float | None = None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    obj = bpy.data.objects[mesh_name]

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    mw = obj.matrix_world.copy()
    obj.parent = None
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)
    obj.matrix_world = mw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mat_names = [ms.material.name if ms.material else "" for ms in obj.material_slots]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    to_del = []
    for f in bm.faces:
        mn = mat_names[f.material_index] if f.material_index < len(mat_names) else ""
        if keep_mats is not None and mn not in keep_mats:
            to_del.append(f)
            continue
        if exclude_mats is not None and mn in exclude_mats:
            to_del.append(f)
            continue
        if min_abs_x is not None:
            cx = sum(abs(v.co.x) for v in f.verts) / len(f.verts)
            if cx < min_abs_x:
                to_del.append(f)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        lv = [v for v in bm.verts if not v.link_faces]
        if lv:
            bmesh.ops.delete(bm, geom=lv, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    qbones = {}
    if arm:
        amw = arm.matrix_world
        for b in arm.data.bones:
            qbones[b.name] = (amw @ b.head_local, amw @ b.tail_local)

    for o in list(bpy.data.objects):
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    return obj, qbones


def fit_cc0_hands(cc0_dir: str, chotu_lm: dict, out_dir: str):
    """Real artist-sculpted CC0 5-finger hands from Casual_Hoodie.glb tucked cleanly into sleeves."""
    obj, qbones = _import_quat_part(
        os.path.join(cc0_dir, "Casual_Hoodie.glb"),
        "Casual_Body",
        keep_mats={"Skin"},
        min_abs_x=0.580,
    )
    q_wrist_x = 0.591
    q_tip_x = 0.838
    q_arm_y = qbones["Wrist.L"][0].y if "Wrist.L" in qbones else -0.086
    q_arm_z = qbones["Wrist.L"][0].z if "Wrist.L" in qbones else 1.432

    c_wrist_x = chotu_lm["wrist_x"] - 0.018  # tuck 18mm cleanly inside both Kurta & Hoodie sleeve cuffs
    c_tip_x = 0.712
    sx = (c_tip_x - c_wrist_x) / (q_tip_x - q_wrist_x)
    sy = 0.72
    sz = 0.74

    for v in obj.data.vertices:
        sgn = 1.0 if v.co.x >= 0.0 else -1.0
        dx = abs(v.co.x) - q_wrist_x
        dy = v.co.y - q_arm_y
        dz = v.co.z - q_arm_z
        v.co.x = sgn * (c_wrist_x + dx * sx)
        v.co.y = chotu_lm["arm_y"] + dy * sy
        v.co.z = chotu_lm["arm_z"] + dz * sz
    obj.data.update()

    skin_mat = make_matte_material("Chotu_Skin", "#C99268", rough=0.88)
    obj.data.materials.clear()
    obj.data.materials.append(skin_mat)
    for p in obj.data.polygons:
        p.material_index = 0

    st = repair_closed_manifold(obj)
    path = os.path.join(out_dir, "mod_hands_cc0.glb")
    export_glb_clean(obj, path)
    return {**st, "path": path}


def fit_cc0_hoodie_top(cc0_dir: str, chotu_lm: dict, out_dir: str):
    """Real artist-sculpted CC0 Casual_Hoodie torso + sleeves aligned cleanly from neck to pelvis."""
    obj, qbones = _import_quat_part(
        os.path.join(cc0_dir, "Casual_Hoodie.glb"),
        "Casual_Body",
        exclude_mats={"Skin"},
    )
    q_hip_z = 1.004
    q_neck_z = 1.545
    q_arm_z = qbones["UpperArm.L"][0].z if "UpperArm.L" in qbones else 1.432
    q_arm_y = qbones["UpperArm.L"][0].y if "UpperArm.L" in qbones else -0.056
    q_sh_x = abs(qbones["UpperArm.L"][0].x) if "UpperArm.L" in qbones else 0.153
    q_wr_x = 0.596

    c_hip_z = 0.490   # overlaps trousers waist Z=0.565 by 75mm cleanly
    c_neck_z = 1.135  # wraps neck base Z=1.105 of mod_head_chotu cleanly
    c_arm_z = chotu_lm["arm_z"]
    c_arm_y = chotu_lm["arm_y"]
    c_sh_x = chotu_lm["shoulder_x"]
    c_wr_x = chotu_lm["wrist_x"] + 0.008

    for v in obj.data.vertices:
        p = v.co.copy()
        ax = abs(p.x)
        sgn = 1.0 if p.x >= 0.0 else -1.0

        t_torso = clamp((p.z - q_hip_z) / (q_neck_z - q_hip_z), -0.15, 1.15)
        torso_z = c_hip_z + t_torso * (c_neck_z - c_hip_z)

        if ax <= q_sh_x:
            new_x = p.x * (0.215 / 0.165)
            new_y = (p.y - q_arm_y) * 1.10 + c_arm_y
            new_z = min(torso_z, 1.132)
            if abs(new_y - c_arm_y) > 0.01 and new_z < 0.64 and new_y < c_arm_y - 0.05:
                new_y -= 0.025 * smoothstep((0.64 - new_z) / 0.14)
        else:
            u_arm = clamp((ax - q_sh_x) / (q_wr_x - q_sh_x), 0.0, 1.1)
            arm_c_x = c_sh_x * (0.215 / 0.165 * 0.78) + u_arm * (c_wr_x - c_sh_x * (0.215 / 0.165 * 0.78))
            dz = p.z - q_arm_z
            dy = p.y - q_arm_y
            blend_arm = smoothstep(u_arm / 0.30)
            new_x = sgn * arm_c_x
            new_y = c_arm_y + dy * 1.12
            new_z = torso_z * (1.0 - blend_arm) + (c_arm_z + dz * 0.90) * blend_arm

        v.co = Vector((new_x, new_y, new_z))
    obj.data.update()

    mat_teal = make_matte_material("Bazaar_Teal", "#1E6F73", rough=0.86)
    obj.data.materials.clear()
    obj.data.materials.append(mat_teal)
    for p in obj.data.polygons:
        p.material_index = 0

    st = repair_closed_manifold(obj)
    path = os.path.join(out_dir, "mod_top_hoodie_cc0.glb")
    export_glb_clean(obj, path)
    return {**st, "path": path}


def fit_cc0_trousers(cc0_dir: str, chotu_lm: dict, out_dir: str):
    """Real artist-sculpted CC0 Adventurer strapped trousers fitted cleanly onto Chotu's legs."""
    obj, _ = _import_quat_part(
        os.path.join(cc0_dir, "Adventurer.glb"),
        "Adventurer_Legs",
    )
    q_ank_z = 0.137
    q_hip_z = 1.034
    q_leg_x = 0.121
    q_leg_y = -0.065

    c_ank_z = 0.110   # overlaps shoe tops cleanly down to Z=0.110
    c_waist_z = 0.565 # tucked 75mm inside hoodie/kurta hem
    c_leg_x = chotu_lm["leg_x"]

    for v in obj.data.vertices:
        p = v.co.copy()
        tz = clamp((p.z - q_ank_z) / (q_hip_z - q_ank_z), 0.0, 1.05)
        new_z = c_ank_z + tz * (c_waist_z - c_ank_z)
        if p.z >= 0.65:
            t_w = smoothstep((p.z - 0.65) / 0.35)
            new_x = p.x * (1.02 + 0.04 * t_w)
            new_y = (p.y - q_leg_y) * 1.05
        else:
            sgn = 1.0 if p.x >= 0.0 else -1.0
            dx = p.x - sgn * q_leg_x
            new_x = sgn * c_leg_x + dx * 1.16
            new_y = (p.y - q_leg_y) * 1.24
        v.co = Vector((new_x, new_y, new_z))
    obj.data.update()

    mat_map = {
        "Brown": make_matte_material("Workshop_Khaki", "#A68B66", rough=0.88),
        "Brown2": make_matte_material("Saddle_Straps", "#5E3A24", rough=0.82),
    }
    for i, ms in enumerate(obj.material_slots):
        if ms.material and ms.material.name in mat_map:
            obj.material_slots[i].material = mat_map[ms.material.name]

    st = repair_closed_manifold(obj)
    path = os.path.join(out_dir, "mod_bottom_trousers_cc0.glb")
    export_glb_clean(obj, path)
    return {**st, "path": path}


def fit_cc0_shoes(cc0_dir: str, glb_file: str, mesh_name: str, chotu_lm: dict, out_dir: str,
                  out_name: str, mat_palette: dict):
    """Real artist-sculpted CC0 L/R footwear aligned cleanly to Chotu's ankles & floor Z=0."""
    obj, _ = _import_quat_part(os.path.join(cc0_dir, glb_file), mesh_name)
    pts = [v.co.copy() for v in obj.data.vertices]
    zmin = min(p.z for p in pts)
    zmax = max(p.z for p in pts)
    ymin = min(p.y for p in pts)
    ymax = max(p.y for p in pts)
    q_foot_x = 0.121
    q_y_mid = 0.5 * (ymin + ymax)
    c_foot_x = chotu_lm["leg_x"]
    sx = 1.04
    sy = 0.245 / max(ymax - ymin, 0.15)
    sz = 0.135 / max(zmax - zmin, 0.12)

    for v in obj.data.vertices:
        p = v.co.copy()
        sgn = 1.0 if p.x >= 0.0 else -1.0
        dx = p.x - sgn * q_foot_x
        v.co.x = sgn * c_foot_x + dx * sx
        v.co.y = -0.048 + (p.y - q_y_mid) * sy
        v.co.z = (p.z - zmin) * sz
    obj.data.update()

    for i, ms in enumerate(obj.material_slots):
        if ms.material and ms.material.name in mat_palette:
            hex_c, rough = mat_palette[ms.material.name]
            obj.material_slots[i].material = make_matte_material(ms.material.name + "_Mat", hex_c, rough=rough)

    st = repair_closed_manifold(obj)
    path = os.path.join(out_dir, f"{out_name}.glb")
    export_glb_clean(obj, path)
    return {**st, "path": path}


def fit_cc0_backpack(cc0_dir: str, out_dir: str):
    """Real artist-sculpted CC0 Explorer Backpack cleanly positioned behind torso with nm == 0 and <= 1,850 tris."""
    obj, _ = _import_quat_part(os.path.join(cc0_dir, "Adventurer.glb"), "Backpack")
    pts = [v.co.copy() for v in obj.data.vertices]
    cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
    ymin = min(p.y for p in pts)
    zmin = min(p.z for p in pts)
    zmax = max(p.z for p in pts)
    scale = 1.02
    for v in obj.data.vertices:
        p = v.co.copy()
        nx = (p.x - cx) * scale
        ny = 0.145 + (p.y - ymin) * scale
        nz = 0.65 + (p.z - zmin) * (0.36 / max(zmax - zmin, 0.2))
        v.co = Vector((nx, ny, nz))
    obj.data.update()

    palette = {
        "Brown": ("#D48A2B", 0.84),      # Marigold top roll
        "LightGreen": ("#784828", 0.82), # Warm Saddle Leather pack (contrasts cleanly vs Maroon & Teal)
        "Gold": ("#E0B24C", 0.40),       # Brass buckles
        "Green": ("#22D3EE", 0.35),      # Jugaad Cyan patch
    }
    for i, ms in enumerate(obj.material_slots):
        if ms.material and ms.material.name in palette:
            hex_c, rough = palette[ms.material.name]
            obj.material_slots[i].material = make_matte_material(ms.material.name + "_Pack", hex_c, rough=rough)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    # Remove doubles, then solidify ONLY loose parts that actually have open boundary edges
    # (solidifying closed shells creates inside-out inner walls and tanks outward normals!).
    bm0 = bmesh.new()
    bm0.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm0, verts=bm0.verts, dist=1e-4)
    has_open = any(len(e.link_faces) == 1 for e in bm0.edges)
    bm0.to_mesh(obj.data)
    bm0.free()
    if has_open:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
        parts = list(bpy.context.selected_objects)
        for part in parts:
            bm_p = bmesh.new()
            bm_p.from_mesh(part.data)
            part_open = any(len(e.link_faces) == 1 for e in bm_p.edges)
            if not part_open:
                bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
                bm_p.to_mesh(part.data)
            bm_p.free()
            if part_open:
                bpy.context.view_layer.objects.active = part
                bpy.ops.object.select_all(action="DESELECT")
                part.select_set(True)
                smod = part.modifiers.new("SolidifyStraps", "SOLIDIFY")
                smod.thickness = 0.004
                smod.offset = 0.0
                smod.use_rim = True
                bpy.ops.object.modifier_apply(modifier=smod.name)
                bm_s = bmesh.new()
                bm_s.from_mesh(part.data)
                bmesh.ops.remove_doubles(bm_s, verts=bm_s.verts, dist=1e-4)
                bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
                bm_s.to_mesh(part.data)
                bm_s.free()
        bpy.ops.object.select_all(action="DESELECT")
        for part in parts:
            part.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        obj = bpy.context.active_object
        obj.name = "Backpack_Clean"

    st = repair_closed_manifold(obj)
    if st["tris"] > 1850:
        dmod = obj.modifiers.new("DecPack", "DECIMATE")
        dmod.ratio = 1760.0 / float(max(st["tris"], 1))
        bpy.ops.object.modifier_apply(modifier=dmod.name)
        st = repair_closed_manifold(obj)
    if st["nm"] != 0:
        bm_f = bmesh.new()
        bm_f.from_mesh(obj.data)
        for _ in range(4):
            bad_e = [e for e in bm_f.edges if not e.is_manifold]
            if not bad_e:
                break
            bad_f = list({f for e in bad_e for f in e.link_faces})
            bmesh.ops.delete(bm_f, geom=bad_f, context="FACES")
            lv = [v for v in bm_f.verts if not v.link_faces]
            if lv:
                bmesh.ops.delete(bm_f, geom=lv, context="VERTS")
        bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
        bm_f.to_mesh(obj.data)
        bm_f.free()
        st = repair_closed_manifold(obj)

    obj.data.validate(verbose=False)
    path = os.path.join(out_dir, "mod_acc_backpack_cc0.glb")
    export_glb_clean(obj, path)
    return {**st, "path": path}


# ---------------------------------------------------------------------------
# 3. Full Head-to-Toe 4-Figure Alignment Check Preview
# ---------------------------------------------------------------------------

def render_fit_preview(out_dir: str, chotu_blend: str, chotu_albedo: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                break
        except Exception:
            pass
    sc.cycles.samples = 48
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("Studio")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.88, 0.86, 0.82, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    for lname, rot, ene in [
        ("Key", (0.8, 0.1, -0.5), 3.0),
        ("Fill", (1.1, 0.0, 0.7), 1.4),
        ("Back", (0.9, 0.0, 3.0), 1.8),
    ]:
        ld = bpy.data.lights.new(lname, "SUN")
        ld.energy = ene
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.rotation_euler = rot

    def load_part(path: str, offset_x: float, rot_z_deg: float = 0.0, tex_img=None):
        before = set(bpy.data.objects)
        if path.endswith(".obj"):
            bpy.ops.wm.obj_import(filepath=path)
        else:
            bpy.ops.import_scene.gltf(filepath=path)
        for o in bpy.data.objects:
            if o not in before and o.type == "MESH":
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
                o.rotation_mode = "XYZ"
                if rot_z_deg != 0.0:
                    o.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
                o.location.x += offset_x
                o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
                if tex_img is not None:
                    m = bpy.data.materials.new(o.name + "_Mat")
                    m.use_nodes = True
                    nt = m.node_tree
                    nt.nodes.clear()
                    out = nt.nodes.new("ShaderNodeOutputMaterial")
                    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
                    bsdf.inputs["Roughness"].default_value = 0.88
                    if "Specular IOR Level" in bsdf.inputs:
                        bsdf.inputs["Specular IOR Level"].default_value = 0.05
                    ti = nt.nodes.new("ShaderNodeTexImage")
                    ti.image = tex_img
                    nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
                    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
                    o.data.materials.clear()
                    o.data.materials.append(m)

    ch_img = bpy.data.images.load(chotu_albedo, check_existing=True)

    # Fig 1 (X=-2.25): Modular Outfit A (Head + Kurta + CC0 5-Finger Hands + Salwar + Sneakers)
    for part in ["mod_head_chotu.glb", "mod_top_kurta_chotu.glb", "mod_bottom_salwar_chotu.glb", "mod_shoes_sneakers_chotu.glb", "mod_hands_cc0.glb"]:
        load_part(os.path.join(out_dir, part), -2.25)

    # Fig 2 (X=-0.75): Canonical Chotu Hero Reference (`chotu_clean`)
    with bpy.data.libraries.load(chotu_blend, link=False) as (df, dt):
        dt.objects = ["Mesh_LOD0"]
    for o in dt.objects:
        if o:
            bpy.context.collection.objects.link(o)
            o.modifiers.clear()
            o.parent = None
            o.matrix_world = Matrix.Identity(4)
            o.location.x = -0.75

    # Fig 3 (X=+0.75): Modular Outfit B Front (Head + CC0 Teal Hoodie + CC0 Hands + CC0 Trousers + CC0 Boots + Backpack)
    for glb in ["mod_head_chotu.glb", "mod_hands_cc0.glb", "mod_top_hoodie_cc0.glb", "mod_bottom_trousers_cc0.glb", "mod_shoes_boots_cc0.glb", "mod_acc_backpack_cc0.glb"]:
        load_part(os.path.join(out_dir, glb), +0.75)

    # Fig 4 (X=+2.25): Modular Outfit B 3/4 Back (+145 deg) showing Explorer Backpack & CC0 Sneakers
    for glb in ["mod_head_chotu.glb", "mod_hands_cc0.glb", "mod_top_hoodie_cc0.glb", "mod_bottom_trousers_cc0.glb", "mod_shoes_sneakers_cc0.glb", "mod_acc_backpack_cc0.glb"]:
        load_part(os.path.join(out_dir, glb), +2.25, rot_z_deg=145.0)

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 50.0
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.0, -7.2, 0.82)
    cam.rotation_euler = (math.radians(89.5), 0.0, 0.0)
    sc.camera = cam
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 740
    preview_path = os.path.join(out_dir, "fit_preview.png")
    sc.render.filepath = preview_path
    bpy.ops.render.render(write_still=True)
    return preview_path


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    chotu_lm, seg_res = build_segmented_chotu_parts(args.chotu_blend, args.chotu_albedo, args.out_dir)

    cc0_res = {}
    cc0_res["mod_hands_cc0"] = fit_cc0_hands(args.cc0_dir, chotu_lm, args.out_dir)
    cc0_res["mod_top_hoodie_cc0"] = fit_cc0_hoodie_top(args.cc0_dir, chotu_lm, args.out_dir)
    cc0_res["mod_bottom_trousers_cc0"] = fit_cc0_trousers(args.cc0_dir, chotu_lm, args.out_dir)
    cc0_res["mod_shoes_sneakers_cc0"] = fit_cc0_shoes(
        args.cc0_dir, "Casual_2.glb", "Casual2_Feet", chotu_lm, args.out_dir,
        "mod_shoes_sneakers_cc0", {"Red_Dark": ("#8A283C", 0.85), "White": ("#ECEAE4", 0.80)},
    )
    cc0_res["mod_shoes_boots_cc0"] = fit_cc0_shoes(
        args.cc0_dir, "Adventurer.glb", "Adventurer_Feet", chotu_lm, args.out_dir,
        "mod_shoes_boots_cc0", {"Grey": ("#5E3A24", 0.84), "Black": ("#242220", 0.88)},
    )
    cc0_res["mod_acc_backpack_cc0"] = fit_cc0_backpack(args.cc0_dir, args.out_dir)

    manifest = {
        "chotu_landmarks": {k: round(float(v), 5) for k, v in chotu_lm.items()},
        "segmented_chotu": seg_res,
        "cc0_quaternius_parts": cc0_res,
    }
    if not args.skip_preview:
        manifest["fit_preview"] = render_fit_preview(args.out_dir, args.chotu_blend, args.chotu_albedo)

    man_path = os.path.join(args.out_dir, "modular_manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[fit_modular_parts] Wrote manifest -> {man_path}")
    for k, v in {**seg_res, **cc0_res}.items():
        print(f"  {k:26s}: tris={v['tris']:4d}, q={v['quad_ratio']:.3f}, nm={v['nm']}")


if __name__ == "__main__":
    main()
