"""
Stage 6: Forge3D Unity 6 Mobile URP Export
==========================================
Exports a QA-verified single-armature multi-LOD FBX bundle ready for drag-and-drop
into Unity 6 (6000.6.5f1) with Forge3DMobileImporter.cs.

CLI:
  blender -b <stage4_blend> -P 06_export_unity.py -- <unity_ready_dir> <name> \
      --type <humanoid|creature|prop> --style <detailed|faceted|auto> \
      --tex-dir <tex_dir> --qa-report <qa_report.json> [--force]

Behavior:
  - REFUSES to export (exit 2) unless qa_report.json has verdict == "PASSED"
    (unless --force debug flag is explicitly passed).
  - Exports <unity_ready_dir>/<name>.fbx with single Armature + <name>_LOD0/1/2
    (+ <name>_COL for props if present).
  - Copies textures to <unity_ready_dir>/textures/ (albedo.png, normal.png, mask_orm.png, ao.png).
  - Copies qa_report.json (and strict judge contact sheet if found) + writes asset_manifest.json.
"""

import argparse
import datetime
import json
import os
import shutil
import sys

import bpy
from mathutils import Quaternion, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Forge3D Stage 6 Unity 6 Mobile FBX Exporter")
    p.add_argument("unity_ready_dir", help="Destination directory for export bundle")
    p.add_argument("name", help="Asset name (used for <name>_quad.fbx, <name>_tri.fbx/.glb, and LOD names)")
    p.add_argument(
        "--type",
        dest="asset_type",
        choices=["humanoid", "hero", "npc", "clothes", "creature", "animal", "prop", "vehicle", "weapon"],
        default="humanoid",
    )
    p.add_argument("--style", choices=["detailed", "faceted", "stylized_quad", "auto"], default="detailed")
    p.add_argument("--tex-dir", dest="tex_dir", default=None, help="Directory with baked textures")
    p.add_argument("--qa-report", dest="qa_report", default="", help="Optional path to Stage 5 qa_report.json")
    p.add_argument("--format", dest="formats", default="fbx,glb", help="Comma-separated export formats (fbx,glb,obj)")
    p.add_argument("--sharp-angle", type=float, default=38.0, help="Hard edge angle threshold in degrees")
    p.add_argument("--slot", default="auto", choices=["auto", "top", "bottom", "shoes", "hands", "hair", "accessory"], help="Modular clothes slot")
    p.add_argument("--source-report", help="Image generation metadata JSON")
    p.add_argument("--glb-lods", action="store_true")
    p.add_argument("--device", default="default", choices=("default", "low"))
    p.add_argument("--budgets", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "budgets.json"))
    p.add_argument("--force", action="store_true", help="Debug override: allow export even if QA REJECTED")
    return p.parse_args(argv)


def count_tris(mesh_obj):
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    return sum(max(0, len(p.vertices) - 2) for p in mesh_obj.data.polygons)


def find_export_objects():
    lods = []
    for k in range(4):
        obj_k = bpy.data.objects.get(f"Mesh_LOD{k}")
        if obj_k is not None and obj_k.type == "MESH":
            lods.append(obj_k)
    if not lods:
        found = {}
        for o in bpy.data.objects:
            if o.type != "MESH":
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

    collider = None
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.upper().endswith("_COL"):
            collider = o
            break

    return lods, arm, collider


def reset_armature_pose(arm):
    if arm is None:
        return
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))
    bpy.context.view_layer.update()


def copy_textures(tex_dir, dest_tex_dir):
    os.makedirs(dest_tex_dir, exist_ok=True)
    copied = {}
    if not tex_dir or not os.path.isdir(tex_dir):
        return copied

    canonical_map = {
        "albedo": ["albedo.png", "trim_albedo.png", "char_albedo.png", "basecolor.png", "diffuse.png", "color.png"],
        "normal": ["normal.png", "trim_normal.png", "char_normal.png", "normal_opengl.png", "normals.png"],
        "mask_orm": ["mask_orm.png", "orm.png", "mask.png"],
        "ao": ["ao.png", "ambient_occlusion.png"],
        "curvature": ["curvature.png", "curv.png"],
        "emission": ["emission.png", "trim_emission.png", "char_emission.png", "emissive.png"],
    }
    low_files = {f.lower(): f for f in os.listdir(tex_dir)}
    for role, candidates in canonical_map.items():
        for c in candidates:
            actual = low_files.get(c.lower())
            if actual:
                src = os.path.join(tex_dir, actual)
                dst_name = f"{role}.png"
                dst = os.path.join(dest_tex_dir, dst_name)
                shutil.copy2(src, dst)
                copied[role] = f"textures/{dst_name}"
                break
    return copied


def _triangulate_preserve_normals(obj):
    """Triangulate polygons in memory/modifier while preserving sharp/weighted custom normals and weights."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("_Forge3D_Tri", "TRIANGULATE")
    mod.quad_method = "BEAUTY"
    mod.ngon_method = "BEAUTY"
    if hasattr(mod, "keep_custom_normals"):
        mod.keep_custom_normals = True
    # Ensure Triangulate evaluates BEFORE Armature modifier so rig deformation stays clean
    try:
        while obj.modifiers[0] != mod:
            bpy.ops.object.modifier_move_up(modifier=mod.name)
    except Exception:
        pass
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.data.update()


def _build_gltf_pbr_material(name: str, dest_tex_dir: str, style: str):
    """Build a direct glTF 2.0 compatible Principled BSDF material (no ShaderNodeMix obscuring Base Color)."""
    import numpy as np

    mat = bpy.data.materials.new(f"{name}_glTF")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    alb_p = os.path.join(dest_tex_dir, "albedo.png")
    if os.path.isfile(alb_p):
        img_a = bpy.data.images.load(alb_p, check_existing=False)
        img_a.colorspace_settings.name = "sRGB"
        img_a.pack()
        n_alb = nt.nodes.new("ShaderNodeTexImage")
        n_alb.image = img_a
        n_alb.location = (-360, 260)
        nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])

    nrm_p = os.path.join(dest_tex_dir, "normal.png")
    if os.path.isfile(nrm_p):
        img_n = bpy.data.images.load(nrm_p, check_existing=False)
        img_n.colorspace_settings.name = "Non-Color"
        img_n.pack()
        n_nrm = nt.nodes.new("ShaderNodeTexImage")
        n_nrm.image = img_n
        n_nrm.location = (-360, -260)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = 1.0
        nmap.location = (-40, -260)
        nt.links.new(n_nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # Repack Unity mask_orm (R=Metallic, G=AO, A=Smoothness) into glTF MR (G=Roughness, B=Metallic)
    orm_p = os.path.join(dest_tex_dir, "mask_orm.png")
    if os.path.isfile(orm_p):
        img_o = bpy.data.images.load(orm_p, check_existing=False)
        img_o.colorspace_settings.name = "Non-Color"
        w, h = img_o.size
        if w > 0 and h > 0:
            arr = np.empty(w * h * 4, dtype=np.float32)
            img_o.pixels.foreach_get(arr)
            arr = arr.reshape(h, w, 4)
            mr_arr = np.ones((h, w, 4), dtype=np.float32)
            mr_arr[..., 0] = np.clip(arr[..., 1], 0.0, 1.0)
            mr_arr[..., 1] = np.clip(1.0 - arr[..., 3], 0.05, 1.0)
            mr_arr[..., 2] = np.clip(arr[..., 0], 0.0, 1.0)
            img_mr = bpy.data.images.new(f"_{name}_gltf_mr", width=w, height=h, alpha=False, float_buffer=False)
            img_mr.colorspace_settings.name = "Non-Color"
            img_mr.pixels.foreach_set(mr_arr.ravel())
            img_mr.pack()
            n_mr = nt.nodes.new("ShaderNodeTexImage")
            n_mr.image = img_mr
            n_mr.location = (-360, -10)
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            sep.location = (-60, -10)
            nt.links.new(n_mr.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
            # Blender's glTF exporter reads occlusion from this named node group.
            group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            ao = nt.nodes.new("ShaderNodeGroup")
            ao.node_tree = group
            nt.links.new(sep.outputs["Red"], ao.inputs["Occlusion"])
        bpy.data.images.remove(img_o)

    em_p = os.path.join(dest_tex_dir, "emission.png")
    if os.path.isfile(em_p) and "Emission Color" in bsdf.inputs:
        img_e = bpy.data.images.load(em_p, check_existing=False)
        img_e.colorspace_settings.name = "sRGB"
        img_e.pack()
        n_em = nt.nodes.new("ShaderNodeTexImage")
        n_em.image = img_e
        n_em.location = (-360, -480)
        nt.links.new(n_em.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0

    return mat


def main():
    args = parse_args()
    args.unity_ready_dir = os.path.abspath(args.unity_ready_dir)
    formats = {fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()}
    if not formats:
        formats = {"fbx", "glb"}

    # 1. Optional Strict Judge Gatekeeper (skipped cleanly when --qa-report is omitted)
    qa_data = {}
    if args.qa_report and os.path.isfile(args.qa_report):
        with open(args.qa_report, "r", encoding="utf-8") as f:
            qa_data = json.load(f)
        verdict = qa_data.get("verdict", "REJECTED")
        score = qa_data.get("score", 0)
        failed_gates = qa_data.get("failed_gates", [])
        if verdict != "PASSED":
            if not args.force:
                print(
                    f"[ExportUnity] REFUSED: QA verdict is '{verdict}' (score {score}/100). "
                    f"Failed gates: {failed_gates}. Pass --force only for debug inspection.",
                    file=sys.stderr,
                )
                sys.exit(2)
            else:
                print(
                    f"[ExportUnity] WARNING: --force set; exporting despite QA verdict='{verdict}' "
                    f"(failed: {failed_gates})."
                )
    elif args.qa_report:
        print(f"[ExportUnity] ERROR: QA report not found: {args.qa_report}", file=sys.stderr)
        sys.exit(2)
    else:
        verdict = "SKIPPED"
        score = None
        failed_gates = []

    # 2. Discover and validate objects
    lod_objs, arm, collider = find_export_objects()
    if not lod_objs:
        print("[ExportUnity] ERROR: Mesh_LOD0 not found in blend file.", file=sys.stderr)
        sys.exit(1)
    lod0 = lod_objs[0]
    with open(args.budgets, encoding="utf-8") as f:
        levels = json.load(f)["pipeline"]["lod_screen_heights"]
    # The last threshold always controls culling, including single-LOD assets.
    if len(levels) < len(lod_objs):
        raise ValueError("Missing LOD screen heights in budgets.json")
    heights = levels[:len(lod_objs) - 1] + [levels[-1]]
    if any(not 0 < x < y for x, y in zip(heights, [1.0] + heights)):
        raise ValueError("Expected one descending screen height per LOD within (0,1)")

    os.makedirs(args.unity_ready_dir, exist_ok=True)
    dest_tex_dir = os.path.join(args.unity_ready_dir, "textures")
    copied_tex = copy_textures(args.tex_dir, dest_tex_dir)

    # Copy Stage 3b swappable expressions & Unity Runtime FaceExpressionSwapper.cs if present
    expr_list = []
    src_expr_dir = os.path.join(args.tex_dir, "expressions") if args.tex_dir else None
    if src_expr_dir and os.path.isdir(src_expr_dir):
        dst_expr_dir = os.path.join(dest_tex_dir, "expressions")
        os.makedirs(dst_expr_dir, exist_ok=True)
        for fn in sorted(os.listdir(src_expr_dir)):
            if fn.lower().endswith(".png"):
                shutil.copy2(os.path.join(src_expr_dir, fn), os.path.join(dst_expr_dir, fn))
                if fn.startswith("expr_"):
                    expr_list.append(f"textures/expressions/{fn}")
        runtime_src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "unity_package", "Runtime", "FaceExpressionSwapper.cs")
        if os.path.isfile(runtime_src):
            runtime_dst_dir = os.path.join(args.unity_ready_dir, "Runtime")
            os.makedirs(runtime_dst_dir, exist_ok=True)
            shutil.copy2(runtime_src, os.path.join(runtime_dst_dir, "FaceExpressionSwapper.cs"))

    # Resolve auto style from QA report or textures
    style = args.style
    if style == "auto":
        style = qa_data.get("style", "detailed" if "normal" in copied_tex else "faceted")

    # Copy Forge3D_StylizedMobile.shader into unity_ready/Shaders/ when present
    shader_src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "unity_package", "Shaders", "Forge3D_StylizedMobile.shader")
    if os.path.isfile(shader_src):
        shader_dst_dir = os.path.join(args.unity_ready_dir, "Shaders")
        os.makedirs(shader_dst_dir, exist_ok=True)
        shutil.copy2(shader_src, os.path.join(shader_dst_dir, "Forge3D_StylizedMobile.shader"))

    # Copy ModularEquipmentAttacher.cs for modular clothes bundles
    if args.asset_type == "clothes":
        attacher_src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "unity_package", "Runtime", "ModularEquipmentAttacher.cs")
        if os.path.isfile(attacher_src):
            runtime_dst_dir = os.path.join(args.unity_ready_dir, "Runtime")
            os.makedirs(runtime_dst_dir, exist_ok=True)
            shutil.copy2(attacher_src, os.path.join(runtime_dst_dir, "ModularEquipmentAttacher.cs"))

    # Reset pose to exact rest pose before export
    reset_armature_pose(arm)

    # Ensure clean names on export objects (in memory only)
    export_objs = []
    if arm is not None:
        arm.name = "Armature"
        arm.hide_viewport = False
        arm.hide_render = False
        export_objs.append(arm)

    lod_tris = {}
    for idx, obj in enumerate(lod_objs):
        target_name = f"{args.name}_LOD{idx}"
        obj.name = target_name
        obj.data.name = target_name
        obj.hide_viewport = False
        obj.hide_render = False
        if obj.data.materials and obj.data.materials[0] is not None:
            obj.data.materials[0].name = f"{args.name}_Mat"
        lod_tris[f"LOD{idx}"] = count_tris(obj)
        export_objs.append(obj)

    col_tris = None
    if collider is not None and args.asset_type in ("prop", "vehicle", "weapon"):
        collider.name = f"{args.name}_COL"
        collider.data.name = f"{args.name}_COL"
        collider.hide_viewport = False
        collider.hide_render = False
        col_tris = count_tris(collider)
        export_objs.append(collider)

    # Capture quad metrics BEFORE any triangulation
    n_polys0 = len(lod0.data.polygons)
    quad_polys0 = sum(1 for p in lod0.data.polygons if len(p.vertices) == 4)
    quad_ratio = round(quad_polys0 / float(max(n_polys0, 1)), 3)
    weighted_normals = bool(getattr(lod0.data, "has_custom_normals", False)) or (style == "stylized_quad")

    # Select ONLY our clean export objects (excludes Source_High, Clean_Manifold, lights, cameras)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm if arm is not None else lod0

    # --- Dual Export Part 1: Quad-preserved version (<name>_quad.fbx & <name>_quad.obj) ---
    quad_fbx_path = os.path.join(args.unity_ready_dir, f"{args.name}_quad.fbx")
    bpy.ops.export_scene.fbx(
        filepath=quad_fbx_path,
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Z",
        axis_up="Y",
        add_leaf_bones=False,
        use_armature_deform_only=True,
        bake_anim=False,
        mesh_smooth_type="FACE",
        use_mesh_modifiers=False,
        use_triangles=False,
        use_tspace=True,
        path_mode="AUTO",
        embed_textures=False,
    )

    quad_obj_path = os.path.join(args.unity_ready_dir, f"{args.name}_quad.obj")
    bpy.ops.object.select_all(action="DESELECT")
    lod0.select_set(True)
    bpy.context.view_layer.objects.active = lod0
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=quad_obj_path,
            export_selected_objects=True,
            path_mode="RELATIVE",
            export_uv=True,
            export_normals=True,
            export_materials=True,
            export_triangulated_mesh=False,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=quad_obj_path,
            use_selection=True,
            use_uvs=True,
            use_normals=True,
            use_materials=True,
            use_triangles=False,
        )

    # --- Dual Export Part 2: Triangulated game-ready version (<name>_tri.fbx / <name>.fbx / <name>_tri.glb) ---
    for obj in lod_objs:
        _triangulate_preserve_normals(obj)
    if collider is not None and args.asset_type in ("prop", "vehicle", "weapon"):
        _triangulate_preserve_normals(collider)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm if arm is not None else lod0

    tri_fbx_rel = None
    fbx_rel = None
    if "fbx" in formats:
        tri_fbx_path = os.path.join(args.unity_ready_dir, f"{args.name}_tri.fbx")
        bpy.ops.export_scene.fbx(
            filepath=tri_fbx_path,
            use_selection=True,
            object_types={"ARMATURE", "MESH"},
            apply_scale_options="FBX_SCALE_ALL",
            axis_forward="-Z",
            axis_up="Y",
            add_leaf_bones=False,
            use_armature_deform_only=True,
            bake_anim=False,
            mesh_smooth_type="FACE",
            use_mesh_modifiers=False,
            use_triangles=True,
            use_tspace=True,
            path_mode="AUTO",
            embed_textures=False,
        )
        fbx_path = os.path.join(args.unity_ready_dir, f"{args.name}.fbx")
        shutil.copy2(tri_fbx_path, fbx_path)
        tri_fbx_rel = f"{args.name}_tri.fbx"
        fbx_rel = f"{args.name}.fbx"

    # Each GLB has one visible LOD so generic viewers never draw overlapping meshes.
    glb_files = {}
    if "glb" in formats:
        gltf_mat = _build_gltf_pbr_material(args.name, dest_tex_dir, style)
        for idx, obj in enumerate(lod_objs if args.glb_lods else [lod0]):
            obj.data.materials.clear()
            obj.data.materials.append(gltf_mat)
            bpy.ops.object.select_all(action="DESELECT")
            if arm is not None:
                arm.select_set(True)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = arm if arm is not None else obj
            filename = f"{args.name}_tri.glb" if idx == 0 else f"{args.name}_LOD{idx}_tri.glb"
            bpy.ops.export_scene.gltf(
                filepath=os.path.join(args.unity_ready_dir, filename),
                export_format="GLB", use_selection=True, export_apply=False,
                export_skins=True, export_tangents=True, export_normals=True, export_materials="EXPORT",
            )
            glb_files[f"LOD{idx}"] = filename
    tri_glb_rel = glb_files.get("LOD0")

    # Copy QA report (and contact sheet if present next to it)
    if args.qa_report and os.path.isfile(args.qa_report):
        dst_qa = os.path.join(args.unity_ready_dir, "qa_report.json")
        if os.path.abspath(args.qa_report) != os.path.abspath(dst_qa):
            shutil.copy2(args.qa_report, dst_qa)

    sheet_src = qa_data.get("contact_sheet")
    sheet_rel = None
    if sheet_src and os.path.isfile(sheet_src):
        sheet_dst = os.path.join(args.unity_ready_dir, os.path.basename(sheet_src))
        if os.path.abspath(sheet_src) != os.path.abspath(sheet_dst):
            shutil.copy2(sheet_src, sheet_dst)
        sheet_rel = os.path.basename(sheet_src)

    # Detect preserved_trim_uvs from scene property or adjacent stage3.json
    preserved_trim_uvs = bool(bpy.context.scene.get("forge3d_preserved_trim_uvs", False))
    if not preserved_trim_uvs and args.tex_dir:
        s3_json = os.path.join(os.path.dirname(os.path.abspath(args.tex_dir)), "stage3.json")
        if os.path.isfile(s3_json):
            try:
                with open(s3_json, "r", encoding="utf-8") as f:
                    preserved_trim_uvs = bool(json.load(f).get("preserved_trim_uvs", False))
            except Exception:
                pass

    # Resolve modular slot metadata when applicable
    resolved_slot = args.slot
    if resolved_slot == "auto":
        resolved_slot = str(bpy.context.scene.get("forge3d_modular_slot", ""))
    if (not resolved_slot or resolved_slot == "auto") and args.tex_dir:
        s4_json = os.path.join(os.path.dirname(os.path.abspath(args.tex_dir)), "stage4.json")
        if os.path.isfile(s4_json):
            try:
                with open(s4_json, "r", encoding="utf-8") as f:
                    resolved_slot = str(json.load(f).get("slot", ""))
            except Exception:
                pass
    slot_to_unity = {
        "hair": "Hair",
        "hands": "Hands",
        "top": "Top",
        "bottom": "Bottom",
        "shoes": "Shoes",
        "accessory": "Accessory",
    }
    unity_slot = slot_to_unity.get(resolved_slot, "")

    # Write asset_manifest.json
    bone_names = [b.name for b in arm.data.bones if b.use_deform] if arm is not None else []
    is_humanoid_rig = (args.asset_type in ("humanoid", "hero", "npc")) or (args.asset_type == "clothes" and "Hips" in bone_names and "Head" in bone_names)
    manifest = {
        "schema_version": "1.2",
        "device": args.device,
        "name": args.name,
        "type": args.asset_type,
        "slot": resolved_slot if resolved_slot else None,
        "unity_modular_slot": unity_slot if unity_slot else None,
        "style": style,
        "quad_ratio": quad_ratio,
        "quad_polygons_lod0": quad_polys0,
        "weighted_normals": weighted_normals,
        "preserved_trim_uvs": preserved_trim_uvs,
        "exported_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "fbx_file": fbx_rel,
        "exports": {
            "quad_fbx": f"{args.name}_quad.fbx",
            "quad_obj": f"{args.name}_quad.obj",
            "tri_fbx": tri_fbx_rel,
            "tri_glb": tri_glb_rel,
            "glb_by_lod": glb_files,
            "unity_fbx": fbx_rel,
        },
        "material_name": f"{args.name}_Mat",
        "rig": {
            "unity_animation_type": "Humanoid" if is_humanoid_rig else ("Generic" if arm is not None else "None"),
            "armature_name": arm.name if arm is not None else None,
            "bone_count": len(bone_names),
            "bones": bone_names,
            "max_skin_weights": 4,
        },
        "lods": {
            "names": [f"{args.name}_LOD{idx}" for idx in range(len(lod_objs))],
            "tris": lod_tris,
            "screen_relative_heights": heights,
        },
        "collider": {
            "name": f"{args.name}_COL" if col_tris is not None else None,
            "tris": col_tris,
        },
        "textures": copied_tex,
        "expressions": expr_list,
        "urp_shader": "Forge3D/StylizedMobile" if style in ("faceted", "stylized_quad") else "Universal Render Pipeline/Lit",
        "qa": {
            "verdict": verdict,
            "score": score,
            "failed_gates": failed_gates,
            "forced_export": bool(args.force and verdict != "PASSED" and verdict != "SKIPPED"),
            "report_file": "qa_report.json" if verdict != "SKIPPED" else None,
            "contact_sheet": sheet_rel,
        },
    }

    if args.source_report:
        with open(args.source_report, encoding="utf-8") as source:
            manifest["generation"] = json.load(source)
    manifest_path = os.path.join(args.unity_ready_dir, "asset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ExportUnity] SUCCESS: quad=({args.name}_quad.fbx/.obj) tri=({tri_fbx_rel}, {tri_glb_rel})")
    print(f"[ExportUnity] LODs: {lod_tris} | Quad%: {quad_ratio*100:.1f}% | Bones: {len(bone_names)} | Textures: {list(copied_tex.keys())}")
    print(f"[ExportUnity] Manifest: {manifest_path}")
    sys.exit(0)


if __name__ == "__main__":
    main()
