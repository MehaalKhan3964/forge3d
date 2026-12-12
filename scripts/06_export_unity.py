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
    p.add_argument("unity_ready_dir", help="Destination directory for Unity-ready bundle")
    p.add_argument("name", help="Asset name (used for <name>.fbx and LOD names)")
    p.add_argument("--type", dest="asset_type", choices=["humanoid", "hero", "npc", "clothes", "creature", "prop"], default="humanoid")
    p.add_argument("--style", choices=["detailed", "faceted", "stylized_quad", "auto"], default="detailed")
    p.add_argument("--tex-dir", dest="tex_dir", default=None, help="Directory with baked textures")
    p.add_argument("--qa-report", dest="qa_report", required=True, help="Path to Stage 5 qa_report.json")
    p.add_argument("--force", action="store_true", help="Debug override: allow export even if QA REJECTED")
    return p.parse_args(argv)


def count_tris(mesh_obj):
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    return sum(max(0, len(p.vertices) - 2) for p in mesh_obj.data.polygons)


def find_export_objects():
    lod0 = bpy.data.objects.get("Mesh_LOD0")
    lod1 = bpy.data.objects.get("Mesh_LOD1")
    lod2 = bpy.data.objects.get("Mesh_LOD2")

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
        "albedo": ["albedo.png", "trim_albedo.png", "basecolor.png", "diffuse.png", "color.png"],
        "normal": ["normal.png", "trim_normal.png", "normal_opengl.png", "normals.png"],
        "mask_orm": ["mask_orm.png", "orm.png", "mask.png"],
        "ao": ["ao.png", "ambient_occlusion.png"],
        "emission": ["emission.png", "trim_emission.png", "emissive.png"],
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


def main():
    args = parse_args()

    # 1. Strict Judge Gatekeeper
    if not os.path.isfile(args.qa_report):
        print(f"[ExportUnity] ERROR: QA report not found: {args.qa_report}", file=sys.stderr)
        sys.exit(2)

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

    # 2. Discover and validate objects
    lod0, lod1, lod2, arm, collider = find_export_objects()
    if lod0 is None:
        print("[ExportUnity] ERROR: Mesh_LOD0 not found in blend file.", file=sys.stderr)
        sys.exit(1)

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

    # Reset pose to exact rest T-pose before FBX export
    reset_armature_pose(arm)

    # Ensure clean Unity-friendly names on export objects (in memory only; blend file is not overwritten)
    export_objs = []
    if arm is not None:
        arm.name = "Armature"
        arm.hide_viewport = False
        arm.hide_render = False
        export_objs.append(arm)

    lod_specs = [
        (lod0, f"{args.name}_LOD0"),
        (lod1, f"{args.name}_LOD1"),
        (lod2, f"{args.name}_LOD2"),
    ]
    lod_tris = {}
    for idx, (obj, target_name) in enumerate(lod_specs):
        if obj is None:
            continue
        obj.name = target_name
        obj.data.name = target_name
        obj.hide_viewport = False
        obj.hide_render = False
        # Cleanly name single mobile material so Unity maps cleanly
        if obj.data.materials and obj.data.materials[0] is not None:
            obj.data.materials[0].name = f"{args.name}_Mat"
        lod_tris[f"LOD{idx}"] = count_tris(obj)
        export_objs.append(obj)

    col_tris = None
    if collider is not None and args.asset_type == "prop":
        collider.name = f"{args.name}_COL"
        collider.data.name = f"{args.name}_COL"
        collider.hide_viewport = False
        collider.hide_render = False
        col_tris = count_tris(collider)
        export_objs.append(collider)

    # Select ONLY our clean export objects (excludes Source_High, Clean_Manifold, lights, cameras)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm if arm is not None else lod0

    fbx_path = os.path.join(args.unity_ready_dir, f"{args.name}.fbx")
    bpy.ops.export_scene.fbx(
        filepath=fbx_path,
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
        use_tspace=True,
        path_mode="AUTO",
        embed_textures=False,
    )

    # Copy QA report (and contact sheet if present next to it)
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

    # Capture quad_ratio and weighted_normals BEFORE FBX export modifies any in-memory state
    quad_ratio = 0.0
    if len(lod0.data.polygons) > 0:
        quad_ratio = round(sum(1 for p in lod0.data.polygons if len(p.vertices) == 4) / float(len(lod0.data.polygons)), 3)
    weighted_normals = bool(getattr(lod0.data, "has_custom_normals", False)) or (style == "stylized_quad")

    # Write asset_manifest.json for Forge3DMobileImporter.cs
    bone_names = [b.name for b in arm.data.bones if b.use_deform] if arm is not None else []
    is_humanoid_rig = (args.asset_type in ("humanoid", "hero", "npc")) or (args.asset_type == "clothes" and "Hips" in bone_names and "Head" in bone_names)
    manifest = {
        "schema_version": "1.0",
        "name": args.name,
        "type": args.asset_type,
        "style": style,
        "quad_ratio": quad_ratio,
        "weighted_normals": weighted_normals,
        "preserved_trim_uvs": preserved_trim_uvs,
        "exported_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "fbx_file": f"{args.name}.fbx",
        "material_name": f"{args.name}_Mat",
        "rig": {
            "unity_animation_type": "Humanoid" if is_humanoid_rig else ("Generic" if arm is not None else "None"),
            "armature_name": arm.name if arm is not None else None,
            "bone_count": len(bone_names),
            "bones": bone_names,
            "max_skin_weights": 4,
        },
        "lods": {
            "names": [f"{args.name}_LOD{i}" for i in range(3) if f"LOD{i}" in lod_tris],
            "tris": lod_tris,
            "screen_relative_heights": [0.50, 0.20, 0.05],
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
            "forced_export": bool(args.force and verdict != "PASSED"),
            "report_file": "qa_report.json",
            "contact_sheet": sheet_rel,
        },
    }

    manifest_path = os.path.join(args.unity_ready_dir, "asset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ExportUnity] SUCCESS: {fbx_path}")
    print(f"[ExportUnity] LODs: {lod_tris} | Bones: {len(bone_names)} | Style: {style} | Textures: {list(copied_tex.keys())}")
    print(f"[ExportUnity] Manifest: {manifest_path}")
    sys.exit(0)


if __name__ == "__main__":
    main()
