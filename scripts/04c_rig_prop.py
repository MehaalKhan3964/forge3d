"""
Stage 4c (Prop / Vehicle / Rigid Asset):
Creates a clean rigid Armature (Root + optional detected loose sub-part pivot bones with 1.0 rigid weights)
AND generates an auto-decimated watertight Convex Hull collider <Name>_COL (<= 128 tris).

Usage:
    blender -b <stage3_blend> -P 04c_rig_prop.py -- <out_blend> \
        [--budgets <budgets.json>] [--report <stage4.json>] \
        [--name <AssetName>] [--max-subparts 8] [--collider-tris 128]
"""

import argparse
import json
import os
import sys
from collections import deque
from typing import Dict, List, Optional, Tuple

import bpy
import bmesh
from mathutils import Vector
from mathutils.kdtree import KDTree


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Stage 4c Rigid Prop/Vehicle Auto-Rigger + Convex Collider")
    p.add_argument("out_blend", help="Output rigged .blend path")
    p.add_argument("--budgets", default=None, help="Path to budgets.json")
    p.add_argument("--report", default=None, help="Output stage4.json report path")
    p.add_argument("--name", default=None, help="Asset name prefix for <Name>_COL collider")
    p.add_argument("--max-subparts", type=int, default=7, help="Max detected loose sub-part pivot bones (total <= 8)")
    p.add_argument("--collider-tris", type=int, default=None, help="Max triangles for convex hull collider")
    p.add_argument("--static", action="store_true", help="Keep prop as 0-bone static mesh (SRP Batcher + GPU Instancing) with _COL")
    p.add_argument("--input-glb", default=None, help="Optional: import a .glb directly for standalone testing")
    args, _unknown = p.parse_known_args(argv)
    return args


def load_prop_budgets(path: Optional[str]) -> dict:
    defaults = {
        "max_bones": 16,
        "max_weights": 4,
        "collider_max_tris": 128,
    }
    if not path or not os.path.isfile(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        qa = data.get("qa", data.get("qa_thresholds", {}))
        if isinstance(qa, dict):
            defaults["max_weights"] = int(qa.get("max_weights", defaults["max_weights"]))
        prof = data.get("profiles", data).get("prop", {})
        if isinstance(prof, dict):
            defaults["max_bones"] = int(prof.get("max_bones", defaults["max_bones"]))
            defaults["collider_max_tris"] = int(prof.get("collider_max_tris", defaults["collider_max_tris"]))
    except Exception as e:
        print(f"[04c_rig_prop] Warning: could not parse budgets.json: {e}")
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
    cands = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.name not in skip and not o.name.endswith("_COL")
    ]
    if not cands:
        raise RuntimeError("No target mesh objects found (expected Mesh_LOD0..2).")
    cands.sort(key=lambda o: len(o.data.polygons), reverse=True)
    print(f"[04c_rig_prop] Warning: Mesh_LOD0 not found; using {cands[0].name}")
    return [cands[0]]


def clean_existing_rig_and_colliders(lods: List[bpy.types.Object]):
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
        if obj.type == "ARMATURE" or obj.name.endswith("_COL"):
            bpy.data.objects.remove(obj, do_unlink=True)


def detect_loose_subparts(
    mesh_obj: bpy.types.Object,
    max_subparts: int = 8,
) -> Tuple[Dict[int, str], List[Tuple[str, Vector, float]]]:
    """
    Detect disconnected rigid sub-parts on Mesh_LOD0 using welded connectivity
    (so split-vertex faceted meshes do not treat individual triangles as loose parts!).
    Returns:
      - vert_to_bone: dict mapping original vertex index -> bone name ('Root' or 'Part_XX')
      - subpart_bones: list of (bone_name, pivot_world, bone_len)
    """
    mat_w = mesh_obj.matrix_world
    orig_verts = [mat_w @ v.co for v in mesh_obj.data.vertices]
    n_orig = len(orig_verts)
    if n_orig == 0:
        return {}, []

    # Build welded bmesh copy for topological island analysis
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.transform(mat_w)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0015)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    # Connected components via BFS on welded vertices
    n_w = len(bm.verts)
    visited = [False] * n_w
    components: List[List[int]] = []

    for i in range(n_w):
        if visited[i]:
            continue
        comp = []
        q = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for e in bm.verts[u].link_edges:
                ov = e.other_vert(bm.verts[u]).index
                if not visited[ov]:
                    visited[ov] = True
                    q.append(ov)
        components.append(comp)

    # Sort components largest first (component 0 is the main body -> Root)
    components.sort(key=len, reverse=True)
    overall_min = Vector((min(p.x for p in orig_verts), min(p.y for p in orig_verts), min(p.z for p in orig_verts)))
    overall_max = Vector((max(p.x for p in orig_verts), max(p.y for p in orig_verts), max(p.z for p in orig_verts)))
    overall_diag = max((overall_max - overall_min).length, 1e-4)

    # Build KDTree of welded vertices -> component id
    kd = KDTree(n_w)
    comp_id_of_welded = [0] * n_w
    for cid, comp in enumerate(components):
        for vi in comp:
            comp_id_of_welded[vi] = cid
            kd.insert(bm.verts[vi].co, vi)
    kd.balance()

    # Select genuine articulated sub-parts (not tiny noise bolts, not main body)
    chosen_comp_ids: List[int] = []
    comp_pivots: Dict[int, Tuple[Vector, float]] = {}

    for cid in range(1, len(components)):
        if len(chosen_comp_ids) >= max_subparts:
            break
        comp = components[cid]
        frac = len(comp) / max(n_w, 1)
        pts = [bm.verts[vi].co for vi in comp]
        cmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        cmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        cdiag = (cmax - cmin).length
        # Keep meaningful sub-parts (>= 1.5% verts or >= 10% overall size, and <= 45% verts)
        if (frac >= 0.015 or cdiag >= 0.10 * overall_diag) and frac <= 0.45 and len(comp) >= 8:
            pivot = 0.5 * (cmin + cmax)
            blen = max(0.05, min(cdiag * 0.45, overall_diag * 0.25))
            chosen_comp_ids.append(cid)
            comp_pivots[cid] = (pivot, blen)

    bm.free()

    # Map chosen components to clean deterministic names sorted spatially
    chosen_comp_ids.sort(key=lambda c: (round(comp_pivots[c][0].z, 2), round(comp_pivots[c][0].y, 2), round(comp_pivots[c][0].x, 2)))
    cid_to_bname: Dict[int, str] = {}
    subpart_bones: List[Tuple[str, Vector, float]] = []
    for idx, cid in enumerate(chosen_comp_ids, start=1):
        bname = f"Part_{idx:02d}"
        cid_to_bname[cid] = bname
        pivot, blen = comp_pivots[cid]
        subpart_bones.append((bname, pivot, blen))

    # Map every original vertex to its component's bone ('Root' or 'Part_XX')
    vert_to_bone: Dict[int, str] = {}
    for vi, co in enumerate(orig_verts):
        _co, w_idx, _dist = kd.find(co)
        cid = comp_id_of_welded[w_idx]
        vert_to_bone[vi] = cid_to_bname.get(cid, "Root")

    return vert_to_bone, subpart_bones


def build_prop_armature(
    mesh_obj: bpy.types.Object,
    subpart_bones: List[Tuple[str, Vector, float]],
) -> bpy.types.Object:
    pts = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    zmax = max((p.z for p in pts), default=1.0)
    zmin = min((p.z for p in pts), default=0.0)
    H = max(zmax - zmin, 0.2)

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

    root = eb.new("Root")
    root.head = Vector((0.0, 0.0, 0.0))
    root.tail = Vector((0.0, 0.0, max(0.15, min(H * 0.4, 0.5))))
    root.use_deform = True
    root.align_roll(Vector((0.0, -1.0, 0.0)))

    for bname, pivot, blen in subpart_bones:
        b = eb.new(bname)
        b.head = pivot.copy()
        b.tail = pivot + Vector((0.0, 0.0, blen))
        b.parent = root
        b.use_connect = False
        b.use_deform = True
        b.align_roll(Vector((0.0, -1.0, 0.0)))

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def apply_rigid_weights_lod0(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, vert_to_bone: Dict[int, str]):
    mesh_obj.vertex_groups.clear()
    vg_map = {}
    for b in arm_obj.data.bones:
        vg_map[b.name] = mesh_obj.vertex_groups.new(name=b.name)

    buckets: Dict[str, List[int]] = {b.name: [] for b in arm_obj.data.bones}
    for vi in range(len(mesh_obj.data.vertices)):
        bname = vert_to_bone.get(vi, "Root")
        buckets[bname].append(vi)

    for bname, idxs in buckets.items():
        if idxs:
            vg_map[bname].add(idxs, 1.0, "REPLACE")


def transfer_rigid_weights_to_lod(src_mesh: bpy.types.Object, dst_mesh: bpy.types.Object, arm_obj: bpy.types.Object):
    """Transfer rigid weights from LOD0 to LOD1/LOD2 and snap each vert to 1.0 on its dominant bone."""
    dst_mesh.vertex_groups.clear()
    for b in arm_obj.data.bones:
        dst_mesh.vertex_groups.new(name=b.name)

    select_only(dst_mesh)
    mod = dst_mesh.modifiers.new(name="RigidTransfer", type="DATA_TRANSFER")
    mod.object = src_mesh
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Snap strictly to 1.0 rigid weight on single strongest bone (0 unweighted, 1 influence/vert)
    idx_to_name = {vg.index: vg.name for vg in dst_mesh.vertex_groups}
    vg_by_name = {vg.name: vg for vg in dst_mesh.vertex_groups}
    buckets: Dict[str, List[int]] = {vg.name: [] for vg in dst_mesh.vertex_groups}

    for vi, v in enumerate(dst_mesh.data.vertices):
        best_b = "Root"
        best_w = -1.0
        for g in v.groups:
            bn = idx_to_name.get(g.group)
            if bn and g.weight > best_w:
                best_w = g.weight
                best_b = bn
        buckets[best_b].append(vi)

    all_idx = list(range(len(dst_mesh.data.vertices)))
    for bn, vg in vg_by_name.items():
        vg.remove(all_idx)
        if buckets[bn]:
            vg.add(buckets[bn], 1.0, "REPLACE")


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


def build_convex_collider(
    source_mesh: bpy.types.Object,
    col_name: str,
    max_tris: int = 128,
) -> Tuple[bpy.types.Object, int]:
    """
    Generate a watertight, outward-normal strictly convex hull collider <= max_tris triangles.
    Uses Euler's polyhedron formula (F <= 2*V - 4): farthest-point sampling the outer hull
    to at most (max_tris // 2) + 1 vertices guarantees <= max_tris tris while preserving the
    exact bounding silhouette!
    """
    ensure_object_mode()
    bm = bmesh.new()
    bm.from_mesh(source_mesh.data)
    bm.transform(source_mesh.matrix_world)

    res = bmesh.ops.convex_hull(bm, input=bm.verts)
    to_del = list(set(res.get("geom_interior", []) + res.get("geom_unused", [])))
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")

    hull_pts = [v.co.copy() for v in bm.verts]
    bm.free()

    # Euler guarantee: a convex triangulated hull on V vertices has F <= 2*V - 4 triangles
    max_verts = max(8, (max_tris // 2) + 1)
    if len(hull_pts) > max_verts:
        # Seed with the 6 AABB extreme points so bounding silhouette is preserved
        seed_indices = []
        for fn in (
            lambda p: p.x, lambda p: -p.x,
            lambda p: p.y, lambda p: -p.y,
            lambda p: p.z, lambda p: -p.z,
        ):
            idx = max(range(len(hull_pts)), key=lambda i: fn(hull_pts[i]))
            if idx not in seed_indices:
                seed_indices.append(idx)

        selected = list(seed_indices)
        min_d2 = [
            min((hull_pts[i] - hull_pts[s]).length_squared for s in selected)
            for i in range(len(hull_pts))
        ]
        while len(selected) < max_verts:
            best_i = max(range(len(hull_pts)), key=lambda i: min_d2[i])
            if min_d2[best_i] <= 1e-12:
                break
            selected.append(best_i)
            p_new = hull_pts[best_i]
            for i in range(len(hull_pts)):
                d2 = (hull_pts[i] - p_new).length_squared
                if d2 < min_d2[i]:
                    min_d2[i] = d2
        hull_pts = [hull_pts[i] for i in selected]

    # Build final guaranteed-convex, guaranteed-<=max_tris hull
    bm2 = bmesh.new()
    for p in hull_pts:
        bm2.verts.new(p)
    bm2.verts.ensure_lookup_table()
    res2 = bmesh.ops.convex_hull(bm2, input=bm2.verts)
    to_del2 = list(set(res2.get("geom_interior", []) + res2.get("geom_unused", [])))
    if to_del2:
        bmesh.ops.delete(bm2, geom=to_del2, context="VERTS")
    bmesh.ops.triangulate(bm2, faces=bm2.faces)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)

    col_data = bpy.data.meshes.new(col_name)
    bm2.to_mesh(col_data)
    bm2.free()

    col_obj = bpy.data.objects.new(col_name, col_data)
    bpy.context.collection.objects.link(col_obj)
    col_obj.location = (0.0, 0.0, 0.0)
    col_obj.rotation_euler = (0.0, 0.0, 0.0)
    col_obj.scale = (1.0, 1.0, 1.0)
    col_obj.display_type = "WIRE"

    cur_tris = sum(max(1, len(p.vertices) - 2) for p in col_obj.data.polygons)
    print(f"[04c_rig_prop] Built Convex Hull collider '{col_name}': {cur_tris} tris (limit <= {max_tris})")
    return col_obj, cur_tris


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
    budgets = load_prop_budgets(args.budgets)
    collider_max_tris = args.collider_tris if args.collider_tris is not None else budgets["collider_max_tris"]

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
    lod0 = lods[0]
    clean_existing_rig_and_colliders(lods)

    for obj in lods:
        select_only(obj)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    if args.name:
        base_name = args.name
    else:
        stem = os.path.splitext(os.path.basename(args.out_blend))[0]
        base_name = stem.replace("_stage4", "").replace("_rigged", "") or "Prop"
    col_name = f"{base_name}_COL"

    if args.static:
        bpy.context.scene["forge3d_static_prop"] = True
        _col_obj, col_tris = build_convex_collider(lod0, col_name=col_name, max_tris=collider_max_tris)
        lod_stats = {
            lod.name: {
                "verts": len(lod.data.vertices),
                "polys": len(lod.data.polygons),
                "max_weights_per_vert": 0,
                "unweighted_verts": 0,
                "weight_sum_max_err": 0.0,
            }
            for lod in lods
        }
        out_blend = os.path.abspath(args.out_blend)
        os.makedirs(os.path.dirname(out_blend), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=out_blend)
        print(f"[04c_rig_prop] Saved static prop blend (0 bones) -> {out_blend}")

        report = {
            "status": "ok" if col_tris <= collider_max_tris else "error",
            "asset_type": "prop",
            "static_prop": True,
            "rig_method": "static_mesh_no_bones",
            "bone_count": 0,
            "bone_names": [],
            "subparts_detected": 0,
            "max_weights_per_vert": 0,
            "unweighted_verts": 0,
            "weight_sum_max_err": 0.0,
            "collider_name": col_name,
            "collider_tris": col_tris,
            "collider_max_tris": collider_max_tris,
            "lod_stats": lod_stats,
            "out_blend": out_blend,
        }
        if args.report:
            rep_path = os.path.abspath(args.report)
            os.makedirs(os.path.dirname(rep_path), exist_ok=True)
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"[04c_rig_prop] Wrote report -> {rep_path}")
        if report["status"] != "ok":
            sys.exit(1)
        return

    bpy.context.scene["forge3d_static_prop"] = False

    # 1. Detect loose rigid sub-parts (e.g. wheels/doors)
    max_sub = min(args.max_subparts, max(0, budgets["max_bones"] - 1))
    vert_to_bone, subpart_bones = detect_loose_subparts(lod0, max_subparts=max_sub)
    rig_method = "rigid_prop_auto_parts" if subpart_bones else "rigid_prop_single_root"
    print(f"[04c_rig_prop] Detected {len(subpart_bones)} articulated sub-parts -> {rig_method}")

    # 2. Build rigid Armature
    arm_obj = build_prop_armature(lod0, subpart_bones)
    bone_names = [b.name for b in arm_obj.data.bones]
    valid_bones = set(bone_names)

    # 3. Assign exact 1.0 rigid weights to LOD0..2 & parent to Armature
    apply_rigid_weights_lod0(lod0, arm_obj, vert_to_bone)
    parent_mesh_to_armature(lod0, arm_obj)

    for lod in lods[1:]:
        transfer_rigid_weights_to_lod(lod0, lod, arm_obj)
        parent_mesh_to_armature(lod, arm_obj)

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
        print(f"[04c_rig_prop] {lod.name}: verts={st['verts']}, max_w={st['max_weights_per_vert']}, unwt={st['unweighted_verts']}")

    # 4. Generate auto-decimated Convex Hull collider <Name>_COL (<= 128 tris)
    _col_obj, col_tris = build_convex_collider(lod0, col_name=col_name, max_tris=collider_max_tris)

    # Save output .blend
    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[04c_rig_prop] Saved rigged prop blend -> {out_blend}")

    report = {
        "status": "ok" if (overall_unwt == 0 and overall_max_w <= 4 and col_tris <= collider_max_tris) else "error",
        "asset_type": "prop",
        "rig_method": rig_method,
        "bone_count": len(bone_names),
        "bone_names": bone_names,
        "subparts_detected": len(subpart_bones),
        "max_weights_per_vert": overall_max_w,
        "unweighted_verts": overall_unwt,
        "weight_sum_max_err": round(overall_err, 6),
        "collider_name": col_name,
        "collider_tris": col_tris,
        "collider_max_tris": collider_max_tris,
        "lod_stats": lod_stats,
        "out_blend": out_blend,
    }
    if args.report:
        rep_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(rep_path), exist_ok=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[04c_rig_prop] Wrote report -> {rep_path}")

    if report["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
