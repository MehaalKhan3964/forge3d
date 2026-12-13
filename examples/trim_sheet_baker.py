r"""
Forge3D Master Stylized Environment Trim Sheet Baker (Blender 5.2.1 + Cycles OptiX)
====================================================================================
Builds actual 3D sculpted/beveled high-poly geometry across 6 seamless horizontal
bands inside [0, 1] x [0, 1] and bakes a shared 1024x1024 Master Trim Sheet:
  - trim_albedo.png   (sRGB 8-bit base color)
  - trim_normal.png   (Non-Color 8-bit OpenGL +Y tangent-space normal map)
  - trim_orm.png      (Non-Color 8-bit Unity URP RGBA MaskMap: R=Metallic, G=AO, B=0, A=Smoothness)
  - trim_emission.png (sRGB 8-bit emission map for lantern glass & jugaad cyan tech strips)
  - trim_layout.json  (Exact band & sub-strip UV bounds for prop_kit_generator.py)

Band Layout (V from bottom 0.0 to top 1.0, 70/20/10 hierarchy):
  Band 0 (v 0.000 - 0.235): Warm sandstone masonry, moldings, cap & calm courtyard pavers
  Band 1 (v 0.235 - 0.395): Rich aged teakwood planks + turquoise/marigold painted trim
  Band 2 (v 0.395 - 0.625): Matte terracotta clay + glazed tiles/frieze + emerald/olive foliage
  Band 3 (v 0.625 - 0.735): Subtle hammered antique copper/brass + riveted brass strap
  Band 4 (v 0.735 - 0.900): Calm forged charcoal-iron + bolts + silver-gray duct tape + jugaad cyan
  Band 5 (v 0.900 - 1.000): Crimson & saffron woven fabric + warm amber lantern glass

Usage:
  blender -b -P trim_sheet_baker.py -- [--out-dir ./out/env_quad_showcase/trim_sheet] [--size 1024]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# Band UV Layout Contract (shared via trim_layout.json)
# ---------------------------------------------------------------------------

TRIM_LAYOUT = {
    "size": 1024,
    "bands": {
        "sandstone_masonry":   {"v_min": 0.000, "v_max": 0.090, "u_tile": True, "desc": "Band 0a: Carved warm sandstone blocks"},
        "sandstone_molding":   {"v_min": 0.090, "v_max": 0.125, "u_tile": True, "desc": "Band 0b: Stepped lotus/dentil cornice"},
        "sandstone_cap":       {"v_min": 0.125, "v_max": 0.160, "u_tile": True, "desc": "Band 0c: Dressed sandstone trim cap"},
        "sandstone_pavers":    {"v_min": 0.160, "v_max": 0.235, "u_tile": True, "desc": "Band 0d: Calm matte warm sandstone courtyard pavers"},
        "teak_planks":         {"v_min": 0.235, "v_max": 0.325, "u_tile": True, "desc": "Band 1a: Aged teakwood planks + nails"},
        "turquoise_trim":      {"v_min": 0.325, "v_max": 0.360, "u_tile": True, "desc": "Band 1b: Turquoise painted wood trim"},
        "marigold_trim":       {"v_min": 0.360, "v_max": 0.395, "u_tile": True, "desc": "Band 1c: Marigold painted wood trim"},
        "terracotta_clay":     {"v_min": 0.395, "v_max": 0.455, "u_tile": True, "desc": "Band 2a: Plain matte unglazed terracotta clay"},
        "terracotta_tiles":    {"v_min": 0.455, "v_max": 0.520, "u_tile": True, "desc": "Band 2b: Hand-painted glazed tiles"},
        "geometric_frieze":    {"v_min": 0.520, "v_max": 0.575, "u_tile": True, "desc": "Band 2c: Carved chevron/jaali frieze"},
        "foliage_leaves":      {"v_min": 0.575, "v_max": 0.625, "u_tile": True, "desc": "Band 2d: Stylized emerald/olive foliage leaves"},
        "hammered_copper":     {"v_min": 0.625, "v_max": 0.685, "u_tile": True, "desc": "Band 3a: Subtle hammered antique copper/brass"},
        "riveted_brass":       {"v_min": 0.685, "v_max": 0.735, "u_tile": True, "desc": "Band 3b: Riveted brass collar & strap"},
        "charcoal_iron":       {"v_min": 0.735, "v_max": 0.785, "u_tile": True, "desc": "Band 4a: Calm forged charcoal-iron plate & rim"},
        "iron_brackets_bolts": {"v_min": 0.785, "v_max": 0.830, "u_tile": True, "desc": "Band 4b: Forged iron brackets & hex bolts"},
        "duct_tape":           {"v_min": 0.830, "v_max": 0.865, "u_tile": True, "desc": "Band 4c: Silver-gray duct tape"},
        "jugaad_cyan":         {"v_min": 0.865, "v_max": 0.900, "u_tile": True, "desc": "Band 4d: Glowing cyan Jugaad tech accent"},
        "bazaar_fabric":       {"v_min": 0.900, "v_max": 0.955, "u_tile": True, "desc": "Band 5a: Crimson & saffron woven awning fabric"},
        "lantern_glass":       {"v_min": 0.955, "v_max": 1.000, "u_tile": True, "desc": "Band 5b: Warm amber leaded lantern glass"},
    },
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Bake Master Stylized Environment Trim Sheet")
    ap.add_argument(
        "--out-dir",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "out",
            "env_quad_showcase",
            "trim_sheet",
        ),
        help="Output directory for trim sheet maps",
    )
    ap.add_argument("--size", type=int, default=1024, help="Texture resolution (square)")
    ap.add_argument("--samples", type=int, default=48, help="Cycles bake samples")
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(samples: int) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = "CPU"
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                chosen = kind
                break
        except Exception:
            continue
    if chosen != "CPU":
        for d in prefs.devices:
            d.use = (d.type == chosen)
        scene.cycles.device = "GPU"
    else:
        for d in prefs.devices:
            d.use = (d.type == "CPU")
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.ao_bounces = 2
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    return chosen


# ---------------------------------------------------------------------------
# Shader Factory (supports Color, Roughness, Metallic, Emission channel swap)
# ---------------------------------------------------------------------------

def srgb_to_linear(c):
    out = []
    for x in c:
        if x <= 0.04045:
            out.append(x / 12.92)
        else:
            out.append(((x + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def make_band_material(
    name: str,
    base_rgb_srgb: tuple,
    alt_rgb_srgb: tuple = None,
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission_rgb_srgb: tuple = (0.0, 0.0, 0.0),
    noise_scale: float = 18.0,
    noise_mix: float = 0.12,
    streak_u: float = 1.0,
    streak_v: float = 1.0,
    rough_var: float = 0.06,
    use_vcol: bool = False,
):
    """Creates a procedural node material whose Albedo, Roughness, Metallic, or Emission
    can be cleanly baked via Cycles EMIT by swapping the Output node link."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (700, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (400, 120)
    bsdf.inputs["Metallic"].default_value = metallic

    emit_node = nodes.new("ShaderNodeEmission")
    emit_node.location = (400, -180)

    # Coordinate + noise for rich painterly micro-variation
    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-700, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-500, 0)
    mapping.inputs["Scale"].default_value = (streak_u, streak_v, 1.0)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-280, 120)
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.58
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    c1 = srgb_to_linear(base_rgb_srgb)
    c2 = srgb_to_linear(alt_rgb_srgb if alt_rgb_srgb else tuple(max(0.0, v * 0.78) for v in base_rgb_srgb))

    mix_col = nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.location = (20, 180)
    mix_col.inputs["Factor"].default_value = noise_mix
    mix_col.inputs[6].default_value = (*c1, 1.0)
    mix_col.inputs[7].default_value = (*c2, 1.0)
    links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])

    albedo_sock = mix_col.outputs[2]
    if use_vcol:
        vcol = nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col_Mat"
        vcol.location = (-260, 340)
        mix_vc = nodes.new("ShaderNodeMix")
        mix_vc.data_type = "RGBA"
        mix_vc.blend_type = "MULTIPLY"
        mix_vc.location = (200, 260)
        mix_vc.inputs["Factor"].default_value = 1.0
        links.new(albedo_sock, mix_vc.inputs[6])
        links.new(vcol.outputs["Color"], mix_vc.inputs[7])
        albedo_sock = mix_vc.outputs[2]

    links.new(albedo_sock, bsdf.inputs["Base Color"])

    # Roughness variation
    r_lo = max(0.05, roughness - rough_var)
    r_hi = min(0.98, roughness + rough_var)
    mix_r = nodes.new("ShaderNodeMapRange")
    mix_r.location = (40, -60)
    mix_r.inputs["From Min"].default_value = 0.25
    mix_r.inputs["From Max"].default_value = 0.75
    mix_r.inputs["To Min"].default_value = r_lo
    mix_r.inputs["To Max"].default_value = r_hi
    links.new(noise.outputs["Fac"], mix_r.inputs["Value"])
    links.new(mix_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Metallic constant node (so we can emit it)
    val_m = nodes.new("ShaderNodeValue")
    val_m.location = (40, -240)
    val_m.outputs[0].default_value = metallic

    # Emission node
    em_col = nodes.new("ShaderNodeRGB")
    em_col.location = (40, -380)
    em_lin = srgb_to_linear(emission_rgb_srgb)
    em_col.outputs[0].default_value = (*em_lin, 1.0)

    # Store tag metadata for fast channel swapping
    mat["forge_albedo_node"] = albedo_sock.node.name
    mat["forge_albedo_sock"] = albedo_sock.name
    mat["forge_rough_node"] = mix_r.name
    mat["forge_metal_node"] = val_m.name
    mat["forge_emit_node"] = em_col.name

    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def set_materials_bake_channel(mats, channel: str):
    """channel in ('BSDF', 'ALBEDO', 'ROUGHNESS', 'METALLIC', 'EMISSION')"""
    for mat in mats:
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links
        out_node = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
        for l in list(out_node.inputs["Surface"].links):
            links.remove(l)

        if channel == "BSDF":
            bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
            links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
            continue

        emit_node = next(n for n in nodes if n.type == "EMISSION")
        for l in list(emit_node.inputs["Color"].links):
            links.remove(l)

        if channel == "ALBEDO":
            aname = mat["forge_albedo_node"]
            asock = mat["forge_albedo_sock"]
            links.new(nodes[aname].outputs[asock], emit_node.inputs["Color"])
        elif channel == "ROUGHNESS":
            rnode = nodes[mat["forge_rough_node"]]
            links.new(rnode.outputs["Result"], emit_node.inputs["Color"])
        elif channel == "METALLIC":
            mnode = nodes[mat["forge_metal_node"]]
            links.new(mnode.outputs[0], emit_node.inputs["Color"])
        elif channel == "EMISSION":
            enode = nodes[mat["forge_emit_node"]]
            links.new(enode.outputs[0], emit_node.inputs["Color"])

        emit_node.inputs["Strength"].default_value = 1.0
        links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])


# ---------------------------------------------------------------------------
# BMesh 3D Geometry Builders for High-Poly Bands (X in [-0.2, 1.2], Y in [0, 1])
# ---------------------------------------------------------------------------

def bm_add_beveled_box(bm: bmesh.types.BMesh, x0, x1, y0, y1, z0, z1, bevel=0.0025, mat_idx=0, vcol=None):
    """Creates a clean beveled 3D block spanning [x0,x1] x [y0,y1] x [z0,z1]."""
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = max(1e-4, x1 - x0), max(1e-4, y1 - y0), max(1e-4, z1 - z0)
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    for v in verts:
        v.co.x = cx + v.co.x * sx
        v.co.y = cy + v.co.y * sy
        v.co.z = cz + v.co.z * sz
    faces = list({f for v in verts for f in v.link_faces})
    edges = list({e for v in verts for e in v.link_edges})
    for f in faces:
        f.material_index = mat_idx
        f.smooth = True
    if vcol is not None:
        col_layer = bm.loops.layers.color.get("Col_Mat") or bm.loops.layers.color.new("Col_Mat")
        for f in faces:
            if f.is_valid:
                for l in f.loops:
                    l[col_layer] = (*vcol, 1.0)
    if bevel > 0.0:
        b_amt = min(bevel, sx * 0.25, sy * 0.25, sz * 0.4)
        b_ret = bmesh.ops.bevel(
            bm, geom=edges, offset=b_amt, segments=2, profile=0.5, affect="EDGES"
        )
        for f in b_ret.get("faces", []):
            if f.is_valid:
                f.material_index = mat_idx
                f.smooth = True
                if vcol is not None:
                    for l in f.loops:
                        l[col_layer] = (*vcol, 1.0)


def bm_add_tile_wrapping(bm, x0, x1, y0, y1, z0, z1, bevel=0.0025, mat_idx=0, vcol=None):
    """Places a beveled block and wraps across x=0 / x=1 for seamless horizontal U tiling."""
    shifts = [0.0]
    if x0 < 0.05:
        shifts.append(1.0)
    if x1 > 0.95:
        shifts.append(-1.0)
    for dx in shifts:
        bm_add_beveled_box(bm, x0 + dx, x1 + dx, y0, y1, z0, z1, bevel=bevel, mat_idx=mat_idx, vcol=vcol)


def bm_add_hemisphere_rivet(bm, cx, cy, z_base, radius, height, segs=12, rings=4, mat_idx=0):
    shifts = [0.0]
    if cx - radius < 0.02:
        shifts.append(1.0)
    if cx + radius > 0.98:
        shifts.append(-1.0)
    for dx in shifts:
        ret = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings * 2, radius=1.0)
        verts = ret["verts"]
        for v in verts:
            v.co.x = cx + dx + v.co.x * radius
            v.co.y = cy + v.co.y * radius
            v.co.z = z_base + max(0.0, v.co.z) * height
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = mat_idx
            f.smooth = True


def bm_add_hex_bolt(bm, cx, cy, z_base, radius, height, mat_idx=0):
    shifts = [0.0]
    if cx - radius < 0.02:
        shifts.append(1.0)
    if cx + radius > 0.98:
        shifts.append(-1.0)
    for dx in shifts:
        # Washer ring
        ret_w = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=16,
            radius1=radius * 1.32, radius2=radius * 1.25, depth=height * 0.35
        )
        for v in ret_w["verts"]:
            v.co += Vector((cx + dx, cy, z_base + height * 0.17))
        for f in {f for v in ret_w["verts"] for f in v.link_faces}:
            f.material_index = mat_idx
            f.smooth = True
        # Hex head
        ret_h = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=6,
            radius1=radius, radius2=radius * 0.90, depth=height
        )
        for v in ret_h["verts"]:
            v.co += Vector((cx + dx, cy, z_base + height * 0.65))
        for f in {f for v in ret_h["verts"] for f in v.link_faces}:
            f.material_index = mat_idx
            f.smooth = False


def bm_add_sculpted_grid(bm, x0, x1, y0, y1, nx, ny, z_fn, mat_idx=0, vcol_fn=None):
    """Builds a subdivided 3D relief surface over [x0,x1] x [y0,y1] with custom Z height & optional vertex color."""
    col_layer = (bm.loops.layers.color.get("Col_Mat") or bm.loops.layers.color.new("Col_Mat")) if vcol_fn else None
    grid = []
    for j in range(ny + 1):
        v = y0 + (y1 - y0) * (j / ny)
        row = []
        for i in range(nx + 1):
            u = x0 + (x1 - x0) * (i / nx)
            z = z_fn(u, v)
            row.append(bm.verts.new((u, v, z)))
        grid.append(row)

    new_faces = []
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.material_index = mat_idx
            f.smooth = True
            f.normal_update()
            if f.normal.z < 0.0:
                f.normal_flip()
            new_faces.append(f)
            if vcol_fn is not None:
                for l in f.loops:
                    c = vcol_fn(l.vert.co.x, l.vert.co.y)
                    l[col_layer] = (*c, 1.0)
    return new_faces


# ---------------------------------------------------------------------------
# Build All 6 Sculpted High-Poly Trim Bands
# ---------------------------------------------------------------------------

def build_highpoly_trim():
    mats = [
        # 0: Sandstone mortar (warm umber)
        make_band_material("HP_Mortar", (0.40, 0.29, 0.21), (0.33, 0.23, 0.16), roughness=0.90, noise_scale=28.0),
        # 1: Sandstone blocks (calm matte 0.84, with per-block vertex color variation)
        make_band_material("HP_Sandstone", (0.85, 0.66, 0.45), (0.76, 0.57, 0.38), roughness=0.84, noise_scale=20.0, noise_mix=0.14, use_vcol=True),
        # 2: Sandstone molding / cap (calm matte 0.80)
        make_band_material("HP_SandstoneTrim", (0.88, 0.71, 0.50), (0.79, 0.61, 0.42), roughness=0.80, noise_scale=18.0, noise_mix=0.12),
        # 3: Aged Teakwood planks (stretched along U, matte 0.76)
        make_band_material("HP_Teak", (0.55, 0.33, 0.17), (0.36, 0.19, 0.10), roughness=0.76, noise_scale=32.0, noise_mix=0.34, streak_u=0.14, streak_v=4.8, use_vcol=True),
        # 4: Turquoise painted trim
        make_band_material("HP_Turquoise", (0.12, 0.53, 0.56), (0.20, 0.66, 0.67), roughness=0.64, noise_scale=24.0, noise_mix=0.18),
        # 5: Marigold painted trim
        make_band_material("HP_Marigold", (0.88, 0.57, 0.15), (0.95, 0.69, 0.23), roughness=0.62, noise_scale=24.0, noise_mix=0.16),
        # 6: Glazed Terracotta / Bazaar Tiles (accent tile glaze + vertex color)
        make_band_material("HP_GlazedTile", (0.92, 0.88, 0.82), (0.82, 0.76, 0.70), roughness=0.28, noise_scale=20.0, noise_mix=0.10, rough_var=0.04, use_vcol=True),
        # 7: Geometric Frieze base (matte 0.78)
        make_band_material("HP_FriezeBase", (0.68, 0.29, 0.19), (0.55, 0.22, 0.14), roughness=0.78, noise_scale=24.0),
        # 8: Hammered Copper / Brass (subtle low-freq sheen)
        make_band_material("HP_CopperBrass", (0.80, 0.49, 0.24), (0.88, 0.62, 0.30), roughness=0.35, metallic=0.92, noise_scale=22.0, noise_mix=0.16, rough_var=0.05),
        # 9: Polished Rivet Brass
        make_band_material("HP_BrassRivet", (0.90, 0.69, 0.28), (0.72, 0.49, 0.19), roughness=0.28, metallic=0.95, noise_scale=20.0, noise_mix=0.14),
        # 10: Forged Charcoal Iron
        make_band_material("HP_CharcoalIron", (0.19, 0.20, 0.23), (0.26, 0.28, 0.32), roughness=0.58, metallic=0.86, noise_scale=22.0, noise_mix=0.16, rough_var=0.06),
        # 11: Iron Hex Bolts / Polished Steel Chamfer
        make_band_material("HP_IronBolt", (0.31, 0.34, 0.39), (0.41, 0.44, 0.49), roughness=0.46, metallic=0.90, noise_scale=20.0, noise_mix=0.14),
        # 12: Bazaar Woven Fabric (crimson/saffron via vertex color, matte 0.88)
        make_band_material("HP_Fabric", (0.96, 0.94, 0.90), (0.86, 0.81, 0.77), roughness=0.88, noise_scale=55.0, noise_mix=0.10, use_vcol=True),
        # 13: Warm Amber Glowing Lantern Glass
        make_band_material("HP_LanternGlass", (1.00, 0.74, 0.28), (1.00, 0.86, 0.45), roughness=0.20, metallic=0.0, emission_rgb_srgb=(1.0, 0.68, 0.20), noise_scale=22.0, noise_mix=0.16, use_vcol=True),
        # 14: Calm Matte Sandstone Pavers (courtyard rest space, roughness 0.85)
        make_band_material("HP_SandstonePavers", (0.82, 0.66, 0.48), (0.76, 0.59, 0.42), roughness=0.85, noise_scale=16.0, noise_mix=0.10, rough_var=0.03, use_vcol=True),
        # 15: Plain Matte Terracotta Clay (pots & kulhads, roughness 0.84)
        make_band_material("HP_TerracottaClay", (0.72, 0.36, 0.23), (0.63, 0.30, 0.19), roughness=0.84, noise_scale=22.0, noise_mix=0.10, rough_var=0.03, use_vcol=True),
        # 16: Stylized Emerald / Olive Foliage (planter leaves, roughness 0.72)
        make_band_material("HP_Foliage", (0.20, 0.47, 0.25), (0.32, 0.56, 0.24), roughness=0.72, noise_scale=24.0, noise_mix=0.24, streak_u=0.35, streak_v=2.2, use_vcol=True),
        # 17: Silver-Gray Duct Tape (matches Chotu, roughness 0.48)
        make_band_material("HP_DuctTape", (0.68, 0.71, 0.75), (0.58, 0.62, 0.67), roughness=0.48, metallic=0.08, noise_scale=40.0, noise_mix=0.14, streak_u=0.25, streak_v=3.0, use_vcol=True),
        # 18: Glowing Cyan Jugaad Tech Accent
        make_band_material("HP_JugaadCyan", (0.18, 0.88, 1.00), (0.08, 0.68, 0.88), roughness=0.28, metallic=0.12, emission_rgb_srgb=(0.14, 0.88, 1.00), noise_scale=26.0, noise_mix=0.16, use_vcol=True),
    ]

    bm = bmesh.new()

    # Backing mortar / dark seam plane at Z = 0.002 so zero bake ray-misses occur
    bm_add_beveled_box(bm, -0.08, 1.08, -0.02, 1.02, 0.000, 0.0025, bevel=0.0, mat_idx=0)

    # ------------------------------------------------------------------
    # BAND 0 (v 0.000 - 0.235): Sandstone Masonry, Moldings, Cap & Courtyard Pavers
    # ------------------------------------------------------------------
    block_tints = [
        (0.98, 0.93, 0.87), (0.93, 0.87, 0.81), (1.00, 0.96, 0.90), (0.91, 0.84, 0.77),
    ]
    n_cols = 4
    w_col = 1.0 / n_cols
    gap = 0.004
    # Row 1: v 0.003 .. 0.044
    for c in range(n_cols):
        x0 = c * w_col + gap * 0.5
        x1 = (c + 1) * w_col - gap * 0.5
        tint = block_tints[c % len(block_tints)]
        bm_add_tile_wrapping(bm, x0, x1, 0.003, 0.044, 0.002, 0.017, bevel=0.0030, mat_idx=1, vcol=tint)
    # Row 2 (staggered by half block): v 0.047 .. 0.088
    for c in range(n_cols):
        x0 = (c + 0.5) * w_col + gap * 0.5
        x1 = (c + 1.5) * w_col - gap * 0.5
        if x0 >= 1.0:
            x0 -= 1.0
            x1 -= 1.0
        tint = block_tints[(c + 2) % len(block_tints)]
        bm_add_tile_wrapping(bm, x0, x1, 0.047, 0.088, 0.002, 0.018, bevel=0.0030, mat_idx=1, vcol=tint)

    # Band 0b (v 0.090 - 0.125): Stepped Cornice & Carved Dentil Blocks
    bm_add_beveled_box(bm, -0.06, 1.06, 0.091, 0.102, 0.002, 0.014, bevel=0.0022, mat_idx=2)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.113, 0.124, 0.002, 0.022, bevel=0.0025, mat_idx=2)
    n_dentils = 16
    dw = 1.0 / n_dentils
    for i in range(n_dentils):
        bm_add_tile_wrapping(
            bm, i * dw + 0.007, (i + 1) * dw - 0.007, 0.100, 0.115, 0.008, 0.024,
            bevel=0.0018, mat_idx=1, vcol=(0.95, 0.90, 0.85)
        )

    # Band 0c (v 0.125 - 0.160): Dressed Sandstone Arch/Cap Trim
    bm_add_beveled_box(bm, -0.06, 1.06, 0.126, 0.159, 0.002, 0.018, bevel=0.0030, mat_idx=2)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.134, 0.151, 0.014, 0.022, bevel=0.0020, mat_idx=1, vcol=(1.0, 0.96, 0.91))

    # Band 0d (v 0.160 - 0.235): Calm Matte Warm Sandstone Courtyard Pavers (70% rest space)
    paver_tints = [
        (0.98, 0.95, 0.91), (0.95, 0.91, 0.87), (1.00, 0.97, 0.93), (0.93, 0.89, 0.84),
    ]
    bm_add_beveled_box(bm, -0.06, 1.06, 0.160, 0.235, 0.001, 0.005, bevel=0.0, mat_idx=14, vcol=(0.90, 0.85, 0.80))
    n_pcol = 4
    pw = 1.0 / n_pcol
    for r_idx, (py0, py1) in enumerate([(0.162, 0.196), (0.199, 0.233)]):
        off = 0.0 if r_idx == 0 else 0.5
        for c in range(n_pcol):
            px0 = (c + off) * pw + 0.002
            px1 = (c + 1 + off) * pw - 0.002
            if px0 >= 1.0:
                px0 -= 1.0
                px1 -= 1.0
            bm_add_tile_wrapping(bm, px0, px1, py0, py1, 0.003, 0.011, bevel=0.0016, mat_idx=14, vcol=paver_tints[(c + r_idx) % 4])

    # ------------------------------------------------------------------
    # BAND 1 (v 0.235 - 0.395): Aged Teakwood Planks + Turquoise/Marigold Trim
    # ------------------------------------------------------------------
    plank_ranges = [(0.237, 0.264), (0.266, 0.294), (0.296, 0.323)]
    for pi, (py0, py1) in enumerate(plank_ranges):
        tint = (1.0 - pi * 0.05, 0.96 - pi * 0.04, 0.90)
        offset = 0.0 if pi % 2 == 0 else 0.5
        for bi in range(2):
            bx0 = offset + bi * 0.5 + 0.002
            bx1 = offset + (bi + 1) * 0.5 - 0.002
            if bx0 >= 1.0:
                bx0 -= 1.0
                bx1 -= 1.0
            bm_add_tile_wrapping(bm, bx0, bx1, py0, py1, 0.002, 0.015, bevel=0.0022, mat_idx=3, vcol=tint)
            cy = 0.5 * (py0 + py1)
            for nx_off in (0.016, 0.482):
                nx = (bx0 + nx_off) % 1.0
                bm_add_hemisphere_rivet(bm, nx, cy - 0.006, 0.014, 0.0028, 0.0025, segs=10, rings=3, mat_idx=10)
                bm_add_hemisphere_rivet(bm, nx, cy + 0.006, 0.014, 0.0028, 0.0025, segs=10, rings=3, mat_idx=10)

    # Band 1b (v 0.325 - 0.360): Turquoise Painted Accent Trim + Carved Beads
    bm_add_beveled_box(bm, -0.06, 1.06, 0.326, 0.359, 0.002, 0.016, bevel=0.0025, mat_idx=4)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.335, 0.350, 0.012, 0.022, bevel=0.0020, mat_idx=4)
    for i in range(24):
        bm_add_hemisphere_rivet(bm, (i + 0.5) / 24.0, 0.3425, 0.021, 0.0040, 0.0032, segs=10, rings=3, mat_idx=9)

    # Band 1c (v 0.360 - 0.395): Marigold Painted Accent Trim
    bm_add_beveled_box(bm, -0.06, 1.06, 0.361, 0.394, 0.002, 0.017, bevel=0.0025, mat_idx=5)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.367, 0.374, 0.013, 0.022, bevel=0.0018, mat_idx=5)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.381, 0.388, 0.013, 0.022, bevel=0.0018, mat_idx=5)

    # ------------------------------------------------------------------
    # BAND 2 (v 0.395 - 0.625): Terracotta Clay, Glazed Tiles, Frieze & Foliage
    # ------------------------------------------------------------------
    # Band 2a (v 0.395 - 0.455): Plain Matte Terracotta Clay (for pots & kulhads — ZERO circus stripes!)
    def clay_z(u, v):
        # Very subtle horizontal throwing rings
        return 0.010 + 0.0005 * math.sin((v - 0.395) * 420.0)

    def clay_vcol(u, v):
        t = (v - 0.395) / 0.060
        shade = 0.94 + 0.08 * math.sin(t * math.pi)
        return (shade, shade * 0.97, shade * 0.95)

    grid_faces = []
    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.396, 0.454, nx=96, ny=16, z_fn=clay_z, mat_idx=15, vcol_fn=clay_vcol))

    # Band 2b (v 0.455 - 0.520): 10x2 Glazed Terracotta Tiles (10% accent)
    n_tx = 10
    tw = 1.0 / n_tx
    tile_palette = [
        (0.76, 0.30, 0.18),  # Terracotta
        (0.95, 0.87, 0.74),  # Warm Ivory
        (0.15, 0.43, 0.50),  # Cobalt/Peacock Teal
        (0.88, 0.56, 0.16),  # Marigold Accent
    ]
    for row_idx, (ty0, ty1) in enumerate([(0.457, 0.487), (0.489, 0.518)]):
        for col_idx in range(n_tx):
            tx0 = col_idx * tw + 0.0025
            tx1 = (col_idx + 1) * tw - 0.0025
            pal = tile_palette[(col_idx + row_idx * 2) % 3]
            bm_add_tile_wrapping(bm, tx0, tx1, ty0, ty1, 0.002, 0.014, bevel=0.0025, mat_idx=6, vcol=pal)
            cx = 0.5 * (tx0 + tx1)
            cy = 0.5 * (ty0 + ty1)
            inner_col = tile_palette[3] if (col_idx + row_idx) % 2 == 0 else tile_palette[1]
            bm_add_tile_wrapping(bm, cx - 0.015, cx + 0.015, cy - 0.007, cy + 0.007, 0.012, 0.019, bevel=0.0018, mat_idx=6, vcol=inner_col)

    # Band 2c (v 0.520 - 0.575): Carved Geometric Chevron / Diamond Bazaar Frieze
    bm_add_beveled_box(bm, -0.06, 1.06, 0.521, 0.574, 0.002, 0.008, bevel=0.001, mat_idx=7)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.522, 0.528, 0.006, 0.019, bevel=0.0016, mat_idx=2)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.567, 0.573, 0.006, 0.019, bevel=0.0016, mat_idx=2)
    n_chev = 12
    cw = 1.0 / n_chev
    for i in range(n_chev):
        x_mid = (i + 0.5) * cw
        for dx_shift in (0.0, 1.0 if x_mid < 0.1 else (-1.0 if x_mid > 0.9 else 0.0)):
            cx = x_mid + dx_shift
            ret_d = bmesh.ops.create_cube(bm, size=1.0)
            for v in ret_d["verts"]:
                rx = v.co.x * 0.018
                ry = v.co.y * 0.018
                v.co.x = cx + (rx * 0.7071 - ry * 0.7071)
                v.co.y = 0.5475 + (rx * 0.7071 + ry * 0.7071)
                v.co.z = 0.006 + (v.co.z + 0.5) * 0.012
            d_edges = list({e for v in ret_d["verts"] for e in v.link_edges})
            d_faces = list({f for v in ret_d["verts"] for f in v.link_faces})
            for f in d_faces:
                f.material_index = 6
                f.smooth = True
            col_layer = bm.loops.layers.color.get("Col_Mat") or bm.loops.layers.color.new("Col_Mat")
            for f in d_faces:
                for l in f.loops:
                    l[col_layer] = (0.95, 0.87, 0.74, 1.0)
            b_ret = bmesh.ops.bevel(bm, geom=d_edges, offset=0.0018, segments=2, profile=0.5, affect="EDGES")
            for f in b_ret.get("faces", []):
                if f.is_valid:
                    f.material_index = 6
                    f.smooth = True
                    for l in f.loops:
                        l[col_layer] = (0.95, 0.87, 0.74, 1.0)
        bm_add_hemisphere_rivet(bm, x_mid, 0.5475, 0.015, 0.007, 0.006, segs=10, rings=3, mat_idx=5)
        bm_add_tile_wrapping(bm, i * cw + 0.003, i * cw + 0.014, 0.530, 0.543, 0.006, 0.016, bevel=0.0016, mat_idx=5)
        bm_add_tile_wrapping(bm, i * cw + 0.003, i * cw + 0.014, 0.552, 0.565, 0.006, 0.016, bevel=0.0016, mat_idx=5)

    # Band 2d (v 0.575 - 0.625): Stylized Emerald / Olive Foliage Leaves
    def foliage_z(u, v):
        ang = u * 2.0 * math.pi
        t_v = (v - 0.575) / 0.050
        # Gentle central leaf vein + soft organic undulation
        midrib = 0.0012 * max(0.0, 1.0 - abs(t_v - 0.5) * 4.5)
        vein = 0.0005 * math.sin(ang * 14.0 + abs(t_v - 0.5) * 18.0)
        return 0.010 + midrib + vein

    def foliage_vcol(u, v):
        t_v = (v - 0.575) / 0.050
        # Slightly brighter olive-emerald center, richer deep emerald edge
        edge = abs(t_v - 0.5) * 2.0
        g = 1.00 - 0.14 * edge
        r = 0.92 - 0.20 * edge + 0.06 * math.sin(u * 2.0 * math.pi * 6.0)
        b = 0.85 - 0.12 * edge
        return (r, g, b)

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.576, 0.624, nx=120, ny=16, z_fn=foliage_z, mat_idx=16, vcol_fn=foliage_vcol))

    # ------------------------------------------------------------------
    # BAND 3 (v 0.625 - 0.735): Subtle Hammered Copper/Brass + Riveted Strap
    # ------------------------------------------------------------------
    def copper_hammer_z(u, v):
        # Gentle low-amplitude hammer shimmer (0.0011 — NO lumpy pinecone blobs!)
        ang = u * 2.0 * math.pi
        dimple = (
            abs(math.sin(ang * 10.0 + math.sin(v * 70.0))) *
            abs(math.cos(v * 80.0 + math.cos(ang * 7.0)))
        )
        return 0.009 + 0.0011 * (1.0 - dimple)

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.626, 0.684, nx=160, ny=16, z_fn=copper_hammer_z, mat_idx=8))

    # Band 3b (v 0.685 - 0.735): Riveted Rolled Brass Collar & Strap
    bm_add_beveled_box(bm, -0.06, 1.06, 0.686, 0.734, 0.002, 0.014, bevel=0.0018, mat_idx=8)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.688, 0.696, 0.012, 0.021, bevel=0.0020, mat_idx=9)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.724, 0.732, 0.012, 0.021, bevel=0.0020, mat_idx=9)
    n_rivets = 12
    for i in range(n_rivets):
        rx = (i + 0.5) / n_rivets
        bm_add_hemisphere_rivet(bm, rx, 0.710, 0.013, 0.010, 0.009, segs=16, rings=5, mat_idx=9)

    # ------------------------------------------------------------------
    # BAND 4 (v 0.735 - 0.900): Forged Iron, Bolts, Duct Tape & Jugaad Cyan
    # ------------------------------------------------------------------
    def iron_forge_z(u, v):
        ang = u * 2.0 * math.pi
        ridge = 0.0005 * math.sin(v * 90.0) + 0.0004 * math.cos(ang * 10.0 + v * 45.0)
        rib = 0.0010 * max(0.0, 1.0 - abs(v - 0.760) / 0.012)
        return 0.010 + ridge + rib

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.736, 0.784, nx=140, ny=14, z_fn=iron_forge_z, mat_idx=10))

    # Band 4b (v 0.785 - 0.830): Forged Iron Brackets & Hex Bolts
    bm_add_beveled_box(bm, -0.06, 1.06, 0.786, 0.829, 0.002, 0.012, bevel=0.0016, mat_idx=10)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.789, 0.826, 0.010, 0.017, bevel=0.0020, mat_idx=10)
    n_bolts = 10
    for i in range(n_bolts):
        bx = (i + 0.5) / n_bolts
        bm_add_hex_bolt(bm, bx, 0.8075, 0.016, 0.009, 0.008, mat_idx=11)

    # Band 4c (v 0.830 - 0.865): Silver-Gray Duct Tape (matching Chotu)
    def tape_z(u, v):
        ang = u * 2.0 * math.pi
        return 0.010 + 0.0004 * math.sin(ang * 80.0) * math.cos((v - 0.830) * 320.0)

    def tape_vcol(u, v):
        t_v = (v - 0.830) / 0.035
        edge = 0.96 + 0.04 * math.sin(t_v * math.pi)
        return (edge, edge, edge * 1.02)

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.831, 0.864, nx=120, ny=12, z_fn=tape_z, mat_idx=17, vcol_fn=tape_vcol))

    # Band 4d (v 0.865 - 0.900): Glowing Cyan Jugaad Tech Accent
    def cyan_z(u, v):
        t_v = (v - 0.865) / 0.035
        bezel = 0.0025 * math.sin(t_v * math.pi)
        return 0.008 + bezel

    def cyan_vcol(u, v):
        t_v = abs(((v - 0.865) / 0.035) - 0.5) * 2.0
        u_cell = abs(((u * 12.0) % 1.0) - 0.5) * 2.0
        glow = max(0.62, 1.0 - 0.25 * (t_v ** 2 + 0.4 * u_cell ** 2))
        return (0.72 * glow, 0.96 * glow, 1.00 * glow)

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.866, 0.899, nx=120, ny=12, z_fn=cyan_z, mat_idx=18, vcol_fn=cyan_vcol))

    # ------------------------------------------------------------------
    # BAND 5 (v 0.900 - 1.000): Bazaar Woven Fabric + Warm Amber Lantern Glass
    # ------------------------------------------------------------------
    def fabric_z(u, v):
        ang = u * 2.0 * math.pi
        drape = 0.0016 * math.sin(ang * 32.0)
        weave = 0.0003 * math.sin(ang * 140.0) * math.cos(v * 360.0)
        return 0.011 + drape + weave

    def fabric_vcol(u, v):
        # 32 awning stripe repeats across u=0..1 so 1:1 canopy UVs display crisp multi-stripes
        u_mod = (u * 32.0) % 1.0
        thread = 0.95 + 0.05 * math.sin(u * 2.0 * math.pi * 128.0) * math.sin(v * 420.0)
        if v < 0.907:
            return (0.90 * thread, 0.65 * thread, 0.18 * thread)  # Gold-ochre scallop border
        if u_mod < 0.46:
            return (0.64 * thread, 0.11 * thread, 0.15 * thread)  # Deep Crimson
        elif u_mod < 0.52 or u_mod > 0.94:
            return (0.93 * thread, 0.68 * thread, 0.19 * thread)  # Gold Thread Pinstripe
        else:
            return (0.91 * thread, 0.56 * thread, 0.12 * thread)  # Warm Saffron

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.901, 0.954, nx=256, ny=18, z_fn=fabric_z, mat_idx=12, vcol_fn=fabric_vcol))

    # Band 5b (v 0.955 - 1.000): Warm Amber Glowing Lantern Glass Strip with Brass Mullions
    def glass_z(u, v):
        ang = u * 2.0 * math.pi
        return 0.006 + 0.0007 * math.sin(ang * 32.0) * math.sin((v - 0.955) * 260.0)

    def glass_vcol(u, v):
        u_pane = abs(((u * 8.0) % 1.0) - 0.5) * 2.0
        v_pane = abs(((v - 0.955) / 0.045) - 0.5) * 2.0
        falloff = max(0.55, 1.0 - 0.35 * (u_pane ** 2 + v_pane ** 2))
        return (1.0 * falloff, 0.82 * falloff, 0.45 * falloff)

    grid_faces.extend(bm_add_sculpted_grid(bm, -0.04, 1.04, 0.956, 0.999, nx=160, ny=12, z_fn=glass_z, mat_idx=13, vcol_fn=glass_vcol))
    bm_add_beveled_box(bm, -0.06, 1.06, 0.955, 0.959, 0.002, 0.013, bevel=0.0012, mat_idx=9)
    bm_add_beveled_box(bm, -0.06, 1.06, 0.996, 1.000, 0.002, 0.013, bevel=0.0012, mat_idx=9)
    for i in range(9):
        mx = i / 8.0
        bm_add_tile_wrapping(bm, mx - 0.004, mx + 0.004, 0.955, 1.000, 0.003, 0.014, bevel=0.0012, mat_idx=9)

    grid_set = set(grid_faces)
    solid_faces = [f for f in bm.faces if f not in grid_set]
    bmesh.ops.recalc_face_normals(bm, faces=solid_faces)
    for f in grid_faces:
        f.normal_update()
        if f.normal.z < 0.0:
            f.normal_flip()
    me = bpy.data.meshes.new("TrimSheet_HighPoly")
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new("TrimSheet_HighPoly", me)
    bpy.context.collection.objects.link(obj)
    for m in mats:
        obj.data.materials.append(m)
    return obj, mats


def build_lowpoly_bake_plane():
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((1.0, 0.0, 0.0))
    v2 = bm.verts.new((1.0, 1.0, 0.0))
    v3 = bm.verts.new((0.0, 1.0, 0.0))
    f = bm.faces.new((v0, v1, v2, v3))
    f.smooth = False
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(f.loops, uvs):
        loop[uv_layer].uv = uv
    me = bpy.data.meshes.new("TrimSheet_LowPoly")
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new("TrimSheet_LowPoly", me)
    bpy.context.collection.objects.link(obj)
    mat = bpy.data.materials.new("TrimSheet_BakeTarget")
    mat.use_nodes = True
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Cycles Bake Helper + NumPy -> System Python Pillow PNG Writer
# ---------------------------------------------------------------------------

def bake_channel_to_array(lp_obj, hp_obj, size: int, bake_type: str, margin: int = 4) -> np.ndarray:
    img = bpy.data.images.new(f"_bake_{bake_type}", width=size, height=size, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"

    mat = lp_obj.data.materials[0]
    nt = mat.node_tree
    nodes = nt.nodes
    tex_node = nodes.get("BakeTarget") or nodes.new("ShaderNodeTexImage")
    tex_node.name = "BakeTarget"
    tex_node.image = img
    nodes.active = tex_node

    bpy.ops.object.select_all(action="DESELECT")
    hp_obj.select_set(True)
    lp_obj.select_set(True)
    bpy.context.view_layer.objects.active = lp_obj

    scene = bpy.context.scene
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.use_cage = False
    bake.cage_extrusion = 0.06
    bake.max_ray_distance = 0.10
    bake.margin = margin
    bake.normal_space = "TANGENT"
    bake.normal_r = "POS_X"
    bake.normal_g = "POS_Y"
    bake.normal_b = "POS_Z"

    if bake_type == "AO":
        scene.world = scene.world or bpy.data.worlds.new("BakeWorld")
        scene.world.light_settings.distance = 0.045
        bpy.ops.object.bake(type="AO")
    elif bake_type == "NORMAL":
        bpy.ops.object.bake(type="NORMAL")
    else:
        bpy.ops.object.bake(type="EMIT")

    buf = np.empty(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(size, size, 4)[:, :, :3].copy()
    # Blender Image.pixels row 0 is bottom (v=0); flip vertically for standard top-down PNG!
    arr = np.flipud(arr)
    bpy.data.images.remove(img)
    return arr


def linear_to_srgb_u8(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    srgb = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(np.maximum(a, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def linear_to_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.clip(arr, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def save_pngs_via_system_python(out_dir: str, arrays_u8: dict):
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = {}
        for filename, arr in arrays_u8.items():
            npy_path = os.path.join(tmp, filename + ".npy")
            np.save(npy_path, arr)
            manifest[filename] = {
                "npy": npy_path,
                "out": os.path.join(out_dir, filename),
            }
        manifest_path = os.path.join(tmp, "save_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        py_code = (
            "import json, numpy as np\n"
            "from PIL import Image\n"
            "with open(r'" + manifest_path + "', 'r') as f: m = json.load(f)\n"
            "for name, info in m.items():\n"
            "    arr = np.load(info['npy'])\n"
            "    mode = 'RGBA' if (arr.ndim == 3 and arr.shape[2] == 4) else 'RGB'\n"
            "    Image.fromarray(arr, mode=mode).save(info['out'])\n"
        )
        subprocess.run(["python", "-c", py_code], check=True)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    clear_scene()
    backend = configure_cycles(args.samples)
    print(f"[TrimBaker] Cycles backend: {backend}, size={args.size}x{args.size}, samples={args.samples}")

    hp_obj, mats = build_highpoly_trim()
    lp_obj = build_lowpoly_bake_plane()

    # 1. Albedo
    set_materials_bake_channel(mats, "ALBEDO")
    albedo_lin = bake_channel_to_array(lp_obj, hp_obj, args.size, "EMIT")

    # 2. Normal (Tangent Space OpenGL +Y)
    set_materials_bake_channel(mats, "BSDF")
    normal_raw = bake_channel_to_array(lp_obj, hp_obj, args.size, "NORMAL")

    # 3. AO
    ao_lin = bake_channel_to_array(lp_obj, hp_obj, args.size, "AO")

    # 4. Roughness
    set_materials_bake_channel(mats, "ROUGHNESS")
    rough_lin = bake_channel_to_array(lp_obj, hp_obj, args.size, "EMIT")

    # 5. Metallic
    set_materials_bake_channel(mats, "METALLIC")
    metal_lin = bake_channel_to_array(lp_obj, hp_obj, args.size, "EMIT")

    # 6. Emission
    set_materials_bake_channel(mats, "EMISSION")
    emit_lin = bake_channel_to_array(lp_obj, hp_obj, args.size, "EMIT")

    # Pack Unity URP RGBA MaskMap: R=Metallic, G=AO, B=0, A=Smoothness
    smooth_lin = np.clip(1.0 - rough_lin[:, :, 0], 0.0, 0.95)
    orm_lin = np.stack([
        metal_lin[:, :, 0],
        ao_lin[:, :, 0],
        np.zeros_like(ao_lin[:, :, 0]),
        smooth_lin,
    ], axis=-1)

    arrays_u8 = {
        "trim_albedo.png": linear_to_srgb_u8(albedo_lin),
        "trim_normal.png": linear_to_u8(normal_raw),
        "trim_orm.png": linear_to_u8(orm_lin),
        "trim_emission.png": linear_to_srgb_u8(emit_lin),
    }
    save_pngs_via_system_python(args.out_dir, arrays_u8)

    layout = dict(TRIM_LAYOUT)
    layout["size"] = args.size
    layout["bake_backend"] = backend
    layout["orm_format"] = "Unity URP RGBA MaskMap"
    layout["orm_channels"] = {"R": "Metallic", "G": "AO", "B": "Unused (0)", "A": "Smoothness"}
    layout_path = os.path.join(args.out_dir, "trim_layout.json")
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2)

    print(
        f"[TrimBaker] Done -> {args.out_dir} | "
        f"normal_mean_B={normal_raw[:,:,2].mean():.3f}, "
        f"ao_mean={ao_lin[:,:,0].mean():.3f}, "
        f"emit_max={emit_lin.max():.3f}"
    )


if __name__ == "__main__":
    main()
