r"""
Forge3D Pure-Quad Parametric Prop Kit Generator (Blender 5.2.1 bpy + bmesh)
===========================================================================
Generates 4 cohesive Golden-Hour Indian Bazaar / Jugaad Workshop props built
strictly from clean quads (quad_ratio >= 0.95) with:
  - 0 non-manifold edges, 0 loose verts, 0 zero-area faces, outward normals
  - Grounded pivot (minZ == 0.000m, centered X/Y == 0)
  - Weighted Face Normals (use_smooth + >=38 deg sharp edges + WEIGHTED_NORMAL)
  - Single shared Master Trim Sheet material (1024x1024) + clean band UVs
  - Vertex Color Attribute `Col_Forge3D` (BYTE_COLOR, CORNER):
      R = AO Cavity, G = Curvature, B = Height Gradient, A = Wind/Glow
  - Dual export per prop: clean quad .obj AND .glb + prop_kit_stats.json

Props:
  1. chai_cart_stall       (~1,600 - 2,400 tris, >=95% quads)
  2. jugaad_street_lantern (~500 - 900 tris, >=95% quads)
  3. bazaar_arch_pillar    (~500 - 900 tris, >=95% quads)
  4. jugaad_workbench_prop (~600 - 1,000 tris, >=95% quads)

Usage:
  blender -b -P prop_kit_generator.py -- [--out-dir ./out/env_quad_showcase]
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree


DEFAULT_OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "out",
    "env_quad_showcase",
)

# Fallback layout if trim_layout.json isn't adjacent (matches trim_sheet_baker.py)
DEFAULT_BANDS = {
    "sandstone_masonry":   (0.000, 0.090),
    "sandstone_molding":   (0.090, 0.125),
    "sandstone_cap":       (0.125, 0.160),
    "sandstone_pavers":    (0.160, 0.235),
    "teak_planks":         (0.235, 0.325),
    "turquoise_trim":      (0.325, 0.360),
    "marigold_trim":       (0.360, 0.395),
    "terracotta_clay":     (0.395, 0.455),
    "terracotta_tiles":    (0.455, 0.520),
    "geometric_frieze":    (0.520, 0.575),
    "foliage_leaves":      (0.575, 0.625),
    "hammered_copper":     (0.625, 0.685),
    "riveted_brass":       (0.685, 0.735),
    "charcoal_iron":       (0.735, 0.785),
    "iron_brackets_bolts": (0.785, 0.830),
    "duct_tape":           (0.830, 0.865),
    "jugaad_cyan":         (0.865, 0.900),
    "bazaar_fabric":       (0.900, 0.955),
    "lantern_glass":       (0.955, 1.000),
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Generate All-Quad Bazaar Prop Kit")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output root directory")
    ap.add_argument("--trim-dir", default="", help="Optional trim_sheet directory override")
    return ap.parse_args(argv)


def load_trim_bands(trim_dir: str) -> dict:
    layout_path = os.path.join(trim_dir, "trim_layout.json")
    if os.path.isfile(layout_path):
        with open(layout_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: (float(v["v_min"]), float(v["v_max"])) for k, v in data["bands"].items()}
    return dict(DEFAULT_BANDS)


# ---------------------------------------------------------------------------
# Shared Master Trim Material Factory
# ---------------------------------------------------------------------------

def create_master_trim_material(trim_dir: str) -> bpy.types.Material:
    mat = bpy.data.materials.new("Mat_Forge3D_BazaarTrim")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (360, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def load_img(fname: str, colorspace: str):
        p = os.path.join(trim_dir, fname)
        if not os.path.isfile(p):
            return None
        img = bpy.data.images.load(p, check_existing=True)
        img.colorspace_settings.name = colorspace
        return img

    albedo_img = load_img("trim_albedo.png", "sRGB")
    normal_img = load_img("trim_normal.png", "Non-Color")
    orm_img = load_img("trim_orm.png", "Non-Color")
    emit_img = load_img("trim_emission.png", "sRGB")

    if albedo_img:
        tex_a = nodes.new("ShaderNodeTexImage")
        tex_a.image = albedo_img
        tex_a.location = (-480, 120)
        links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

    if orm_img:
        # Unity URP RGBA MaskMap: R=Metallic, G=AO, B=0, A=Smoothness
        tex_orm = nodes.new("ShaderNodeTexImage")
        tex_orm.image = orm_img
        tex_orm.location = (-480, -140)
        sep_orm = nodes.new("ShaderNodeSeparateColor")
        sep_orm.location = (-160, -140)
        links.new(tex_orm.outputs["Color"], sep_orm.inputs["Color"])
        links.new(sep_orm.outputs["Red"], bsdf.inputs["Metallic"])

        inv_smooth = nodes.new("ShaderNodeMath")
        inv_smooth.operation = "SUBTRACT"
        inv_smooth.use_clamp = True
        inv_smooth.inputs[0].default_value = 1.0
        inv_smooth.location = (60, -180)
        links.new(tex_orm.outputs["Alpha"], inv_smooth.inputs[1])
        links.new(inv_smooth.outputs["Value"], bsdf.inputs["Roughness"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.26

    if normal_img:
        tex_n = nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        tex_n.location = (-480, -380)
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.location = (80, -340)
        nmap.inputs["Strength"].default_value = 0.38
        links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emit_img:
        tex_e = nodes.new("ShaderNodeTexImage")
        tex_e.image = emit_img
        tex_e.location = (-480, -620)
        links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 2.6

    return mat


# ---------------------------------------------------------------------------
# Pure-Quad BMesh Helpers + Trim UV Mapping + Wind Tagging
# ---------------------------------------------------------------------------

def get_band_v(bands: dict, band_key: str, v_inset: float = 0.006) -> tuple[float, float]:
    v0, v1 = bands[band_key]
    pad = min(v_inset, (v1 - v0) * 0.12)
    return v0 + pad, v1 - pad


def ensure_wind_layer(bm: bmesh.types.BMesh):
    return bm.loops.layers.float.get("WindMask") or bm.loops.layers.float.new("WindMask")


def tag_faces_wind(bm: bmesh.types.BMesh, faces, wind_fn):
    wl = ensure_wind_layer(bm)
    for f in faces:
        if not f.is_valid:
            continue
        for l in f.loops:
            l[wl] = float(max(0.0, min(1.0, wind_fn(l.vert.co))))


def assign_box_trim_uvs(
    bm: bmesh.types.BMesh,
    uv_layer,
    faces,
    bands: dict,
    band_key: str,
    aspect_mult: float = 1.0,
    v_inset: float = 0.006,
):
    vmin, vmax = get_band_v(bands, band_key, v_inset)
    band_h = max(vmax - vmin, 1e-4)
    up_world = Vector((0.0, 0.0, 1.0))
    for f in faces:
        if not f.is_valid:
            continue
        f.normal_update()
        n = f.normal
        az = abs(n.z)
        coords = []
        if az >= 0.7071:
            for l in f.loops:
                p = l.vert.co
                coords.append((p.x, p.y))
        else:
            u_dir = up_world.cross(n)
            if u_dir.length < 1e-5:
                u_dir = Vector((1.0, 0.0, 0.0))
            else:
                u_dir.normalize()
            v_dir = n.cross(u_dir).normalized()
            for l in f.loops:
                p = l.vert.co
                coords.append((p.dot(u_dir), p.dot(v_dir)))

        us = [c[0] for c in coords]
        vs = [c[1] for c in coords]
        u0, u1 = min(us), max(us)
        v0_l, v1_l = min(vs), max(vs)
        du = max(u1 - u0, 1e-4)
        dv = max(v1_l - v0_l, 1e-4)

        if dv < 0.025:
            # Map thin bevels/lips into calm solid center of the band while keeping 1:1 texel aspect
            v_lo = vmin + 0.35 * band_h
            v_hi = vmax - 0.35 * band_h
            sub_h = max(v_hi - v_lo, 1e-4)
            span_u = (du / dv) * sub_h * aspect_mult
        else:
            v_lo = vmin
            v_hi = vmax
            span_u = (du / dv) * band_h * aspect_mult

        for l, (cu, cv) in zip(f.loops, coords):
            nu = ((cu - u0) / du) * span_u
            nv = (cv - v0_l) / dv
            l[uv_layer].uv = (nu, v_lo + nv * (v_hi - v_lo))


def bm_add_quad_box(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    center,
    size,
    rot_euler=(0.0, 0.0, 0.0),
    band_key="teak_planks",
    bevel=0.0,
    aspect_mult=1.0,
    v_inset=0.006,
    taper_top=(1.0, 1.0),
    wind_fn=None,
    u_scale=None,
):
    """Creates a clean all-quad box (segments=2 when beveled -> 0 triangles!)."""
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    sx, sy, sz = size
    tx, ty = taper_top
    for v in verts:
        z_t = 1.0 if v.co.z > 0 else 0.0
        v.co.x *= sx * (tx if z_t else 1.0)
        v.co.y *= sy * (ty if z_t else 1.0)
        v.co.z *= sz

    faces = list({f for v in verts for f in v.link_faces})
    edges = list({e for v in verts for e in v.link_edges})

    if bevel > 0.0:
        b_amt = min(bevel, sx * 0.28, sy * 0.28, sz * 0.28)
        b_ret = bmesh.ops.bevel(bm, geom=edges, offset=b_amt, segments=2, profile=0.5, affect="EDGES")
        b_verts = [v for v in b_ret.get("verts", []) if v.is_valid]
        faces = list(
            {f for v in b_verts for f in v.link_faces if f.is_valid}
            | {f for f in b_ret.get("faces", []) if f.is_valid}
        )
        verts = list({v for f in faces for v in f.verts})

    xform = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xform, verts=verts)

    assign_box_trim_uvs(bm, uv_layer, faces, bands, band_key, aspect_mult=aspect_mult, v_inset=v_inset)
    if wind_fn:
        tag_faces_wind(bm, faces, wind_fn)
    return faces


def _quad_grid_cap_indices(m: int):
    """Maps a boundary ring of length 4*m onto an (m+1)x(m+1) quad grid.
    Returns (interior_uv_coords, grid_index_matrix) where boundary indices are [0..4m-1]."""
    ring_pos = []
    # Trace perimeter of [-1, 1]^2 in CCW order: bottom -> right -> top -> left
    for i in range(m):
        ring_pos.append((-1.0 + 2.0 * i / m, -1.0))
    for i in range(m):
        ring_pos.append((1.0, -1.0 + 2.0 * i / m))
    for i in range(m):
        ring_pos.append((1.0 - 2.0 * i / m, 1.0))
    for i in range(m):
        ring_pos.append((-1.0, 1.0 - 2.0 * i / m))

    # Map perimeter index to (gx, gy) on (m+1)x(m+1) grid
    grid = [[-1] * (m + 1) for _ in range(m + 1)]
    for i in range(m):
        grid[0][i] = i
        grid[i][m] = m + i
        grid[m][m - i] = 2 * m + i
        grid[m - i][0] = 3 * m + i
    return grid


def _cap_ring_with_quads(bm: bmesh.types.BMesh, ring_verts, z_pos: float, center_xy: Vector, radius: float, reverse: bool = False):
    """Caps a circular ring of N = 4*m vertices using an m x m pure quad grid (0 triangles!)."""
    n = len(ring_verts)
    if n == 4:
        vs = list(reversed(ring_verts)) if reverse else list(ring_verts)
        return [bm.faces.new(vs)]
    if n == 6:
        # Hexagon -> 2 clean quads!
        v = list(reversed(ring_verts)) if reverse else list(ring_verts)
        return [
            bm.faces.new((v[0], v[1], v[2], v[3])),
            bm.faces.new((v[3], v[4], v[5], v[0])),
        ]
    assert n % 4 == 0, f"Quad cap requires N divisible by 4 or 6, got {n}"
    m = n // 4
    grid_idx = _quad_grid_cap_indices(m)
    vert_grid = [[None] * (m + 1) for _ in range(m + 1)]

    # Project ring angles smoothly onto disc interior
    for gy in range(m + 1):
        for gx in range(m + 1):
            idx = grid_idx[gy][gx]
            if idx != -1:
                vert_grid[gy][gx] = ring_verts[idx]
            else:
                sx = (gx / m) * 2.0 - 1.0
                sy = (gy / m) * 2.0 - 1.0
                # Elliptical square-to-disc mapping for even quad distribution
                dx = sx * math.sqrt(max(0.0, 1.0 - 0.5 * sy * sy))
                dy = sy * math.sqrt(max(0.0, 1.0 - 0.5 * sx * sx))
                p = Vector((center_xy.x + dx * radius, center_xy.y + dy * radius, z_pos))
                vert_grid[gy][gx] = bm.verts.new(p)

    new_faces = []
    for gy in range(m):
        for gx in range(m):
            v0 = vert_grid[gy][gx]
            v1 = vert_grid[gy][gx + 1]
            v2 = vert_grid[gy + 1][gx + 1]
            v3 = vert_grid[gy + 1][gx]
            verts_f = (v3, v2, v1, v0) if reverse else (v0, v1, v2, v3)
            new_faces.append(bm.faces.new(verts_f))
    return new_faces


def _assign_planar_cap_uvs(cap_faces, uv_layer, vmin: float, vmax: float, center_xy: Vector, radius: float):
    band_h = max(vmax - vmin, 1e-4)
    v_lo = vmin + 0.25 * band_h
    v_hi = vmax - 0.25 * band_h
    sub_h = max(v_hi - v_lo, 1e-4)
    inv_d = 1.0 / max(2.0 * radius, 1e-4)
    for f in cap_faces:
        for l in f.loops:
            dx = (l.vert.co.x - center_xy.x) * inv_d + 0.5
            dy = (l.vert.co.y - center_xy.y) * inv_d
            l[uv_layer].uv = (dx * sub_h, v_lo + dy * sub_h)


def bm_add_quad_lathe_banded(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    profile_rz_band: list[tuple[float, float, str]],
    segs: int = 12,
    center=(0.0, 0.0, 0.0),
    rot_euler=(0.0, 0.0, 0.0),
    cap_bottom=True,
    cap_top=True,
    u_rep=None,
    v_inset=0.006,
    phase_offset=0.0,
):
    """Revolved 100%-quad solid where each ring interval targets a Trim Sheet band with 1:1 UV aspect."""
    rings = []
    for r, z, _ in profile_rz_band:
        ring = []
        for s in range(segs):
            ang = phase_offset + (2.0 * math.pi * s) / segs
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)

    faces = []
    n_rings = len(rings)
    for ri in range(n_rings - 1):
        r0, z0, bkey = profile_rz_band[ri]
        r1, z1, _ = profile_rz_band[ri + 1]
        vmin, vmax = get_band_v(bands, bkey, v_inset)
        band_h = max(vmax - vmin, 1e-4)
        slant = math.hypot(r1 - r0, z1 - z0)
        circ = math.pi * (r0 + r1)
        if slant < 0.025:
            v_lo = vmin + 0.35 * band_h
            v_hi = vmax - 0.35 * band_h
        else:
            v_lo, v_hi = vmin, vmax
        v_span = max(v_hi - v_lo, 1e-4)
        eff_u_rep = u_rep if u_rep is not None else (circ / max(slant, 1e-4)) * v_span

        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            u0 = (s / segs) * eff_u_rep
            u1 = ((s + 1) / segs) * eff_u_rep
            uvs = [(u0, v_lo), (u1, v_lo), (u1, v_hi), (u0, v_hi)]
            for l, uv in zip(f.loops, uvs):
                l[uv_layer].uv = uv
            faces.append(f)

    if cap_bottom and profile_rz_band[0][0] > 1e-4:
        vmin, vmax = get_band_v(bands, profile_rz_band[0][2], v_inset)
        cap_f = _cap_ring_with_quads(bm, rings[0], profile_rz_band[0][1], Vector((0.0, 0.0)), profile_rz_band[0][0], reverse=True)
        _assign_planar_cap_uvs(cap_f, uv_layer, vmin, vmax, Vector((0.0, 0.0)), profile_rz_band[0][0])
        faces.extend(cap_f)

    if cap_top and profile_rz_band[-1][0] > 1e-4:
        vmin, vmax = get_band_v(bands, profile_rz_band[-2][2], v_inset)
        cap_f = _cap_ring_with_quads(bm, rings[-1], profile_rz_band[-1][1], Vector((0.0, 0.0)), profile_rz_band[-1][0], reverse=False)
        _assign_planar_cap_uvs(cap_f, uv_layer, vmin, vmax, Vector((0.0, 0.0)), profile_rz_band[-1][0])
        faces.extend(cap_f)

    all_verts = list({v for f in faces for v in f.verts})
    xform = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xform, verts=all_verts)
    return faces


def bm_add_quad_spoked_wheel(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    center,
    radius: float = 0.27,
    rim_thick: float = 0.036,
    width: float = 0.048,
):
    """Builds a single connected 100%-quad spoked wheel: 12-gon rim + 6 slender parallel-width quad spokes."""
    r_out = radius
    r_in = radius - rim_thick
    r_hub = 0.056
    hw = width * 0.5
    spoke_hw = 0.0135  # 2.7cm constant parallel spoke width!
    n_spokes = 6
    segs = n_spokes * 4  # 24 verts -> 12-gon rim + 6 parallel-width spokes + 6x6 quad hub cap!

    d_in = math.asin(min(0.9, spoke_hw / max(r_in, 1e-4)))
    d_hub = math.asin(min(0.9, spoke_hw / max(r_hub, 1e-4)))
    corner_15 = math.radians(15.0)
    corner_45 = math.radians(45.0)

    ro_f, ro_b, ri_f, ri_b, rh_f, rh_b = [], [], [], [], [], []
    spoke_slots = set()

    for k in range(n_spokes):
        t0 = k * (math.pi / 3.0)  # 60 deg per spoke
        spoke_slots.add(len(ro_f))

        # Outer 12-gon chord endpoints around t0 (at t0 - 15 deg and t0 + 15 deg)
        p_c0 = Vector((r_out * math.cos(t0 - corner_15), r_out * math.sin(t0 - corner_15)))
        p_c1 = Vector((r_out * math.cos(t0 + corner_15), r_out * math.sin(t0 + corner_15)))
        # Spoke-aligned points projected collinearly onto the 12-gon flat edge
        d_out = math.asin(min(0.9, spoke_hw / max(r_out, 1e-4)))
        t_frac_l = (corner_15 - d_out) / (2.0 * corner_15)
        t_frac_r = (corner_15 + d_out) / (2.0 * corner_15)
        p_ro_0 = p_c0.lerp(p_c1, t_frac_l)
        p_ro_1 = p_c0.lerp(p_c1, t_frac_r)
        p_ro_2 = p_c1
        p_ro_3 = Vector((r_out * math.cos(t0 + corner_45), r_out * math.sin(t0 + corner_45)))

        angles_ri = [t0 - d_in, t0 + d_in, t0 + corner_15, t0 + corner_45]
        angles_rh = [t0 - d_hub, t0 + d_hub, t0 + corner_15, t0 + corner_45]

        for p_ro, a_ri, a_rh in zip((p_ro_0, p_ro_1, p_ro_2, p_ro_3), angles_ri, angles_rh):
            ro_f.append(bm.verts.new((p_ro.x, p_ro.y, -hw)))
            ro_b.append(bm.verts.new((p_ro.x, p_ro.y, +hw)))
            ri_f.append(bm.verts.new((r_in * math.cos(a_ri), r_in * math.sin(a_ri), -hw)))
            ri_b.append(bm.verts.new((r_in * math.cos(a_ri), r_in * math.sin(a_ri), +hw)))
            rh_f.append(bm.verts.new((r_hub * math.cos(a_rh), r_hub * math.sin(a_rh), -hw * 1.15)))
            rh_b.append(bm.verts.new((r_hub * math.cos(a_rh), r_hub * math.sin(a_rh), +hw * 1.15)))

    vmin_ir, vmax_ir = get_band_v(bands, "charcoal_iron")
    vmin_tk, vmax_tk = get_band_v(bands, "teak_planks")
    vmin_br, vmax_br = get_band_v(bands, "riveted_brass")

    def quad_1to1_uv(f, vmin, vmax):
        vs = [l.vert.co for l in f.loops]
        w_3d = 0.5 * ((vs[1] - vs[0]).length + (vs[2] - vs[3]).length)
        h_3d = 0.5 * ((vs[2] - vs[1]).length + (vs[3] - vs[0]).length)
        band_h = max(vmax - vmin, 1e-4)
        if h_3d < 0.025:
            v_lo = vmin + 0.35 * band_h
            v_hi = vmax - 0.35 * band_h
        else:
            v_lo, v_hi = vmin, vmax
        dv_uv = max(v_hi - v_lo, 1e-4)
        du_uv = (w_3d / max(h_3d, 1e-4)) * dv_uv
        for l, uv in zip(f.loops, [(0.0, v_lo), (du_uv, v_lo), (du_uv, v_hi), (0.0, v_hi)]):
            l[uv_layer].uv = uv

    faces = []
    for s in range(segs):
        sn = (s + 1) % segs
        f_out = bm.faces.new((ro_f[s], ro_f[sn], ro_b[sn], ro_b[s]))
        quad_1to1_uv(f_out, vmin_ir, vmax_ir)
        f_sf = bm.faces.new((ri_f[s], ri_f[sn], ro_f[sn], ro_f[s]))
        quad_1to1_uv(f_sf, vmin_ir, vmax_ir)
        f_sb = bm.faces.new((ro_b[s], ro_b[sn], ri_b[sn], ri_b[s]))
        quad_1to1_uv(f_sb, vmin_ir, vmax_ir)
        faces.extend((f_out, f_sf, f_sb))

        if s not in spoke_slots:
            f_in = bm.faces.new((ri_b[s], ri_b[sn], ri_f[sn], ri_f[s]))
            quad_1to1_uv(f_in, vmin_ir, vmax_ir)
            f_hub = bm.faces.new((rh_f[s], rh_f[sn], rh_b[sn], rh_b[s]))
            quad_1to1_uv(f_hub, vmin_br, vmax_br)
            faces.extend((f_in, f_hub))
        else:
            # Slender parallel-width quad spoke (4 pure quads per spoke!)
            f1 = bm.faces.new((rh_f[s], rh_f[sn], ri_f[sn], ri_f[s]))
            f2 = bm.faces.new((ri_b[s], ri_b[sn], rh_b[sn], rh_b[s]))
            f3 = bm.faces.new((rh_f[s], ri_f[s], ri_b[s], rh_b[s]))
            f4 = bm.faces.new((ri_f[sn], rh_f[sn], rh_b[sn], ri_b[sn]))
            for fs in (f1, f2, f3, f4):
                quad_1to1_uv(fs, vmin_tk, vmax_tk)
                faces.append(fs)

    # Pure-quad 6x6 hub caps (0 triangles!)
    cap_f = _cap_ring_with_quads(bm, rh_f, -hw * 1.15, Vector((0.0, 0.0)), r_hub, reverse=True)
    cap_b = _cap_ring_with_quads(bm, rh_b, +hw * 1.15, Vector((0.0, 0.0)), r_hub, reverse=False)
    _assign_planar_cap_uvs(cap_f, uv_layer, vmin_br, vmax_br, Vector((0.0, 0.0)), r_hub)
    _assign_planar_cap_uvs(cap_b, uv_layer, vmin_br, vmax_br, Vector((0.0, 0.0)), r_hub)
    faces.extend(cap_f)
    faces.extend(cap_b)

    all_verts = list({v for f in faces for v in f.verts})
    xform = Matrix.Translation(Vector(center)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xform, verts=all_verts)
    return faces


def bm_add_quad_lathe(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    profile_rz: list[tuple[float, float]],
    segs: int = 12,
    center=(0.0, 0.0, 0.0),
    rot_euler=(0.0, 0.0, 0.0),
    band_key="hammered_copper",
    cap_bottom=True,
    cap_top=True,
    u_rep=None,
    v_inset=0.006,
    phase_offset=0.0,
):
    """Builds a revolved 100%-quad solid from [(radius, z), ...] with pure-quad grid caps and 1:1 UVs."""
    vmin, vmax = get_band_v(bands, band_key, v_inset)
    band_h = max(vmax - vmin, 1e-4)
    rings = []
    for r, z in profile_rz:
        ring = []
        for s in range(segs):
            ang = phase_offset + (2.0 * math.pi * s) / segs
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)

    # Compute cumulative arc length along profile for smooth continuous V
    arc_lens = [0.0]
    for ri in range(len(profile_rz) - 1):
        r0, z0 = profile_rz[ri]
        r1, z1 = profile_rz[ri + 1]
        arc_lens.append(arc_lens[-1] + math.hypot(r1 - r0, z1 - z0))
    total_arc = max(arc_lens[-1], 1e-4)

    faces = []
    n_rings = len(rings)
    for ri in range(n_rings - 1):
        r0, _ = profile_rz[ri]
        r1, _ = profile_rz[ri + 1]
        seg_arc = max(arc_lens[ri + 1] - arc_lens[ri], 1e-4)
        v_lo = vmin + (arc_lens[ri] / total_arc) * band_h
        v_hi = vmin + (arc_lens[ri + 1] / total_arc) * band_h
        v_span = max(v_hi - v_lo, 1e-4)
        circ = math.pi * (r0 + r1)
        eff_u_rep = u_rep if u_rep is not None else (circ / seg_arc) * v_span
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            u0 = (s / segs) * eff_u_rep
            u1 = ((s + 1) / segs) * eff_u_rep
            uvs = [(u0, v_lo), (u1, v_lo), (u1, v_hi), (u0, v_hi)]
            for l, uv in zip(f.loops, uvs):
                l[uv_layer].uv = uv
            faces.append(f)

    if cap_bottom and profile_rz[0][0] > 1e-4:
        cap_f = _cap_ring_with_quads(bm, rings[0], profile_rz[0][1], Vector((0.0, 0.0)), profile_rz[0][0], reverse=True)
        _assign_planar_cap_uvs(cap_f, uv_layer, vmin, vmax, Vector((0.0, 0.0)), profile_rz[0][0])
        faces.extend(cap_f)

    if cap_top and profile_rz[-1][0] > 1e-4:
        cap_f = _cap_ring_with_quads(bm, rings[-1], profile_rz[-1][1], Vector((0.0, 0.0)), profile_rz[-1][0], reverse=False)
        _assign_planar_cap_uvs(cap_f, uv_layer, vmin, vmax, Vector((0.0, 0.0)), profile_rz[-1][0])
        faces.extend(cap_f)

    all_verts = list({v for f in faces for v in f.verts})
    xform = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xform, verts=all_verts)
    return faces


def bm_add_quad_tube(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    path_points: list[Vector],
    radii,
    segs: int = 8,
    closed_loop: bool = False,
    cap_ends: bool = True,
    band_key: str = "charcoal_iron",
    u_rep: float = None,
    v_inset: float = 0.006,
):
    """Sweeps an all-quad tube using parallel transport frames (0 twist artifacts, 100% quads, 1:1 UVs)."""
    vmin, vmax = get_band_v(bands, band_key, v_inset)
    band_h = max(vmax - vmin, 1e-4)
    v_lo = vmin + 0.20 * band_h
    v_hi = vmax - 0.20 * band_h
    v_span = max(v_hi - v_lo, 1e-4)

    pts = [Vector(p) for p in path_points]
    n_pts = len(pts)
    if isinstance(radii, (int, float)):
        r_list = [float(radii)] * n_pts
    else:
        r_list = [float(r) for r in radii]

    tans = []
    for i in range(n_pts):
        if closed_loop:
            t = pts[(i + 1) % n_pts] - pts[(i - 1) % n_pts]
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == n_pts - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tans.append(t.normalized() if t.length > 1e-6 else Vector((0, 0, 1)))

    ref = Vector((0, 0, 1)) if abs(tans[0].z) < 0.9 else Vector((1, 0, 0))
    normal = tans[0].cross(ref).normalized()
    binormal = tans[0].cross(normal).normalized()

    rings = []
    ring_frames = []
    for i in range(n_pts):
        if i > 0:
            rot_q = tans[i - 1].rotation_difference(tans[i])
            normal = (rot_q @ normal).normalized()
            binormal = tans[i].cross(normal).normalized()
        ring_frames.append((normal.copy(), binormal.copy()))
        ring = []
        r = r_list[i]
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            offset = (normal * math.cos(ang) + binormal * math.sin(ang)) * r
            ring.append(bm.verts.new(pts[i] + offset))
        rings.append(ring)

    faces = []
    seg_count = n_pts if closed_loop else n_pts - 1
    u_acc = 0.0
    for i in range(seg_count):
        ni = (i + 1) % n_pts
        seg_len = (pts[ni] - pts[i]).length
        circ = max(math.pi * (r_list[i] + r_list[ni]), 1e-4)
        if u_rep is not None:
            du = (1.0 / max(seg_count, 1)) * u_rep
        else:
            du = (seg_len / circ) * v_span
        u0, u1 = u_acc, u_acc + du
        u_acc = u1
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[ni][sn], rings[ni][s]))
            v0 = v_lo + (s / segs) * v_span
            v1 = v_lo + ((s + 1) / segs) * v_span
            for l, uv in zip(f.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                l[uv_layer].uv = uv
            faces.append(f)

    if not closed_loop and cap_ends:
        for idx, rev in ((0, True), (n_pts - 1, False)):
            ring_v = rings[idx]
            fn, fb = ring_frames[idx]
            r_end = max(r_list[idx], 1e-4)
            c_pt = pts[idx]

            def _cap_uv(vert):
                rel = vert.co - c_pt
                ux = 0.5 * (rel.dot(fn) / r_end + 1.0)
                vy = 0.5 * (rel.dot(fb) / r_end + 1.0)
                return (ux * v_span, v_lo + vy * v_span)

            if segs == 4:
                vs = list(reversed(ring_v)) if rev else list(ring_v)
                f = bm.faces.new(vs)
                for l in f.loops:
                    l[uv_layer].uv = _cap_uv(l.vert)
                faces.append(f)
            elif segs == 8:
                c = sum((v.co for v in ring_v), Vector((0, 0, 0))) / 8.0
                cv = bm.verts.new(c)
                for k in range(0, 8, 2):
                    v0 = ring_v[k]
                    v1 = ring_v[(k + 1) % 8]
                    v2 = ring_v[(k + 2) % 8]
                    verts_f = (cv, v2, v1, v0) if rev else (cv, v0, v1, v2)
                    f = bm.faces.new(verts_f)
                    for l in f.loops:
                        l[uv_layer].uv = _cap_uv(l.vert)
                    faces.append(f)
    return faces


def bm_add_quad_sheet_solid(
    bm: bmesh.types.BMesh,
    uv_layer,
    bands: dict,
    grid_pts: list[list[Vector]],
    thickness: float,
    band_key: str,
    u_rep: float = None,
    v_inset: float = 0.006,
    wind_fn=None,
    v_sub_range: tuple[float, float] = None,
):
    """Given an (ny+1)x(nx+1) grid of 3D points, extrudes a watertight solid quad shell with 1:1 UVs."""
    ny = len(grid_pts) - 1
    nx = len(grid_pts[0]) - 1
    vmin, vmax = get_band_v(bands, band_key, v_inset)
    if v_sub_range is not None:
        v_lo, v_hi = v_sub_range
    else:
        v_lo, v_hi = vmin, vmax
    v_span = max(v_hi - v_lo, 1e-4)

    # Measure 3D arc lengths along U (i) and V (j) for 1:1 UV aspect ratio
    u_dists = [0.0]
    for i in range(nx):
        d = sum((Vector(grid_pts[j][i + 1]) - Vector(grid_pts[j][i])).length for j in range(ny + 1)) / float(ny + 1)
        u_dists.append(u_dists[-1] + d)
    v_dists = [0.0]
    for j in range(ny):
        d = sum((Vector(grid_pts[j + 1][i]) - Vector(grid_pts[j][i])).length for i in range(nx + 1)) / float(nx + 1)
        v_dists.append(v_dists[-1] + d)
    w_3d = max(u_dists[-1], 1e-4)
    h_3d = max(v_dists[-1], 1e-4)
    eff_u_rep = u_rep if u_rep is not None else (w_3d / h_3d) * v_span

    top_v = [[None] * (nx + 1) for _ in range(ny + 1)]
    bot_v = [[None] * (nx + 1) for _ in range(ny + 1)]
    for j in range(ny + 1):
        for i in range(nx + 1):
            p = Vector(grid_pts[j][i])
            px0 = Vector(grid_pts[j][max(0, i - 1)])
            px1 = Vector(grid_pts[j][min(nx, i + 1)])
            py0 = Vector(grid_pts[max(0, j - 1)][i])
            py1 = Vector(grid_pts[min(ny, j + 1)][i])
            n = (px1 - px0).cross(py1 - py0)
            n = n.normalized() if n.length > 1e-6 else Vector((0, 0, 1))
            top_v[j][i] = bm.verts.new(p + n * (0.5 * thickness))
            bot_v[j][i] = bm.verts.new(p - n * (0.5 * thickness))

    faces = []
    for j in range(ny):
        v0 = v_lo + (v_dists[j] / h_3d) * v_span
        v1 = v_lo + (v_dists[j + 1] / h_3d) * v_span
        for i in range(nx):
            u0 = (u_dists[i] / w_3d) * eff_u_rep
            u1 = (u_dists[i + 1] / w_3d) * eff_u_rep
            ft = bm.faces.new((top_v[j][i], top_v[j][i + 1], top_v[j + 1][i + 1], top_v[j + 1][i]))
            fb = bm.faces.new((bot_v[j][i], bot_v[j + 1][i], bot_v[j + 1][i + 1], bot_v[j][i + 1]))
            for l, uv in zip(ft.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                l[uv_layer].uv = uv
            for l, uv in zip(fb.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                l[uv_layer].uv = uv
            faces.extend((ft, fb))

    # Perimeter side walls (all quads, 1:1 calm-band edge UVs!)
    band_h = max(vmax - vmin, 1e-4)
    ev_lo = vmin + 0.35 * band_h
    ev_hi = vmax - 0.35 * band_h
    ev_h = max(ev_hi - ev_lo, 1e-4)
    for i in range(nx):
        u0 = (u_dists[i] / w_3d) * eff_u_rep
        u1 = (u_dists[i + 1] / w_3d) * eff_u_rep
        f_front = bm.faces.new((bot_v[0][i], bot_v[0][i + 1], top_v[0][i + 1], top_v[0][i]))
        f_back = bm.faces.new((top_v[ny][i], top_v[ny][i + 1], bot_v[ny][i + 1], bot_v[ny][i]))
        for l, uv in zip(f_front.loops, [(u0, ev_lo), (u1, ev_lo), (u1, ev_hi), (u0, ev_hi)]):
            l[uv_layer].uv = uv
        for l, uv in zip(f_back.loops, [(u0, ev_lo), (u1, ev_lo), (u1, ev_hi), (u0, ev_hi)]):
            l[uv_layer].uv = uv
        faces.extend((f_front, f_back))
    for j in range(ny):
        v0 = v_lo + (v_dists[j] / h_3d) * v_span
        v1 = v_lo + (v_dists[j + 1] / h_3d) * v_span
        f_left = bm.faces.new((top_v[j][0], top_v[j + 1][0], bot_v[j + 1][0], bot_v[j][0]))
        f_right = bm.faces.new((bot_v[j][nx], bot_v[j + 1][nx], top_v[j + 1][nx], top_v[j][nx]))
        for l, uv in zip(f_left.loops, [(0.0, v0), (0.0, v1), (ev_h, v1), (ev_h, v0)]):
            l[uv_layer].uv = uv
        for l, uv in zip(f_right.loops, [(0.0, v0), (0.0, v1), (ev_h, v1), (ev_h, v0)]):
            l[uv_layer].uv = uv
        faces.extend((f_left, f_right))

    if wind_fn:
        tag_faces_wind(bm, faces, wind_fn)
    return faces


# ---------------------------------------------------------------------------
# Prop 1: Chai Cart Stall (~1,600 - 2,400 tris, >=95% quads)
# ---------------------------------------------------------------------------

def build_chai_cart_stall(bands: dict) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Tapered wooden cart body + painted accent trims + tiled counter top
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.53), (1.16, 0.68, 0.50), band_key="teak_planks", bevel=0.0, taper_top=(1.08, 1.08))
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.33), (1.19, 0.71, 0.07), band_key="turquoise_trim", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.74), (1.28, 0.77, 0.06), band_key="marigold_trim", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.80), (1.32, 0.82, 0.055), band_key="terracotta_tiles", bevel=0.010)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, -0.375, 0.54), (0.86, 0.035, 0.24), band_key="geometric_frieze", bevel=0.0)

    # 2. Rear support legs (grounded at Z=0, iron shoe -> teak leg = 1 connected shell each)
    for sx in (-0.42, 0.42):
        leg_prof = [
            (0.052, 0.00, "charcoal_iron"), (0.052, 0.06, "charcoal_iron"),
            (0.044, 0.07, "teak_planks"), (0.044, 0.34, "teak_planks")
        ]
        bm_add_quad_lathe_banded(bm, uv_layer, bands, leg_prof, segs=4, center=(sx, 0.26, 0.0), phase_offset=math.pi / 4.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, -0.14, 0.27), (1.38, 0.055, 0.055), band_key="charcoal_iron", bevel=0.0)

    # 3. Two Iron-Rimmed 12-gon Spoked Wheels with 6 slender parallel-width quad spokes
    wheel_r = 0.27
    for side in (-1.0, 1.0):
        bm_add_quad_spoked_wheel(bm, uv_layer, bands, (side * 0.67, -0.14, wheel_r), radius=wheel_r, rim_thick=0.036, width=0.052)

    # 4. Single-Piece U-Shaped Push Handle Frame (left bar -> crossbar grip -> right bar)
    u_handle_pts = [
        Vector((0.56, -0.20, 0.72)),
        Vector((0.74, -0.20, 0.75)),
        Vector((0.88, -0.20, 0.84)),
        Vector((0.88,  0.20, 0.84)),
        Vector((0.74,  0.20, 0.75)),
        Vector((0.56,  0.20, 0.72)),
    ]
    bm_add_quad_tube(bm, uv_layer, bands, u_handle_pts, [0.018, 0.018, 0.025, 0.025, 0.018, 0.018], segs=4, cap_ends=True, band_key="charcoal_iron")

    # 5. Four Canopy Corner Posts terminating cleanly into the wooden fascia frame (NO post poke-through!)
    post_x = 0.58
    post_y = 0.34
    post_prof = [
        (0.038, 0.78, "iron_brackets_bolts"), (0.038, 0.90, "iron_brackets_bolts"),
        (0.030, 0.91, "turquoise_trim"), (0.030, 1.79, "turquoise_trim"),
        (0.036, 1.80, "riveted_brass"), (0.036, 1.845, "riveted_brass"),
    ]
    for sx in (-post_x, post_x):
        for sy in (-post_y, post_y):
            bm_add_quad_lathe_banded(bm, uv_layer, bands, post_prof, segs=4, center=(sx, sy, 0.0), phase_offset=math.pi / 4.0)

    # Clean Wooden Fascia Perimeter Frame (1 closed manifold quad loop at z = 1.845)
    fascia_pts = [
        Vector((-0.60, -0.36, 1.845)),
        Vector(( 0.60, -0.36, 1.845)),
        Vector(( 0.60,  0.36, 1.845)),
        Vector((-0.60,  0.36, 1.845)),
    ]
    bm_add_quad_tube(bm, uv_layer, bands, fascia_pts, 0.032, segs=4, closed_loop=True, band_key="teak_planks")

    # 12-segment arched awning canopy + integrated 6-scallop front & back valances sitting cleanly on fascia
    nx_c, ny_c = 12, 6
    canopy_grid = []

    def valance_row(y_val: float, z_base: float, drop: float):
        r = []
        for i in range(nx_c + 1):
            u_t = i / nx_c
            x = -0.70 + u_t * 1.40
            scallop = drop + 0.028 * abs(math.sin(u_t * math.pi * 6.0))
            r.append(Vector((x, y_val, z_base - scallop)))
        return r

    z_eave = 1.875
    canopy_grid.append(valance_row(-0.44, z_eave, 0.105))
    for j in range(ny_c + 1):
        v_t = j / ny_c
        y = -0.44 + v_t * 0.88
        arch = 0.15 * math.sin(v_t * math.pi)
        row = []
        for i in range(nx_c + 1):
            u_t = i / nx_c
            x = -0.70 + u_t * 1.40
            sag = -0.012 * abs(math.sin(u_t * math.pi * 6.0)) * (1.0 - abs(v_t - 0.5) * 1.4)
            z = z_eave + arch + sag
            row.append(Vector((x, y, z)))
        canopy_grid.append(row)
    canopy_grid.append(valance_row(0.44, z_eave, 0.105))

    def canopy_wind(p: Vector):
        edge_y = max(0.0, (abs(p.y) - 0.34) / 0.14)
        drop_z = max(0.0, (z_eave - p.z) / 0.14)
        return min(1.0, max(edge_y * 0.65, drop_z))

    bm_add_quad_sheet_solid(bm, uv_layer, bands, canopy_grid, thickness=0.020, band_key="bazaar_fabric", wind_fn=canopy_wind)

    # 6. Crisp 8-Sided Copper Chai Kettle on Brazier Stove (angled ~36 deg from hero camera for clean spout silhouette!)
    kettle_cx, kettle_cy = -0.30, -0.04
    rot_ang = math.radians(172.0)  # Spout points (-0.990, +0.139) -> ~36 deg off hero camera & 82 deg off front!
    dir_s = Vector((math.cos(rot_ang), math.sin(rot_ang), 0.0))
    dir_h = -dir_s
    kettle_stove_prof = [
        (0.122, 0.822, "charcoal_iron"), (0.132, 0.855, "charcoal_iron"),
        (0.132, 0.885, "charcoal_iron"), (0.094, 0.890, "hammered_copper"),
        (0.132, 0.945, "hammered_copper"), (0.130, 1.005, "hammered_copper"),
        (0.088, 1.058, "hammered_copper"), (0.072, 1.080, "riveted_brass"),
        (0.060, 1.100, "riveted_brass"), (0.020, 1.118, "riveted_brass"),
        (0.032, 1.136, "riveted_brass"), (0.026, 1.152, "riveted_brass"),
        (0.010, 1.162, "riveted_brass"),
    ]
    k_faces = bm_add_quad_lathe_banded(
        bm, uv_layer, bands, kettle_stove_prof, segs=8,
        center=(kettle_cx, kettle_cy, 0.0), phase_offset=rot_ang - math.pi / 8.0
    )

    def extrude_face_path(bm_inst, start_face, steps_pts_scale, bkey):
        vmin_b, vmax_b = get_band_v(bands, bkey)
        band_h = max(vmax_b - vmin_b, 1e-4)
        cur_f = start_face
        for target_pt, scale_xy in steps_pts_scale:
            ret_e = bmesh.ops.extrude_face_region(bm_inst, geom=[cur_f])
            new_geom = ret_e["geom"]
            new_faces = [g for g in new_geom if isinstance(g, bmesh.types.BMFace)]
            new_verts = [g for g in new_geom if isinstance(g, bmesh.types.BMVert)]
            nv_set = set(new_verts)
            cap_f = next(f for f in new_faces if all(v in nv_set for v in f.verts))
            bmesh.ops.delete(bm_inst, geom=[cur_f], context="FACES_ONLY")
            side_fs = list({f for v in new_verts for f in v.link_faces if f.is_valid and f is not cap_f})
            cur_c = cap_f.calc_center_median()
            for v in new_verts:
                v.co = Vector(target_pt) + (v.co - cur_c) * scale_xy
            for f in side_fs + [cap_f]:
                vs = [l.vert.co for l in f.loops]
                if len(vs) >= 4:
                    w_3d = 0.5 * ((vs[1] - vs[0]).length + (vs[2] - vs[3]).length)
                    h_3d = 0.5 * ((vs[2] - vs[1]).length + (vs[3] - vs[0]).length)
                    v_lo = vmin_b + 0.20 * band_h
                    v_hi = vmax_b - 0.20 * band_h
                    dv_uv = max(v_hi - v_lo, 1e-4)
                    du_uv = max((w_3d / max(h_3d, 1e-4)) * dv_uv, 1e-3)
                    for l, uv in zip(f.loops, [(0.0, v_lo), (du_uv, v_lo), (du_uv, v_hi), (0.0, v_hi)]):
                        l[uv_layer].uv = uv
            cur_f = cap_f

    k_center = Vector((kettle_cx, kettle_cy, 0.0))
    spout_target = max(
        [f for f in k_faces if f.is_valid and 0.94 < f.calc_center_median().z < 1.01],
        key=lambda f: (f.calc_center_median() - k_center).xy.normalized().dot(dir_s.xy)
    )
    extrude_face_path(bm, spout_target, [
        (k_center + dir_s * 0.180 + Vector((0.0, 0.0, 0.995)), 0.45),
        (k_center + dir_s * 0.245 + Vector((0.0, 0.0, 1.075)), 0.72),
        (k_center + dir_s * 0.285 + Vector((0.0, 0.0, 1.135)), 0.75),
    ], "hammered_copper")

    h_top_f = max(
        [f for f in k_faces if f.is_valid and 1.00 < f.calc_center_median().z < 1.06],
        key=lambda f: (f.calc_center_median() - k_center).xy.normalized().dot(dir_h.xy)
    )
    extrude_face_path(bm, h_top_f, [
        (k_center + dir_h * 0.165 + Vector((0.0, 0.0, 1.078)), 0.48),
        (k_center + dir_h * 0.205 + Vector((0.0, 0.0, 1.015)), 0.92),
        (k_center + dir_h * 0.185 + Vector((0.0, 0.0, 0.948)), 0.92),
        (k_center + dir_h * 0.125 + Vector((0.0, 0.0, 0.922)), 0.88),
    ], "riveted_brass")

    # Brass Serving Tray (5x3 pure-quad solid grid) + 3 Taller Flared Matte Terracotta Clay Kulhads!
    tray_grid = []
    for j in range(4):
        ty = -0.20 + (j / 3.0) * 0.28
        row = []
        for i in range(6):
            tx = 0.02 + (i / 5.0) * 0.40
            row.append(Vector((tx, ty, 0.832)))
        tray_grid.append(row)
    tray_faces = bm_add_quad_sheet_solid(bm, uv_layer, bands, tray_grid, thickness=0.022, band_key="riveted_brass")
    for f in tray_faces:
        f.normal_update()
    tray_top_quads = sorted(
        [f for f in tray_faces if f.normal.z > 0.8],
        key=lambda f: (round(f.calc_center_median().y, 2), round(f.calc_center_median().x, 2))
    )
    if len(tray_top_quads) >= 15:
        for slot_f in (tray_top_quads[1], tray_top_quads[7], tray_top_quads[13]):
            c_xy = slot_f.calc_center_median()
            extrude_face_path(bm, slot_f, [
                (Vector((c_xy.x, c_xy.y, 0.855)), 0.58),
                (Vector((c_xy.x, c_xy.y, 0.905)), 1.05),
                (Vector((c_xy.x, c_xy.y, 0.960)), 1.25),
                (Vector((c_xy.x, c_xy.y, 0.992)), 1.12),
            ], "terracotta_clay")

    # 7. Hanging Brass Lantern on front-right canopy post (1 connected shell via clean extrusion!)
    lantern_prof = [
        (0.028, 1.38, "riveted_brass"), (0.062, 1.40, "riveted_brass"),
        (0.058, 1.425, "lantern_glass"), (0.064, 1.54, "lantern_glass"),
        (0.078, 1.56, "riveted_brass"), (0.048, 1.60, "riveted_brass"),
        (0.016, 1.63, "charcoal_iron"), (0.016, 1.71, "charcoal_iron")
    ]
    l_faces = bm_add_quad_lathe_banded(bm, uv_layer, bands, lantern_prof, segs=6, center=(0.68, -0.43, 0.0))
    l_top_f = min(
        [f for f in l_faces if f.is_valid and f.calc_center_median().z > 1.65],
        key=lambda f: f.calc_center_median().x - f.calc_center_median().y
    )
    extrude_face_path(bm, l_top_f, [
        (Vector((0.63, -0.38, 1.70)), 0.85),
        (Vector((0.58, -0.34, 1.68)), 0.95),
    ], "charcoal_iron")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finalize_prop_object("chai_cart_stall", bm)


# ---------------------------------------------------------------------------
# Prop 2: Jugaad Street Lantern (~500 - 900 tris, >=95% quads)
# ---------------------------------------------------------------------------

def build_jugaad_street_lantern(bands: dict) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Carved sandstone wall-mount backplate & lower plinth bracket (Z=0.0 .. 0.62)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.14, 0.34), (0.18, 0.07, 0.56), band_key="sandstone_cap", bevel=0.012)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.11, 0.54), (0.21, 0.09, 0.07), band_key="iron_brackets_bolts", bevel=0.008)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.11, 0.12), (0.21, 0.09, 0.07), band_key="iron_brackets_bolts", bevel=0.008)

    # Forged-iron S-scroll wall bracket extending toward -Y
    scroll_main = [
        Vector((0.0, 0.10, 0.48)),
        Vector((0.0, 0.02, 0.54)),
        Vector((0.0, -0.10, 0.60)),
        Vector((0.0, -0.22, 0.62)),
        Vector((0.0, -0.32, 0.58)),
        Vector((0.0, -0.36, 0.51)),
        Vector((0.0, -0.32, 0.47)),
    ]
    bm_add_quad_tube(bm, uv_layer, bands, scroll_main, 0.018, segs=8, band_key="charcoal_iron")
    scroll_brace = [
        Vector((0.0, 0.10, 0.14)),
        Vector((0.0, 0.01, 0.25)),
        Vector((0.0, -0.09, 0.42)),
        Vector((0.0, -0.18, 0.58)),
    ]
    bm_add_quad_tube(bm, uv_layer, bands, scroll_brace, 0.014, segs=4, band_key="charcoal_iron")

    # Hanging brass ring (centered at y=-0.32, z=0.445)
    ring_pts = []
    for i in range(8):
        ang = (2.0 * math.pi * i) / 8.0
        ring_pts.append(Vector((0.032 * math.cos(ang), -0.32, 0.445 + 0.032 * math.sin(ang))))
    bm_add_quad_tube(bm, uv_layer, bands, ring_pts, 0.009, segs=4, closed_loop=True, band_key="riveted_brass")

    # Carved hexagonal brass & sandstone lantern body + stepped finial dome (segs=6 -> 100% quads!)
    # Base bowl & stepped sandstone collar
    base_prof = [
        (0.028, 0.00), (0.045, 0.03), (0.085, 0.065),
        (0.115, 0.090), (0.115, 0.115), (0.095, 0.125)
    ]
    bm_add_quad_lathe(bm, uv_layer, bands, base_prof, segs=6, center=(0.0, -0.32, 0.0), band_key="sandstone_molding")

    # Glowing amber hexagonal glass core
    glass_prof = [(0.088, 0.122), (0.106, 0.285)]
    bm_add_quad_lathe(bm, uv_layer, bands, glass_prof, segs=6, center=(0.0, -0.32, 0.0), band_key="lantern_glass")

    # 6 Brass corner frame ribs (connecting base to cap)
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6.0
        p0 = Vector((0.096 * math.cos(ang), -0.32 + 0.096 * math.sin(ang), 0.115))
        p1 = Vector((0.114 * math.cos(ang), -0.32 + 0.114 * math.sin(ang), 0.295))
        bm_add_quad_tube(bm, uv_layer, bands, [p0, p1], 0.011, segs=4, band_key="riveted_brass")

    # Stepped brass finial dome & hanging neck
    dome_prof = [
        (0.128, 0.285), (0.134, 0.305), (0.105, 0.335),
        (0.072, 0.365), (0.042, 0.390), (0.022, 0.415), (0.016, 0.435)
    ]
    bm_add_quad_lathe(bm, uv_layer, bands, dome_prof, segs=6, center=(0.0, -0.32, 0.0), band_key="riveted_brass")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finalize_prop_object("jugaad_street_lantern", bm)


# ---------------------------------------------------------------------------
# Prop 3: Bazaar Arch Pillar (~500 - 900 tris, >=95% quads)
# ---------------------------------------------------------------------------

def build_bazaar_arch_pillar(bands: dict, include_arch_stub: bool = True) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Stepped carved sandstone plinth (Z = 0.00 .. 0.36)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.06), (0.56, 0.56, 0.12), band_key="sandstone_masonry", bevel=0.014)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.18), (0.48, 0.48, 0.12), band_key="sandstone_molding", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.29), (0.40, 0.40, 0.10), band_key="sandstone_cap", bevel=0.0)

    # 2. Chamfered/fluted sandstone shaft + glazed tile & frieze collars (Z = 0.34 .. 2.02)
    shaft_prof = [
        (0.18, 0.34), (0.18, 0.62),
        (0.195, 0.64), (0.195, 0.78),
        (0.175, 0.80), (0.175, 1.56),
        (0.192, 1.58), (0.192, 1.72),
        (0.175, 1.74), (0.175, 1.98),
    ]
    bm_add_quad_lathe(bm, uv_layer, bands, shaft_prof, segs=8, center=(0.0, 0.0, 0.0), band_key="sandstone_cap", phase_offset=math.pi / 8.0)

    bm_add_quad_lathe(bm, uv_layer, bands, [(0.205, 0.65), (0.205, 0.77)], segs=8, band_key="terracotta_tiles", phase_offset=math.pi / 8.0)
    bm_add_quad_lathe(bm, uv_layer, bands, [(0.202, 1.59), (0.202, 1.71)], segs=8, band_key="geometric_frieze", phase_offset=math.pi / 8.0)

    # 3. Carved Capital + Turquoise Teak Corbel Brackets + Optional Arch Springer (Z = 1.98 .. 2.48)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 2.05), (0.44, 0.44, 0.14), band_key="sandstone_molding", bevel=0.014)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 2.18), (0.50, 0.50, 0.12), band_key="sandstone_cap", bevel=0.0)

    for side in (-1.0, 1.0):
        corbel_pts = [
            Vector((side * 0.18, 0.0, 1.82)),
            Vector((side * 0.28, 0.0, 1.90)),
            Vector((side * 0.38, 0.0, 2.08)),
        ]
        bm_add_quad_tube(bm, uv_layer, bands, corbel_pts, [0.045, 0.055, 0.048], segs=4, band_key="turquoise_trim")
        bm_add_quad_box(bm, uv_layer, bands, (side * 0.31, 0.0, 2.10), (0.22, 0.16, 0.06), band_key="marigold_trim", bevel=0.0)

    if include_arch_stub:
        arch_pts = [
            Vector((0.0, 0.0, 2.22)),
            Vector((0.14, 0.0, 2.36)),
            Vector((0.28, 0.0, 2.46)),
            Vector((0.42, 0.0, 2.52)),
        ]
        bm_add_quad_tube(bm, uv_layer, bands, arch_pts, [0.18, 0.17, 0.16, 0.15], segs=4, band_key="sandstone_cap")

    # 4. Hanging Plain Matte Terracotta Planter Pot with Varied-Length Emerald/Olive Leaves
    arm_pts = [
        Vector((-0.20, 0.0, 1.72)),
        Vector((-0.34, 0.0, 1.78)),
        Vector((-0.42, 0.0, 1.74)),
        Vector((-0.42, 0.0, 1.66)),
    ]
    bm_add_quad_tube(bm, uv_layer, bands, arm_pts, 0.014, segs=4, band_key="charcoal_iron")
    pot_prof = [
        (0.055, 1.42), (0.095, 1.48), (0.110, 1.56),
        (0.118, 1.62), (0.124, 1.64), (0.098, 1.64), (0.088, 1.58)
    ]
    bm_add_quad_lathe(bm, uv_layer, bands, pot_prof, segs=8, center=(-0.42, 0.0, 0.0), band_key="terracotta_clay")

    leaf_specs = [
        (0.20, 0.21, 0.10, 0.12, 0.042),
        (1.05, 0.16, 0.11, 0.06, 0.036),
        (1.95, 0.24, 0.08, 0.15, 0.044),
        (2.85, 0.17, 0.10, 0.08, 0.038),
        (3.75, 0.22, 0.09, 0.13, 0.042),
        (4.65, 0.15, 0.12, 0.05, 0.035),
        (5.55, 0.20, 0.09, 0.11, 0.040),
    ]
    for ang, r_len, arch_h, droop_d, max_w in leaf_specs:
        ca, sa = math.cos(ang), math.sin(ang)
        leaf_grid = []
        for j in range(4):
            t = j / 3.0
            r_out = 0.015 + t * r_len
            z_arc = 1.60 + math.sin(t * 2.2) * arch_h - (t ** 2) * droop_d
            w = max_w * math.sin(t * math.pi * 0.85 + 0.22)
            row = []
            for i in range(3):
                s = (i - 1)
                lx = -0.42 + ca * r_out - sa * (s * w)
                ly = sa * r_out + ca * (s * w)
                lz = z_arc + (0.010 if s == 0 else 0.0)
                row.append(Vector((lx, ly, lz)))
            leaf_grid.append(row)
        bm_add_quad_sheet_solid(
            bm, uv_layer, bands, leaf_grid, thickness=0.008, band_key="foliage_leaves",
            wind_fn=lambda p: max(0.0, min(1.0, (Vector((p.x + 0.42, p.y, 0.0)).length) / 0.22))
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj_name = "bazaar_arch_pillar" if include_arch_stub else "bazaar_arch_pillar_nostub"
    return _finalize_prop_object(obj_name, bm)


# ---------------------------------------------------------------------------
# Prop 4: Jugaad Workbench Prop (~600 - 1,000 tris, >=95% quads)
# ---------------------------------------------------------------------------

def build_jugaad_workbench_prop(bands: dict) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Slanted-leg timber workshop table/crate (Z = 0.0 .. 0.78)
    leg_specs = [
        ((-0.44, -0.24), (-0.38, -0.20)),
        ((0.44, -0.24),  (0.38, -0.20)),
        ((-0.44, 0.24),  (-0.38, 0.20)),
        ((0.44, 0.24),   (0.38, 0.20)),
    ]
    for (bx, by), (tx, ty) in leg_specs:
        bm_add_quad_tube(
            bm, uv_layer, bands,
            [Vector((bx, by, 0.0)), Vector((tx, ty, 0.74))],
            0.042, segs=4, band_key="teak_planks"
        )
        bm_add_quad_box(bm, uv_layer, bands, (bx, by, 0.04), (0.075, 0.075, 0.08), band_key="iron_brackets_bolts", bevel=0.0)

    # Lower slatted workshop crate shelf (Z = 0.20 .. 0.28)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.0, 0.21), (0.84, 0.44, 0.04), band_key="teak_planks", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, -0.21, 0.27), (0.84, 0.03, 0.08), band_key="marigold_trim", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.0, 0.21, 0.27), (0.84, 0.03, 0.08), band_key="teak_planks", bevel=0.0)

    # Chamfered tabletop planks (3 parallel planks, Z = 0.72 .. 0.78)
    for py in (-0.175, 0.0, 0.175):
        bm_add_quad_box(bm, uv_layer, bands, (0.0, py, 0.75), (1.06, 0.162, 0.06), band_key="teak_planks", bevel=0.008 if py == 0.0 else 0.0)

    # Forged iron corner brackets wrapping tabletop corners
    for sx in (-0.50, 0.50):
        for sy in (-0.23, 0.23):
            bm_add_quad_box(bm, uv_layer, bands, (sx, sy, 0.745), (0.11, 0.09, 0.072), band_key="iron_brackets_bolts", bevel=0.0)

    # 2. Brass Tool Tray on tabletop
    bm_add_quad_box(bm, uv_layer, bands, (0.16, 0.0, 0.792), (0.56, 0.36, 0.024), band_key="riveted_brass", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.16, -0.17, 0.812), (0.56, 0.025, 0.035), band_key="riveted_brass", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.16, 0.17, 0.812), (0.56, 0.025, 0.035), band_key="riveted_brass", bevel=0.0)

    # Clean 8-sided Helical Copper Wire Coil on left side of workbench
    coil_pts = []
    n_coil = 24
    turns = 3.0
    for i in range(n_coil):
        t = i / (n_coil - 1)
        ang = t * turns * 2.0 * math.pi
        r = 0.105 - 0.010 * t
        coil_pts.append(Vector((-0.30 + r * math.cos(ang), 0.03 + r * math.sin(ang), 0.795 + t * 0.075)))
    bm_add_quad_tube(bm, uv_layer, bands, coil_pts, 0.013, segs=8, band_key="hammered_copper")

    # Silver-Gray Duct-Tape Roll inside tray (matches Chotu's duct tape)
    tape_prof = [
        (0.034, 0.800), (0.068, 0.800), (0.070, 0.864),
        (0.035, 0.864), (0.034, 0.800)
    ]
    bm_add_quad_lathe(bm, uv_layer, bands, tape_prof, segs=8, center=(-0.02, 0.05, 0.0), band_key="duct_tape", cap_bottom=False, cap_top=False)

    # Glowing Cyan Jugaad Circuit Gadget on the brass tray (housing + brass bezel + glowing cyan core + copper coil pin)
    bm_add_quad_box(bm, uv_layer, bands, (0.16, 0.02, 0.822), (0.14, 0.11, 0.044), band_key="charcoal_iron", bevel=0.008)
    bm_add_quad_box(bm, uv_layer, bands, (0.16, 0.02, 0.848), (0.11, 0.08, 0.016), band_key="riveted_brass", bevel=0.0)
    bm_add_quad_box(bm, uv_layer, bands, (0.16, 0.02, 0.860), (0.082, 0.054, 0.022), band_key="jugaad_cyan", bevel=0.006)
    bm_add_quad_lathe(bm, uv_layer, bands, [(0.012, 0.844), (0.012, 0.892), (0.018, 0.900), (0.008, 0.908)], segs=6, center=(0.205, 0.055, 0.0), band_key="hammered_copper")

    # 2 Workshop Canisters inside tray
    can1_prof = [(0.048, 0.800), (0.052, 0.815), (0.052, 0.945), (0.040, 0.965), (0.022, 0.985)]
    bm_add_quad_lathe(bm, uv_layer, bands, can1_prof, segs=8, center=(0.30, -0.07, 0.0), band_key="hammered_copper")
    can2_prof = [(0.042, 0.800), (0.045, 0.810), (0.045, 0.910), (0.048, 0.925), (0.026, 0.935)]
    bm_add_quad_lathe(bm, uv_layer, bands, can2_prof, segs=8, center=(0.37, 0.06, 0.0), band_key="turquoise_trim")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finalize_prop_object("jugaad_workbench_prop", bm)


# ---------------------------------------------------------------------------
# Post-Processing: Grounding, Weighted Normals, Col_Forge3D, QA Validation
# ---------------------------------------------------------------------------

def _finalize_prop_object(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Center X/Y and ground min Z == 0.000
    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    cx = 0.5 * (coords[:, 0].min() + coords[:, 0].max())
    cy = 0.5 * (coords[:, 1].min() + coords[:, 1].max())
    zmin = float(coords[:, 2].min())
    for v in bm.verts:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= zmin

    # Preserve WindMask float layer before freeing bm
    wl = bm.loops.layers.float.get("WindMask")
    wind_vals = []
    if wl:
        for f in bm.faces:
            for l in f.loops:
                wind_vals.append(float(l[wl]))

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)

    # 1. Weighted Face Normals (>= 38 deg sharp edges + WEIGHTED_NORMAL)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    bm2 = bmesh.new()
    bm2.from_mesh(me)
    bm2.normal_update()
    sharp_thresh = math.radians(38.0)
    for e in bm2.edges:
        if len(e.link_faces) == 2:
            ang = e.calc_face_angle(0.0)
            e.smooth = (ang < sharp_thresh)
        else:
            e.smooth = False
    bm2.to_mesh(me)
    bm2.free()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    wn = obj.modifiers.new("WN_Forge3D", "WEIGHTED_NORMAL")
    wn.mode = "FACE_AREA"
    wn.weight = 50
    wn.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier="WN_Forge3D")

    # 2. Vertex Colors `Col_Forge3D` (BYTE_COLOR, CORNER):
    #    R = AO Cavity, G = Curvature, B = HeightGradient, A = Wind/Glow
    compute_col_forge3d(obj, wind_vals)
    return obj


def compute_col_forge3d(obj: bpy.types.Object, wind_vals: list[float]):
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Fast BVH hemisphere AO at each vertex
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromBMesh(bm)

    # Build 12 Fibonacci hemisphere directions
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    n_rays = 12
    for i in range(n_rays):
        z = (i + 0.5) / n_rays
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        dirs.append(Vector((math.cos(theta) * r, math.sin(theta) * r, z)).normalized())

    co_arr = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    zmin = float(co_arr[:, 2].min())
    zmax = float(co_arr[:, 2].max())
    height = max(zmax - zmin, 1e-4)
    ao_dist = max(0.18, min(0.55, height * 0.28))

    vert_ao = np.ones(len(bm.verts), dtype=np.float32)
    vert_curv = np.full(len(bm.verts), 0.5, dtype=np.float32)

    for vi, v in enumerate(bm.verts):
        vn = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0, 0, 1))
        # Build tangent frame around vertex normal
        up = Vector((0, 0, 1)) if abs(vn.z) < 0.9 else Vector((1, 0, 0))
        tx = vn.cross(up).normalized()
        ty = vn.cross(tx).normalized()

        hits = 0
        origin = v.co + vn * 0.004
        for d in dirs:
            ray_d = (tx * d.x + ty * d.y + vn * d.z).normalized()
            loc, _, _, dist = bvh.ray_cast(origin, ray_d, ao_dist)
            if loc is not None and dist < ao_dist:
                hits += 1
        ao = 1.0 - 0.72 * (hits / float(n_rays))
        vert_ao[vi] = max(0.22, min(1.0, ao))

        # Signed vertex curvature: dot((v - avg_neighbor), vn)
        nbrs = [e.other_vert(v) for e in v.link_edges]
        if nbrs:
            avg_p = sum((nb.co for nb in nbrs), Vector((0, 0, 0))) / float(len(nbrs))
            avg_len = sum((nb.co - v.co).length for nb in nbrs) / float(len(nbrs))
            signed_curv = (v.co - avg_p).dot(vn) / max(avg_len, 1e-4)
            vert_curv[vi] = max(0.0, min(1.0, 0.5 + signed_curv * 0.85))

    bm.free()

    # Write BYTE_COLOR CORNER attribute `Col_Forge3D`
    if "Col_Forge3D" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["Col_Forge3D"])
    col_attr = me.color_attributes.new(name="Col_Forge3D", type="BYTE_COLOR", domain="CORNER")
    me.color_attributes.active_color = col_attr

    n_loops = len(me.loops)
    rgba = np.empty((n_loops, 4), dtype=np.float32)
    for li, loop in enumerate(me.loops):
        vi = loop.vertex_index
        vz = float(me.vertices[vi].co.z)
        h_grad = max(0.0, min(1.0, (vz - zmin) / height))
        w_val = wind_vals[li] if li < len(wind_vals) else 0.0
        rgba[li, 0] = float(vert_ao[vi])
        rgba[li, 1] = float(vert_curv[vi])
        rgba[li, 2] = float(h_grad)
        rgba[li, 3] = float(max(0.0, min(1.0, w_val)))

    col_attr.data.foreach_set("color", rgba.ravel())


def validate_prop_metrics(obj: bpy.types.Object) -> dict:
    me = obj.data
    me.calc_loop_triangles()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()

    n_polys = len(bm.faces)
    n_quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    n_tris_face = sum(1 for f in bm.faces if len(f.verts) == 3)
    n_ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    loose_verts = sum(1 for v in bm.verts if len(v.link_faces) == 0)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)

    # Check outward normals per connected shell using exact signed volume (matching Stage 5 QA)
    bm_tri = bm.copy()
    bmesh.ops.triangulate(bm_tri, faces=bm_tri.faces[:])
    bm_tri.faces.ensure_lookup_table()
    bm_tri.edges.ensure_lookup_table()
    bm_tri.normal_update()

    from collections import deque
    visited = set()
    total_tris = len(bm_tri.faces)
    outward_tris = 0
    bvh = None
    for f in bm_tri.faces:
        if f.index in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        q.append(nf)
        comp_edges = {e for cf in comp for e in cf.edges}
        if all(e.is_manifold and e.is_contiguous for e in comp_edges):
            signed_vol = sum(
                cf.verts[0].co.dot(cf.verts[1].co.cross(cf.verts[2].co)) / 6.0
                for cf in comp
            )
            if signed_vol > 0.0:
                outward_tris += len(comp)
        else:
            if bvh is None:
                bvh = BVHTree.FromBMesh(bm_tri)
            for cf in comp:
                c = cf.calc_center_median() + cf.normal * 1e-4
                hits = 0
                origin = c
                d = Vector((0.31, 0.27, 0.91)).normalized()
                for _ in range(16):
                    loc, _, _, _ = bvh.ray_cast(origin, d, 100.0)
                    if loc is None:
                        break
                    hits += 1
                    origin = loc + d * 1e-4
                if hits % 2 == 0:
                    outward_tris += 1
    bm_tri.free()

    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    bmin = coords.min(axis=0)
    bmax = coords.max(axis=0)
    dims = bmax - bmin
    bm.free()

    return {
        "name": obj.name,
        "verts": len(me.vertices),
        "polygons": n_polys,
        "quads": n_quads,
        "tris_faces": n_tris_face,
        "ngons": n_ngons,
        "quad_ratio": round(n_quads / float(max(n_polys, 1)), 4),
        "triangulated_tris": len(me.loop_triangles),
        "non_manifold_edges": nm_edges,
        "loose_verts": loose_verts,
        "zero_area_faces": zero_faces,
        "outward_normals_ratio": round(outward_tris / float(max(total_tris, 1)), 4),
        "min_z": round(float(bmin[2]), 6),
        "center_xy": [round(float(0.5 * (bmin[0] + bmax[0])), 5), round(float(0.5 * (bmin[1] + bmax[1])), 5)],
        "bbox_dims_m": [round(float(d), 4) for d in dims],
        "has_weighted_normals": me.has_custom_normals,
        "has_col_forge3d": "Col_Forge3D" in me.color_attributes,
        "material_count": len(me.materials),
        "materials": [m.name for m in me.materials if m],
    }


def export_prop(obj: bpy.types.Object, props_dir: str) -> tuple[str, str]:
    os.makedirs(props_dir, exist_ok=True)
    obj_path = os.path.join(props_dir, f"{obj.name}.obj")
    glb_path = os.path.join(props_dir, f"{obj.name}.glb")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.wm.obj_export(
        filepath=obj_path,
        export_selected_objects=True,
        export_triangulated_mesh=False,
        export_uv=True,
        export_normals=True,
        export_colors=True,
        export_materials=True,
        path_mode="RELATIVE",
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )

    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="NONE",
        export_all_vertex_colors=False,
        export_materials="EXPORT",
        export_yup=True,
    )
    return obj_path, glb_path


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out_dir)
    trim_dir = os.path.abspath(args.trim_dir) if args.trim_dir else os.path.join(out_dir, "trim_sheet")
    props_dir = os.path.join(out_dir, "props")
    os.makedirs(props_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bands = load_trim_bands(trim_dir)
    shared_mat = create_master_trim_material(trim_dir)

    builders = [
        build_chai_cart_stall,
        build_jugaad_street_lantern,
        build_bazaar_arch_pillar,
        build_jugaad_workbench_prop,
    ]

    all_stats = {}
    unique_mats = set()
    for fn in builders:
        obj = fn(bands)
        obj.data.materials.clear()
        obj.data.materials.append(shared_mat)
        for m in obj.data.materials:
            if m:
                unique_mats.add(m.name)

        obj_path, glb_path = export_prop(obj, props_dir)
        st = validate_prop_metrics(obj)
        st["obj_path"] = obj_path
        st["glb_path"] = glb_path
        all_stats[obj.name] = st
        print(
            f"[PropKit] {obj.name}: tris={st['triangulated_tris']}, "
            f"quads={st['quads']}/{st['polygons']} ({st['quad_ratio']*100:.1f}%), "
            f"nm={st['non_manifold_edges']}, minZ={st['min_z']}, "
            f"wn={st['has_weighted_normals']}, col={st['has_col_forge3d']}"
        )

    blend_path = os.path.join(out_dir, "prop_kit.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    summary = {
        "shared_material_count": len(unique_mats),
        "shared_materials": sorted(unique_mats),
        "trim_sheet_dir": trim_dir,
        "all_quad_threshold": 0.95,
        "all_passed": all(
            s["quad_ratio"] >= 0.95
            and s["non_manifold_edges"] == 0
            and s["loose_verts"] == 0
            and s["zero_area_faces"] == 0
            and abs(s["min_z"]) <= 0.001
            and s["has_col_forge3d"]
            and s["has_weighted_normals"]
            for s in all_stats.values()
        ),
        "props": all_stats,
    }
    stats_path = os.path.join(out_dir, "prop_kit_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[PropKit] Saved stats -> {stats_path} (all_passed={summary['all_passed']})")


if __name__ == "__main__":
    main()
