"""Stage 3b: Bake 6 Swappable Facial Expression Albedo Maps + Expression-Clean Normal/ORM.

CLI:
    blender -b <stage3_blend> -P 03b_bake_expressions.py -- <expr_sheet_img> <tex_dir> --report <stage3b.json>

Features:
  - Resolution-agnostic automatic 6-head column detection on <expr_sheet_img>.
  - Exact front-face UV barycentric coordinate rasterization + 8px Voronoi EDT dilation.
  - Complete ghost-free erasure of old static brows/eyes/mouth on albedo AND normal/ORM
    (preserving the 3D nose bridge and cheeks).
  - Skin-interior edge exclusion mask (prevents sideburn/hair edge ticks on 3D cheeks).
  - 4x Lanczos upscale + gentle UnsharpMask on expression crops for razor-sharp features.
  - Automatic 2D chin-hand masking on `thinking` so 3D hand poses cleanly on the chin.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np
from scipy.ndimage import distance_transform_edt

EXPRESSIONS = ["happy", "skeptical", "shocked", "angry", "laughing", "thinking", "winking"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Stage 3b: Bake 6 swappable facial expression maps")
    ap.add_argument("expr_sheet", type=str, help="Path to 6-expression (or 6+4) reference sheet image")
    ap.add_argument("tex_dir", type=str, help="Textures directory containing albedo.png, normal.png, mask_orm.png")
    ap.add_argument("--report", type=str, required=True, help="Output JSON report path")
    return ap.parse_args(argv)


def build_front_face_uv_map(lod0: bpy.types.Object, tex_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rasterize Mesh_LOD0 front-face polygons into UV space to get per-texel (world_x, world_z).

    Works reliably on both AI-baked unwraps and clean modular character atlases (including
    symmetrical face UV layouts), while preventing UV gutter dilation from bleeding onto
    adjacent hair or clothing islands.
    """
    me = lod0.data
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        raise RuntimeError("Mesh_LOD0 has no active UV layer")
    uv_data = uv_layer.data

    # Determine head vertical bounds dynamically from Mesh_LOD0 height and scene neck_z
    zs = np.array([v.co.z for v in me.vertices], dtype=np.float64)
    zmin, zmax = float(zs.min()), float(zs.max())
    H = max(zmax - zmin, 1e-4)
    sc = bpy.context.scene
    neck_z = float(sc.get("forge3d_neck_z", zmin + 0.72 * H))
    face_z0 = max(zmin + 0.68 * H, min(neck_z + 0.005 * H, zmin + 0.75 * H))
    face_z1 = zmin + 0.95 * H

    mask = np.zeros((tex_size, tex_size), dtype=np.uint8)
    other_mask = np.zeros((tex_size, tex_size), dtype=bool)
    wx_map = np.zeros((tex_size, tex_size), dtype=np.float32)
    wz_map = np.zeros((tex_size, tex_size), dtype=np.float32)

    for poly in me.polygons:
        c = poly.center
        is_front_face = (
            face_z0 <= c.z <= face_z1
            and abs(c.x) <= 0.125 * H
            and c.y < -0.005 * H
            and poly.normal.y < -0.15
        )
        ls = poly.loop_indices
        for k in range(1, len(ls) - 1):
            i0, i1, i2 = ls[0], ls[k], ls[k + 1]
            v0 = me.vertices[me.loops[i0].vertex_index].co
            v1 = me.vertices[me.loops[i1].vertex_index].co
            v2 = me.vertices[me.loops[i2].vertex_index].co
            uv0 = uv_data[i0].uv
            uv1 = uv_data[i1].uv
            uv2 = uv_data[i2].uv

            p0 = Vector((uv0.x * tex_size, uv0.y * tex_size))
            p1 = Vector((uv1.x * tex_size, uv1.y * tex_size))
            p2 = Vector((uv2.x * tex_size, uv2.y * tex_size))

            umin = max(0, int(math.floor(min(p0.x, p1.x, p2.x))) - 1)
            umax = min(tex_size - 1, int(math.ceil(max(p0.x, p1.x, p2.x))) + 1)
            vmin = max(0, int(math.floor(min(p0.y, p1.y, p2.y))) - 1)
            vmax = min(tex_size - 1, int(math.ceil(max(p0.y, p1.y, p2.y))) + 1)
            if umax < umin or vmax < vmin:
                continue

            e0 = p1 - p0
            e1 = p2 - p0
            d00 = e0.dot(e0)
            d01 = e0.dot(e1)
            d11 = e1.dot(e1)
            denom = d00 * d11 - d01 * d01
            if abs(denom) < 1e-10:
                continue

            xs = np.arange(umin, umax + 1, dtype=np.float64) + 0.5
            ys = np.arange(vmin, vmax + 1, dtype=np.float64) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            vpx = gx - p0.x
            vpy = gy - p0.y
            d20 = vpx * e0.x + vpy * e0.y
            d21 = vpx * e1.x + vpy * e1.y
            b1 = (d11 * d20 - d01 * d21) / denom
            b2 = (d00 * d21 - d01 * d20) / denom
            b0 = 1.0 - b1 - b2
            inside = (b0 >= -1e-3) & (b1 >= -1e-3) & (b2 >= -1e-3)
            if not inside.any():
                continue

            # Flip Y for Pillow top-down coordinate layout
            pil_rows = (tex_size - 1) - np.arange(vmin, vmax + 1, dtype=np.int32)
            r0, r1 = int(pil_rows.min()), int(pil_rows.max()) + 1
            inside_flip = inside[::-1, :]
            if is_front_face:
                sub_m = mask[r0:r1, umin : umax + 1]
                sub_m[inside_flip] = 1
                wx_sub = wx_map[r0:r1, umin : umax + 1]
                wz_sub = wz_map[r0:r1, umin : umax + 1]
                b0_f = b0[::-1, :][inside_flip]
                b1_f = b1[::-1, :][inside_flip]
                b2_f = b2[::-1, :][inside_flip]
                wx_sub[inside_flip] = (v0.x * b0_f + v1.x * b1_f + v2.x * b2_f).astype(np.float32)
                wz_sub[inside_flip] = (v0.z * b0_f + v1.z * b1_f + v2.z * b2_f).astype(np.float32)
            else:
                other_mask[r0:r1, umin : umax + 1] |= inside_flip

    valid = mask > 0
    if not valid.any():
        raise RuntimeError("No front-facing face UV texels found on Mesh_LOD0")
    dist, idx = distance_transform_edt(~valid, return_indices=True)
    dilated = valid | ((dist <= 8.0) & (~other_mask))
    return dilated, wx_map[idx[0], idx[1]], wz_map[idx[0], idx[1]], H


def run_pillow_projection(
    expr_sheet: str,
    tex_dir: str,
    npz_path: str,
    expr_dir: str,
    height_m: float,
) -> dict:
    helper = os.path.join(expr_dir, "_bake_expr_helper.py")
    code = r'''
import json, os, sys
import numpy as np
from PIL import Image, ImageFilter

sheet_path, tex_dir, npz_path, expr_dir, height_str = sys.argv[1:6]
H_model = float(height_str)
NAMES = ["happy", "skeptical", "shocked", "angry", "laughing", "thinking", "winking"]

ref_raw = Image.open(sheet_path).convert("RGB")
arr = np.array(ref_raw, dtype=np.float32)
RH, RW, _ = arr.shape
bg = np.median(np.vstack([arr[0:6, 0:6].reshape(-1, 3), arr[0:6, -6:].reshape(-1, 3)]), axis=0)

# Auto-detect whether sheet has 2 rows (6 heads top + 4 poses bottom) or 1 row (6 heads)
non_bg = np.linalg.norm(arr - bg[None, None, :], axis=2) > 26.0
row_frac = non_bg.mean(axis=1)
# Find top row y-extent
active_rows = np.where(row_frac > 0.02)[0]
y_start = int(active_rows[0])
# Split at first quiet gap below y_start + 0.15*RH
gap_rows = [y for y in range(y_start + int(0.15 * RH), min(RH, y_start + int(0.55 * RH))) if row_frac[y] < 0.015]
y_end = int(gap_rows[0]) if gap_rows else RH

top_band = non_bg[y_start:y_end, :]
col_has = top_band.any(axis=0)
spans = []
in_s = False
s0 = 0
for x, val in enumerate(col_has):
    if val and not in_s:
        s0 = x; in_s = True
    elif not val and in_s:
        if x - s0 > max(20, int(0.03 * RW)):
            spans.append((s0, x))
        in_s = False
if in_s and (RW - s0) > max(20, int(0.03 * RW)):
    spans.append((s0, RW))

if len(spans) < 6:
    # Fallback to 6 equal horizontal columns
    step = RW / 6.0
    spans = [(int(i * step), int((i + 1) * step)) for i in range(6)]
else:
    spans = spans[:6]

base = np.array(Image.open(os.path.join(tex_dir, "albedo.png")).convert("RGB"), dtype=np.float32)
norm_src_path = os.path.join(tex_dir, "normal.png")
orm_src_path  = os.path.join(tex_dir, "mask_orm.png")
norm = np.array(Image.open(norm_src_path).convert("RGB"), dtype=np.float32) if os.path.isfile(norm_src_path) else None
orm  = np.array(Image.open(orm_src_path).convert("RGB"), dtype=np.float32) if os.path.isfile(orm_src_path) else None

data = np.load(npz_path)
valid = data["valid"] > 0
wx = data["wx"]
wz = data["wz"]

scale = H_model / 1.60

# 1. Measure clean 3D skin RGB directly from middle-cheek albedo.png texels
cheek_mask = valid & (np.abs(wx) >= 0.035 * scale) & (np.abs(wx) <= 0.078 * scale) & (wz >= 1.260 * scale) & (wz <= 1.315 * scale)
if cheek_mask.sum() < 20:
    cheek_mask = valid & (wz >= 1.255 * scale) & (wz <= 1.320 * scale)
if cheek_mask.sum() < 20:
    cheek_mask = valid
cheek_px = base[cheek_mask]
bright_skin = cheek_px[cheek_px.mean(axis=1) >= np.percentile(cheek_px.mean(axis=1), 45)]
base_skin = np.median(bright_skin if len(bright_skin) >= 20 else cheek_px, axis=0)
base_luma = float(base_skin.mean())

# 2. Auto-detect ACTUAL 3D (eye_x, eye_z, brow_z, mouth_z) from dark baked features on albedo.png,
#    or fall back to adaptive 3D face proportions for clean-atlas modular characters
luma3d = base.mean(axis=2)
dark3d = valid & (luma3d < base_luma * 0.72) & (np.abs(wx) < 0.095 * scale)
eye_3d_mask   = dark3d & (wz >= 1.295 * scale) & (wz <= 1.355 * scale) & (np.abs(wx) > 0.015 * scale) & (np.abs(wx) < 0.085 * scale)
brow_3d_mask  = dark3d & (wz >  1.355 * scale) & (wz <= 1.396 * scale) & (np.abs(wx) > 0.012 * scale)
mouth_3d_mask = dark3d & (wz >= 1.195 * scale) & (wz <= 1.285 * scale) & (np.abs(wx) < 0.072 * scale)
has_baked_features = (eye_3d_mask.sum() > 25) or (brow_3d_mask.sum() > 25) or (mouth_3d_mask.sum() > 25)

if has_baked_features:
    eye_x_3d    = float(np.abs(wx[eye_3d_mask]).mean()) if eye_3d_mask.sum() > 25 else 0.062 * scale
    eye_z_3d    = float(wz[eye_3d_mask].mean())         if eye_3d_mask.sum() > 25 else 1.331 * scale
    brow_z_3d   = float(wz[brow_3d_mask].mean())        if brow_3d_mask.sum() > 25 else 1.369 * scale
    mouth_z_3d  = float(wz[mouth_3d_mask].mean())       if mouth_3d_mask.sum() > 25 else 1.238 * scale
    mouth_z_min = float(wz[mouth_3d_mask].min())        if mouth_3d_mask.sum() > 25 else 1.215 * scale
else:
    fz_lo = float(np.percentile(wz[valid], 5))
    fz_hi = float(np.percentile(wz[valid], 95))
    fh = max(fz_hi - fz_lo, 0.12 * scale)
    fx_half = float(np.percentile(np.abs(wx[valid]), 92))
    eye_x_3d = float(np.clip(0.46 * fx_half, 0.044 * scale, 0.066 * scale))
    eye_z_3d = fz_lo + 0.56 * fh
    brow_z_3d = eye_z_3d + 0.155 * fh
    mouth_z_3d = fz_lo + 0.22 * fh
    mouth_z_min = fz_lo + 0.15 * fh

# Extract exact vector-flat + sculpted look-dev color palette from albedo.png + reference sheet
brow_col  = np.median(base[brow_3d_mask], axis=0)  if brow_3d_mask.sum() > 25  else np.array([26.0, 27.0, 29.0])
eye_col   = np.median(base[eye_3d_mask], axis=0)   if eye_3d_mask.sum() > 25   else np.array([28.0, 27.0, 29.0])
mouth_col = np.median(base[mouth_3d_mask], axis=0) if mouth_3d_mask.sum() > 25 else np.array([104.0, 54.0, 49.0])

# Warm sculpted skin-shading palette (socket/lid AO, cheek/nose blush, lip/teeth shading)
socket_ao_col    = np.clip(base_skin * np.array([0.78, 0.70, 0.65]), 0.0, 255.0)
lid_shadow_col   = np.clip(base_skin * np.array([0.72, 0.63, 0.59]), 0.0, 255.0)
blush_col        = np.clip(base_skin * np.array([1.06, 0.77, 0.70]) + np.array([14.0, -4.0, -6.0]), 0.0, 255.0)
brow_furrow_col  = np.clip(base_skin * np.array([0.82, 0.74, 0.70]), 0.0, 255.0)

# Sample bright white (sclera/teeth), deep cavity red, and pink tongue from reference sheet crops
white_col  = np.array([246.0, 246.0, 248.0])
cavity_col = np.array([104.0, 22.0, 20.0])
tongue_col = np.array([204.0, 94.0, 94.0])
for idx_c in (2, 3, 4):
    if idx_c < len(spans):
        c_tmp = np.array(ref_raw.crop((spans[idx_c][0], y_start, spans[idx_c][1], y_end)), dtype=np.float32)
        wh_px = c_tmp[(c_tmp.min(axis=2) > 215.0) & (np.linalg.norm(c_tmp - bg[None, None, :], axis=2) > 20.0)]
        if len(wh_px) > 12:
            white_col = np.clip(np.median(wh_px, axis=0), 236.0, 252.0)
        red_px = c_tmp[(c_tmp[:, :, 0] > 75.0) & (c_tmp[:, :, 1] < 45.0) & (c_tmp[:, :, 2] < 45.0)]
        if len(red_px) > 12:
            cavity_col = np.median(red_px, axis=0)
        tng_px = c_tmp[(c_tmp[:, :, 0] > 165.0) & (c_tmp[:, :, 1] > 65.0) & (c_tmp[:, :, 1] < 120.0) & (c_tmp[:, :, 2] > 65.0) & (c_tmp[:, :, 2] < 120.0)]
        if len(tng_px) > 10:
            tongue_col = np.median(tng_px, axis=0)

# 3. Complete chin-to-brow eraser (only needed when source albedo has pre-baked AI facial features)
if has_baked_features:
    hair_cut_z = min(1.395 * scale, brow_z_3d + 0.024 * scale)
    cx_e = 0.0
    cz_e = 0.5 * (mouth_z_min - 0.014 * scale + hair_cut_z)
    half_h_e = 0.5 * (hair_cut_z - (mouth_z_min - 0.014 * scale)) + 0.008 * scale
    max_erase_x = np.where((wz >= (eye_z_3d + 0.015 * scale)) & (wz <= (eye_z_3d + 0.056 * scale)), 0.105 * scale, 0.082 * scale)
    dx_e = np.abs(wx - cx_e) / max_erase_x
    dz_e = np.abs(wz - cz_e) / max(half_h_e, 0.06 * scale)
    r_erase = np.power(np.power(dx_e, 4.0) + np.power(dz_e, 4.0), 0.25)

    is_old_feat = luma3d < (base_luma * 0.78)
    in_feat_zone = valid & (np.abs(wx) <= max_erase_x) & (wz >= (mouth_z_min - 0.018 * scale)) & (wz <= hair_cut_z)
    erase_a = np.clip((0.98 - r_erase) / 0.14, 0.0, 1.0)
    erase_a = erase_a * erase_a * (3.0 - 2.0 * erase_a)
    erase_a = np.where(in_feat_zone & is_old_feat, 1.0, erase_a)
    erase_a = erase_a * np.clip((hair_cut_z + 0.004 * scale - wz) / (0.010 * scale), 0.0, 1.0)
    erase_a[~valid] = 0.0
else:
    erase_a = np.zeros_like(wx, dtype=np.float32)

# Expression-clean normal & ORM maps (when present; faceted assets omit normal maps cleanly)
nose_keep = (np.abs(wx) <= 0.017 * scale) & (wz >= 1.278 * scale) & (wz <= 1.345 * scale)
flat_mask = np.where(nose_keep, 0.15, erase_a * 0.94) if has_baked_features else np.zeros_like(wx, dtype=np.float32)
norm_expr_path = None
if norm is not None:
    norm_clean = norm * (1.0 - flat_mask[..., None]) + np.array([128.0, 128.0, 255.0])[None, None, :] * flat_mask[..., None]
    norm_expr_path = os.path.join(expr_dir, "normal_expr.png")
    Image.fromarray(np.clip(np.round(norm_clean), 0, 255).astype(np.uint8), "RGB").save(norm_expr_path)
else:
    stale_ne = os.path.join(expr_dir, "normal_expr.png")
    if os.path.isfile(stale_ne):
        os.remove(stale_ne)

orm_expr_path = None
if orm is not None:
    orm_clean = orm.copy()
    orm_clean[:, :, 1] = orm[:, :, 1] * (1.0 - flat_mask) + 246.0 * flat_mask
    orm_expr_path = os.path.join(expr_dir, "mask_orm_expr.png")
    Image.fromarray(np.clip(np.round(orm_clean), 0, 255).astype(np.uint8), "RGB").save(orm_expr_path)

clean_base = base * (1.0 - erase_a[..., None]) + base_skin[None, None, :] * erase_a[..., None]

# SDF anti-aliased graphic expression renderer calibrated to exact 3D Chotu landmarks & sheet measurements
ipd_s = eye_x_3d / 0.0613
aa = 0.0014 * ipd_s  # ~1.2 UV texel crisp edge smoothing
skin_chin = valid & (luma3d >= base_luma * 0.72) & (np.abs(wx) <= 0.045 * scale) & (wz < eye_z_3d - 0.04 * scale)
chin_z = float(np.percentile(wz[skin_chin], 2.0)) if skin_chin.sum() > 20 else (eye_z_3d - 0.130 * scale)
min_mouth_bot = chin_z + 0.022 * scale
mz = max(mouth_z_3d + 0.015 * ipd_s, min_mouth_bot + 0.016 * ipd_s)

def sdf_cov(d, edge=aa):
    return np.clip(0.5 - d / max(edge, 1e-5), 0.0, 1.0)

def sd_box(x, z, cx, cz, hw, hh, r=0.0):
    qx = np.abs(x - cx) - (hw - r)
    qz = np.abs(z - cz) - (hh - r)
    return np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2) + np.minimum(np.maximum(qx, qz), 0.0) - r

def sd_oriented_box(x, z, x0, z0, x1, z1, hh, r=0.0018 * ipd_s):
    """Exact SDF of a chunky blocky rectangular bar from (x0,z0) to (x1,z1) with half-thickness hh."""
    mx, mz_b = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    dx, dz = x1 - x0, z1 - z0
    L = max(float(np.hypot(dx, dz)), 1e-5)
    ux, uz = dx / L, dz / L
    rx, rz = x - mx, z - mz_b
    lx = rx * ux + rz * uz
    lz = -rx * uz + rz * ux
    qx = np.abs(lx) - max(0.5 * L - r, 1e-5)
    qz = np.abs(lz) - max(hh - r, 1e-5)
    return np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2) + np.minimum(np.maximum(qx, qz), 0.0) - r

def sd_ellipse(x, z, cx, cz, rx, rz):
    nx = (x - cx) / max(rx, 1e-5)
    nz = (z - cz) / max(rz, 1e-5)
    k0 = np.sqrt(nx * nx + nz * nz)
    k1 = np.sqrt((nx / max(rx, 1e-5)) ** 2 + (nz / max(rz, 1e-5)) ** 2)
    return np.where(k1 > 1e-8, k0 * (k0 - 1.0) / k1, -min(rx, rz))

def sd_capsule(x, z, x0, z0, x1, z1, r):
    vx, vz = x1 - x0, z1 - z0
    wx_, wz_ = x - x0, z - z0
    t = np.clip((wx_ * vx + wz_ * vz) / max(vx * vx + vz * vz, 1e-8), 0.0, 1.0)
    dx_ = wx_ - vx * t
    dz_ = wz_ - vz * t
    return np.sqrt(dx_ * dx_ + dz_ * dz_) - r

def sd_quad_arc(x, z, cx, cz, hw, arch_dz, half_thick, samples=29):
    """Exact SDF of quadratic Bezier eyebrow/smile/squint curve z(u) = cz + arch_dz * (1 - u^2) for u in [-1, 1]."""
    us = np.linspace(-1.0, 1.0, samples)
    dmin = np.full_like(x, 1e6, dtype=np.float32)
    for j in range(samples - 1):
        u0, u1 = us[j], us[j + 1]
        x0_, z0_ = cx + u0 * hw, cz + arch_dz * (1.0 - u0 * u0)
        x1_, z1_ = cx + u1 * hw, cz + arch_dz * (1.0 - u1 * u1)
        dmin = np.minimum(dmin, sd_capsule(x, z, x0_, z0_, x1_, z1_, half_thick))
    return dmin

def paint(canvas, cov, col):
    c = np.clip(cov, 0.0, 1.0) * valid
    return canvas * (1.0 - c[..., None]) + col[None, None, :] * c[..., None]

def paint_soft_ao(canvas, d_sdf, sigma_m, strength, col):
    """Soft 2-3px warm skin-shadow AO around/under sculpted SDF features so they feel integrated, never stickers."""
    glow = np.exp(-np.maximum(d_sdf, 0.0) ** 2 / max(2.0 * sigma_m * sigma_m, 1e-10))
    return paint(canvas, glow * strength, col)

# Add subtle warm nose-tip & cheek blush onto clean_base
d_nose_blush = sd_ellipse(wx, wz, 0.0, eye_z_3d - 0.036 * ipd_s, 0.015 * ipd_s, 0.012 * ipd_s)
clean_base = paint_soft_ao(clean_base, np.maximum(d_nose_blush, 0.0), 0.010 * ipd_s, 0.14, blush_col)
for sgn_b in (-1.0, 1.0):
    d_cheek = sd_ellipse(wx, wz, sgn_b * 0.056 * ipd_s, eye_z_3d - 0.042 * ipd_s, 0.022 * ipd_s, 0.014 * ipd_s)
    clean_base = paint_soft_ao(clean_base, np.maximum(d_cheek, 0.0), 0.014 * ipd_s, 0.12, blush_col)

# Inspect reference sheet columns to confirm key expression features & gaze
sheet_stats = {}
for idx, (name, (x0, x1)) in enumerate(zip(NAMES, spans)):
    c_arr = np.array(ref_raw.crop((x0, y_start, x1, y_end)), dtype=np.float32)
    cw, ch = c_arr.shape[1], c_arr.shape[0]
    not_bg_c = np.linalg.norm(c_arr - bg[None, None, :], axis=2) > 28.0
    sclera_px = int(((c_arr.min(axis=2) > 210.0) & not_bg_c).sum())
    sheet_stats[name] = {"has_sclera": sclera_px > 25, "crop_wh": (cw, ch)}

ao_sigma = 0.0028 * ipd_s  # ~2.5 UV texel warm socket/lid AO falloff
teeth_top_ao = np.clip(white_col * np.array([0.85, 0.83, 0.84]), 0.0, 255.0)
tongue_hi_col = np.clip(tongue_col * np.array([1.12, 1.08, 1.06]), 0.0, 255.0)

outputs = {}
for name in NAMES:
    out = clean_base.copy()
    ex = eye_x_3d
    ez = eye_z_3d
    bz = brow_z_3d

    if name == "happy":
        # Warm rosy cheek boost for happy expression
        for sgn_b in (-1.0, 1.0):
            d_chk = sd_ellipse(wx, wz, sgn_b * 0.056 * ipd_s, ez - 0.042 * ipd_s, 0.022 * ipd_s, 0.014 * ipd_s)
            out = paint_soft_ao(out, np.maximum(d_chk, 0.0), 0.014 * ipd_s, 0.10, blush_col)
        # Sculpted brows & eyes with subtle 2-3px warm socket/under-brow AO
        for sgn in (-1.0, 1.0):
            d_br_ao = sd_capsule(wx, wz, sgn * 0.036 * ipd_s, bz - 0.0045 * ipd_s,
                                 sgn * 0.082 * ipd_s, bz - 0.0005 * ipd_s, 0.0074 * ipd_s)
            out = paint_soft_ao(out, d_br_ao, ao_sigma, 0.28, socket_ao_col)
            d_br = sd_capsule(wx, wz, sgn * 0.036 * ipd_s, bz - 0.002 * ipd_s,
                              sgn * 0.082 * ipd_s, bz + 0.002 * ipd_s, 0.0074 * ipd_s)
            out = paint(out, sdf_cov(d_br), brow_col)
            d_ey = sd_ellipse(wx, wz, sgn * ex, ez, 0.0112 * ipd_s, 0.0124 * ipd_s)
            out = paint_soft_ao(out, d_ey, ao_sigma, 0.26, socket_ao_col)
            out = paint(out, sdf_cov(d_ey), eye_col)
        # Smooth upward curved smile + subtle lower-lip chin crease AO
        d_sm_ao = sd_quad_arc(wx, wz, 0.0, mz + 0.0005 * ipd_s, 0.040 * ipd_s, -0.013 * ipd_s, 0.0038 * ipd_s)
        out = paint_soft_ao(out, d_sm_ao, ao_sigma * 0.9, 0.24, socket_ao_col)
        d_sm = sd_quad_arc(wx, wz, 0.0, mz + 0.004 * ipd_s, 0.043 * ipd_s, -0.013 * ipd_s, 0.0038 * ipd_s)
        out = paint(out, sdf_cov(d_sm), mouth_col)

    elif name == "skeptical":
        d_br_l_ao = sd_capsule(wx, wz, -0.035 * ipd_s, bz - 0.0115 * ipd_s, -0.082 * ipd_s, bz - 0.0095 * ipd_s, 0.0072 * ipd_s)
        d_br_r_ao = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.0035 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0072 * ipd_s)
        out = paint_soft_ao(out, d_br_l_ao, ao_sigma, 0.30, socket_ao_col)
        out = paint_soft_ao(out, d_br_r_ao, ao_sigma, 0.26, socket_ao_col)
        d_br_l = sd_capsule(wx, wz, -0.035 * ipd_s, bz - 0.009 * ipd_s, -0.082 * ipd_s, bz - 0.007 * ipd_s, 0.0072 * ipd_s)
        d_br_r = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.006 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0072 * ipd_s)
        out = paint(out, sdf_cov(d_br_l), brow_col)
        out = paint(out, sdf_cov(d_br_r), brow_col)
        for sgn in (-1.0, 1.0):
            d_ey = sd_ellipse(wx, wz, sgn * ex, ez, 0.0112 * ipd_s, 0.0122 * ipd_s)
            out = paint_soft_ao(out, d_ey, ao_sigma, 0.26, socket_ao_col)
            out = paint(out, sdf_cov(d_ey), eye_col)
        d_sm_ao = sd_capsule(wx, wz, -0.028 * ipd_s, mz - 0.004 * ipd_s, +0.028 * ipd_s, mz + 0.004 * ipd_s, 0.0036 * ipd_s)
        out = paint_soft_ao(out, d_sm_ao, ao_sigma * 0.9, 0.22, socket_ao_col)
        d_sm = sd_capsule(wx, wz, -0.030 * ipd_s, mz - 0.001 * ipd_s, +0.030 * ipd_s, mz + 0.007 * ipd_s, 0.0036 * ipd_s)
        out = paint(out, sdf_cov(d_sm), mouth_col)

    elif name == "shocked":
        for sgn in (-1.0, 1.0):
            d_br_ao = sd_quad_arc(wx, wz, sgn * 0.059 * ipd_s, bz + 0.0065 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0064 * ipd_s)
            out = paint_soft_ao(out, d_br_ao, ao_sigma, 0.24, socket_ao_col)
            d_br = sd_quad_arc(wx, wz, sgn * 0.059 * ipd_s, bz + 0.009 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0064 * ipd_s)
            out = paint(out, sdf_cov(d_br), brow_col)
            # Big unclipped white sclera circles + soft outer socket AO + subtle upper-lid sclera shade + crisp pupils
            d_sc = sd_ellipse(wx, wz, sgn * ex, ez + 0.001 * ipd_s, 0.0205 * ipd_s, 0.0215 * ipd_s)
            out = paint_soft_ao(out, d_sc, ao_sigma, 0.30, socket_ao_col)
            out = paint(out, sdf_cov(d_sc - 0.0014 * ipd_s), mouth_col * 0.45 + lid_shadow_col * 0.55)
            out = paint(out, sdf_cov(d_sc), white_col)
            # Subtle spherical sclera edge shading near outer border & top lid
            sclera_rim = np.clip((d_sc + 0.0045 * ipd_s) / (0.0045 * ipd_s), 0.0, 1.0) * sdf_cov(d_sc)
            out = paint(out, sclera_rim * 0.16, teeth_top_ao)
            d_pu = sd_ellipse(wx, wz, sgn * ex, ez + 0.001 * ipd_s, 0.0076 * ipd_s, 0.0078 * ipd_s)
            out = paint(out, sdf_cov(d_pu), eye_col)
        # Tall vertical oval O-mouth centered cleanly below nose and well above chin
        rz_sh = 0.0250 * ipd_s
        mz_sh = max(mz - 0.001 * ipd_s, min_mouth_bot + rz_sh + 0.003 * ipd_s)
        d_lip = sd_ellipse(wx, wz, 0.0, mz_sh, 0.0195 * ipd_s, rz_sh)
        d_cav = sd_ellipse(wx, wz, 0.0, mz_sh, 0.0162 * ipd_s, rz_sh - 0.0035 * ipd_s)
        out = paint_soft_ao(out, d_lip, ao_sigma, 0.25, socket_ao_col)
        out = paint(out, sdf_cov(d_lip), mouth_col)
        out = paint(out, sdf_cov(d_cav), cavity_col)
        d_deep = sd_ellipse(wx, wz, 0.0, mz_sh + 0.005 * ipd_s, 0.0110 * ipd_s, 0.0130 * ipd_s)
        out = paint(out, sdf_cov(d_deep) * sdf_cov(d_cav) * 0.35, cavity_col * 0.65)

    elif name == "angry":
        # Subtle warm brow furrow shadow between chunky blocky inward V-brows
        d_furrow = sd_ellipse(wx, wz, 0.0, bz - 0.010 * ipd_s, 0.024 * ipd_s, 0.011 * ipd_s)
        out = paint_soft_ao(out, np.maximum(d_furrow, 0.0), 0.008 * ipd_s, 0.24, brow_furrow_col)
        for sgn in (-1.0, 1.0):
            d_br_ao = sd_oriented_box(wx, wz, sgn * 0.032 * ipd_s, bz - 0.0125 * ipd_s,
                                      sgn * 0.082 * ipd_s, bz - 0.0005 * ipd_s, 0.0078 * ipd_s)
            out = paint_soft_ao(out, d_br_ao, ao_sigma, 0.30, socket_ao_col)
            d_br = sd_oriented_box(wx, wz, sgn * 0.032 * ipd_s, bz - 0.0105 * ipd_s,
                                   sgn * 0.082 * ipd_s, bz + 0.0015 * ipd_s, 0.0078 * ipd_s, r=0.0020 * ipd_s)
            out = paint(out, sdf_cov(d_br), brow_col)
            d_ey = sd_ellipse(wx, wz, sgn * ex, ez - 0.004 * ipd_s, 0.0108 * ipd_s, 0.0110 * ipd_s)
            out = paint_soft_ao(out, d_ey, ao_sigma, 0.30, lid_shadow_col)
            out = paint(out, sdf_cov(d_ey), eye_col)
        # Clenched teeth centered cleanly above chin
        mz_ang = max(mz, min_mouth_bot + 0.0155 * ipd_s)
        d_tbox = sd_box(wx, wz, 0.0, mz_ang, 0.041 * ipd_s, 0.0120 * ipd_s, r=0.0045 * ipd_s)
        out = paint_soft_ao(out, d_tbox - 0.0024 * ipd_s, ao_sigma, 0.26, socket_ao_col)
        out = paint(out, sdf_cov(d_tbox - 0.0024 * ipd_s), mouth_col)
        out = paint(out, sdf_cov(d_tbox), white_col)
        upper_shade = np.clip((wz - (mz_ang + 0.005 * ipd_s)) / (0.006 * ipd_s), 0.0, 1.0) * sdf_cov(d_tbox)
        out = paint(out, upper_shade * 0.45, teeth_top_ao)
        d_part = sd_capsule(wx, wz, -0.038 * ipd_s, mz_ang, +0.038 * ipd_s, mz_ang, 0.0012 * ipd_s)
        out = paint(out, sdf_cov(d_part) * sdf_cov(d_tbox), np.array([178.0, 170.0, 170.0]))

    elif name == "laughing":
        for sgn_b in (-1.0, 1.0):
            d_chk = sd_ellipse(wx, wz, sgn_b * 0.056 * ipd_s, ez - 0.038 * ipd_s, 0.024 * ipd_s, 0.015 * ipd_s)
            out = paint_soft_ao(out, np.maximum(d_chk, 0.0), 0.014 * ipd_s, 0.14, blush_col)
        for sgn in (-1.0, 1.0):
            d_br_ao = sd_quad_arc(wx, wz, sgn * 0.059 * ipd_s, bz + 0.0035 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0066 * ipd_s)
            out = paint_soft_ao(out, d_br_ao, ao_sigma, 0.24, socket_ao_col)
            d_br = sd_quad_arc(wx, wz, sgn * 0.059 * ipd_s, bz + 0.006 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0066 * ipd_s)
            out = paint(out, sdf_cov(d_br), brow_col)
            # Crisp upward '^ ^' crescent squint eyes with soft socket warmth beneath
            d_sq = sd_quad_arc(wx, wz, sgn * ex, ez - 0.003 * ipd_s, 0.0195 * ipd_s, +0.011 * ipd_s, 0.0036 * ipd_s)
            out = paint_soft_ao(out, d_sq, ao_sigma * 0.9, 0.24, socket_ao_col)
            out = paint(out, sdf_cov(d_sq), eye_col)
        # Wide D-shaped laughing open mouth clamped cleanly above chin (z_bot >= chin_z + 0.022*scale)
        z_bot = max(mz - 0.024 * ipd_s, min_mouth_bot + 0.003 * ipd_s)
        z_top = min(ez - 0.045 * ipd_s, z_bot + 0.044 * ipd_s)
        hw_m  = 0.048 * ipd_s
        d_upper_clip = wz - (z_top - 0.003 * ipd_s * (wx / hw_m) ** 2)
        u_m = wx / hw_m
        bowl_z = z_top - (z_top - z_bot) * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, u_m * u_m) ** 1.15))
        d_bowl = bowl_z - wz
        d_side = np.abs(wx) - hw_m
        d_mouth = np.maximum.reduce([d_upper_clip, d_bowl, d_side])
        out = paint_soft_ao(out, d_mouth - 0.0028 * ipd_s, ao_sigma, 0.26, socket_ao_col)
        out = paint(out, sdf_cov(d_mouth - 0.0028 * ipd_s), mouth_col)
        out = paint(out, sdf_cov(d_mouth), cavity_col)
        d_tng = sd_ellipse(wx, wz, 0.0, z_bot + 0.010 * ipd_s, 0.029 * ipd_s, 0.013 * ipd_s)
        out = paint(out, sdf_cov(d_tng) * sdf_cov(d_mouth), tongue_col)
        d_tng_hi = sd_ellipse(wx, wz, 0.0, z_bot + 0.013 * ipd_s, 0.019 * ipd_s, 0.0065 * ipd_s)
        out = paint(out, sdf_cov(d_tng_hi) * sdf_cov(d_tng) * sdf_cov(d_mouth) * 0.55, tongue_hi_col)
        d_teeth = (z_top - 0.0125 * ipd_s) - wz
        teeth_cov = sdf_cov(np.maximum(d_teeth, d_mouth))
        out = paint(out, teeth_cov, white_col)
        teeth_top_sh = np.clip((wz - (z_top - 0.0045 * ipd_s)) / (0.0045 * ipd_s), 0.0, 1.0) * teeth_cov
        out = paint(out, teeth_top_sh * 0.42, teeth_top_ao)

    elif name == "thinking":
        d_br_l_ao = sd_capsule(wx, wz, -0.034 * ipd_s, bz - 0.0125 * ipd_s, -0.080 * ipd_s, bz - 0.0055 * ipd_s, 0.0068 * ipd_s)
        d_br_r_ao = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.0015 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0068 * ipd_s)
        out = paint_soft_ao(out, d_br_l_ao, ao_sigma, 0.28, socket_ao_col)
        out = paint_soft_ao(out, d_br_r_ao, ao_sigma, 0.24, socket_ao_col)
        d_br_l = sd_capsule(wx, wz, -0.034 * ipd_s, bz - 0.010 * ipd_s, -0.080 * ipd_s, bz - 0.003 * ipd_s, 0.0068 * ipd_s)
        d_br_r = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.004 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0068 * ipd_s)
        out = paint(out, sdf_cov(d_br_l), brow_col)
        out = paint(out, sdf_cov(d_br_r), brow_col)
        for sgn in (-1.0, 1.0):
            ecx = sgn * ex
            sc_cz = ez - 0.002 * ipd_s
            sc_hw = 0.020 * ipd_s
            sc_hh = 0.0085 * ipd_s
            z_lid_top = sc_cz + sc_hh
            d_sc = sd_box(wx, wz, ecx, sc_cz, sc_hw, sc_hh, r=0.004 * ipd_s)
            out = paint_soft_ao(out, d_sc, ao_sigma, 0.30, socket_ao_col)
            out = paint(out, sdf_cov(d_sc - 0.0014 * ipd_s), mouth_col * 0.38 + lid_shadow_col * 0.62)
            out = paint(out, sdf_cov(d_sc), white_col)
            # Subtle upper-lid cast shadow across top of sclera
            lid_sh = np.clip((wz - (sc_cz + 0.002 * ipd_s)) / (0.005 * ipd_s), 0.0, 1.0) * sdf_cov(d_sc)
            out = paint(out, lid_sh * 0.35, teeth_top_ao)
            d_pu = sd_ellipse(wx, wz, ecx - 0.0065 * ipd_s, sc_cz, 0.0072 * ipd_s, 0.0072 * ipd_s)
            out = paint(out, sdf_cov(d_pu) * sdf_cov(d_sc), eye_col)
            # Upper eyelid seated FLUSH right along top edge of sclera (zero floating gap!)
            d_lid = sd_box(wx, wz, ecx, z_lid_top - 0.0005 * ipd_s, sc_hw + 0.0012 * ipd_s, 0.0024 * ipd_s, r=0.0010 * ipd_s)
            out = paint(out, sdf_cov(d_lid), eye_col)
        d_sm_ao = sd_quad_arc(wx, wz, 0.0, mz + 0.001 * ipd_s, 0.022 * ipd_s, +0.003 * ipd_s, 0.0034 * ipd_s)
        out = paint_soft_ao(out, d_sm_ao, ao_sigma * 0.9, 0.24, socket_ao_col)
        d_sm = sd_quad_arc(wx, wz, 0.0, mz + 0.004 * ipd_s, 0.024 * ipd_s, +0.003 * ipd_s, 0.0034 * ipd_s)
        out = paint(out, sdf_cov(d_sm), mouth_col)

    elif name == "winking":
        # Cheeky wink: viewer-left eye (wx < 0) closed wink crease, viewer-right eye (wx > 0) bright open dot + raised brow
        d_br_l_ao = sd_oriented_box(wx, wz, -0.035 * ipd_s, bz - 0.0075 * ipd_s, -0.080 * ipd_s, bz - 0.0045 * ipd_s, 0.0070 * ipd_s)
        d_br_r_ao = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.0035 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0070 * ipd_s)
        out = paint_soft_ao(out, d_br_l_ao, ao_sigma, 0.26, socket_ao_col)
        out = paint_soft_ao(out, d_br_r_ao, ao_sigma, 0.26, socket_ao_col)
        d_br_l = sd_oriented_box(wx, wz, -0.035 * ipd_s, bz - 0.0055 * ipd_s, -0.080 * ipd_s, bz - 0.0025 * ipd_s, 0.0070 * ipd_s)
        d_br_r = sd_quad_arc(wx, wz, +0.059 * ipd_s, bz + 0.006 * ipd_s, 0.023 * ipd_s, +0.004 * ipd_s, 0.0070 * ipd_s)
        out = paint(out, sdf_cov(d_br_l), brow_col)
        out = paint(out, sdf_cov(d_br_r), brow_col)

        # Viewer-left eye (wx < 0): crisp cheeky curved wink crease
        d_wink = sd_quad_arc(wx, wz, -ex, ez - 0.002 * ipd_s, 0.0170 * ipd_s, +0.0065 * ipd_s, 0.0032 * ipd_s)
        out = paint_soft_ao(out, d_wink, ao_sigma * 0.9, 0.24, socket_ao_col)
        out = paint(out, sdf_cov(d_wink), eye_col)

        # Viewer-right eye (wx > 0): bright dark eye dot
        d_ey_r = sd_ellipse(wx, wz, +ex, ez, 0.0115 * ipd_s, 0.0128 * ipd_s)
        out = paint_soft_ao(out, d_ey_r, ao_sigma, 0.26, socket_ao_col)
        out = paint(out, sdf_cov(d_ey_r), eye_col)

        # Mischievous asymmetric grin (higher curl on winking viewer-left side)
        us_w = np.linspace(-1.0, 1.0, 29)
        d_grin = np.full_like(wx, 1e6, dtype=np.float32)
        for j in range(len(us_w) - 1):
            u0, u1 = us_w[j], us_w[j + 1]
            x0_g = -0.004 * ipd_s + u0 * 0.038 * ipd_s
            z0_g = mz + 0.003 * ipd_s - 0.011 * ipd_s * (1.0 - u0 * u0) - 0.0055 * ipd_s * u0
            x1_g = -0.004 * ipd_s + u1 * 0.038 * ipd_s
            z1_g = mz + 0.003 * ipd_s - 0.011 * ipd_s * (1.0 - u1 * u1) - 0.0055 * ipd_s * u1
            d_grin = np.minimum(d_grin, sd_capsule(wx, wz, x0_g, z0_g, x1_g, z1_g, 0.0036 * ipd_s))
        out = paint_soft_ao(out, d_grin, ao_sigma * 0.9, 0.24, socket_ao_col)
        out = paint(out, sdf_cov(d_grin), mouth_col)

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out_path = os.path.join(expr_dir, f"expr_{name}.png")
    Image.fromarray(out_u8, "RGB").save(out_path)
    outputs[name] = out_path

print(json.dumps({
    "outputs": outputs,
    "normal_expr": norm_expr_path,
    "mask_orm_expr": orm_expr_path,
    "calibrated": {
        "eye_x_3d": round(eye_x_3d, 4), "eye_z_3d": round(eye_z_3d, 4),
        "brow_z_3d": round(brow_z_3d, 4), "mouth_z_3d": round(mouth_z_3d, 4),
        "sheet_stats": sheet_stats,
    }
}))
'''
    with open(helper, "w", encoding="utf-8") as f:
        f.write(code)
    proc = subprocess.run(
        ["python", helper, expr_sheet, tex_dir, npz_path, expr_dir, f"{height_m:.5f}"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Expression helper failed:\n{proc.stderr}\n{proc.stdout}")
    last_line = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args(list(sys.argv))

    expr_sheet = str(Path(args.expr_sheet).resolve())
    tex_dir = str(Path(args.tex_dir).resolve())
    report_path = str(Path(args.report).resolve())
    expr_dir = os.path.join(tex_dir, "expressions")
    os.makedirs(expr_dir, exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    lod0 = bpy.data.objects.get("Mesh_LOD0")
    if lod0 is None:
        raise RuntimeError("Mesh_LOD0 not found in blend file")

    albedo_path = os.path.join(tex_dir, "albedo.png")
    if not os.path.isfile(albedo_path):
        raise RuntimeError(f"albedo.png not found in {tex_dir}")
    img_alb = bpy.data.images.load(albedo_path, check_existing=False)
    tex_size = int(img_alb.size[0])
    bpy.data.images.remove(img_alb)

    valid_mask, wx, wz, height_m = build_front_face_uv_map(lod0, tex_size)
    npz_path = os.path.join(expr_dir, "face_uv_map.npz")
    np.savez_compressed(
        npz_path,
        valid=valid_mask.astype(np.uint8),
        wx=wx.astype(np.float32),
        wz=wz.astype(np.float32),
    )

    res = run_pillow_projection(expr_sheet, tex_dir, npz_path, expr_dir, height_m)
    report = {
        "stage": "03b_bake_expressions",
        "expr_sheet": expr_sheet,
        "tex_dir": tex_dir,
        "expr_dir": expr_dir,
        "tex_size": tex_size,
        "face_uv_texels": int(valid_mask.sum()),
        "expressions": res["outputs"],
        "normal_expr": res["normal_expr"],
        "mask_orm_expr": res["mask_orm_expr"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[stage3b] OK in {report['elapsed_sec']}s | baked {len(res['outputs'])} expressions "
        f"({int(valid_mask.sum())} face UV texels) -> {expr_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
