"""Generate a self-contained high-poly procedural GLB prop for Forge3D one-command demos.

Usage:
    blender -b --python-exit-code 1 -P scripts/generate_demo_asset.py -- <out_glb>
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
import numpy as np


def _profile_radius_at_z(t: float) -> float:
    """Smooth revolved silhouette profile for an ornate ceramic & brass chalice (~1.0m tall)."""
    if t < 0.06:
        # Wide stepped foot base
        return 0.28 - 0.03 * (t / 0.06)
    if t < 0.14:
        # Lower pedestal bevel & cove
        u = (t - 0.06) / 0.08
        return 0.25 - 0.11 * math.sin(u * math.pi * 0.5)
    if t < 0.22:
        # Narrowed stem collar with subtle bead
        u = (t - 0.14) / 0.08
        return 0.14 + 0.03 * math.sin(u * math.pi)
    if t < 0.68:
        # Swelled fluted goblet belly
        u = (t - 0.22) / 0.46
        return 0.14 + 0.19 * math.sin(u * math.pi * 0.78) ** 0.75
    if t < 0.76:
        # Neck constriction and brass collar ring
        u = (t - 0.68) / 0.08
        return 0.26 - 0.07 * math.sin(u * math.pi * 0.5) + 0.025 * math.exp(-((u - 0.6) * 5.0) ** 2)
    if t < 0.90:
        # Flared crown rim
        u = (t - 0.76) / 0.14
        return 0.19 + 0.12 * (u ** 0.85)
    # Domed lid & top finial knob
    u = (t - 0.90) / 0.10
    if u < 0.55:
        uu = u / 0.55
        return 0.31 * (1.0 - 0.72 * uu * uu)
    uu = (u - 0.55) / 0.45
    return 0.088 * math.cos(uu * math.pi * 0.48)


def _create_procedural_textures(tex_dir: str) -> tuple[bpy.types.Image, bpy.types.Image]:
    """Create a 512x512 high-contrast albedo & roughness/metallic PBR pair cleanly in NumPy."""
    size = 512
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]  # bottom->top
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

    # Base deep teal ceramic glaze with vertical subtle variation
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = 0.08 + 0.03 * np.sin(u * 2.0 * np.pi * 12.0)
    rgb[..., 1] = 0.28 + 0.05 * np.cos(v * 2.0 * np.pi * 4.0)
    rgb[..., 2] = 0.36 + 0.04 * np.sin((u + v) * 2.0 * np.pi * 6.0)
    rough = np.full((size, size), 0.34, dtype=np.float32)

    # Ornate burnished brass bands at foot (0.04..0.14), stem bead (0.16..0.22), collar (0.71..0.77), rim (0.87..1.0)
    brass_col = np.array([0.82, 0.59, 0.22], dtype=np.float32)
    dark_bronze = np.array([0.20, 0.14, 0.08], dtype=np.float32)
    ivory_enamel = np.array([0.88, 0.84, 0.74], dtype=np.float32)

    bands = (
        ((v >= 0.03) & (v <= 0.14))
        | ((v >= 0.17) & (v <= 0.21))
        | ((v >= 0.71) & (v <= 0.77))
        | (v >= 0.87)
    )
    rgb = np.where(bands[..., None], brass_col[None, None, :], rgb)
    rough = np.where(bands, 0.24, rough)

    # Geometric zig-zag fretwork pattern along belly (0.34..0.58) for crisp close-up texture detail
    mid_band = (v >= 0.34) & (v <= 0.58)
    border_lines = ((np.abs(v - 0.35) < 0.012) | (np.abs(v - 0.57) < 0.012)) & np.ones_like(u, dtype=bool)
    zig = np.abs(((u * 10.0) % 1.0) - 0.5) * 2.0
    zig_band = mid_band & (np.abs((v - 0.46) / 0.08 - (zig - 0.5)) < 0.14)
    medallion = ((np.sin(u * 2.0 * np.pi * 6.0) > 0.72) & (v >= 0.25) & (v <= 0.31))

    rgb = np.where(border_lines[..., None], brass_col[None, None, :], rgb)
    rgb = np.where(zig_band[..., None], ivory_enamel[None, None, :], rgb)
    rgb = np.where(medallion[..., None], dark_bronze[None, None, :], rgb)
    rough = np.where(zig_band | medallion, 0.46, rough)

    # Subtle micro patina speckles so Bake & Delight captures rich real-world texels
    rng = np.random.default_rng(42)
    speckle = rng.normal(0.0, 0.022, size=(size, size, 1)).astype(np.float32)
    rgb = np.clip(rgb + speckle, 0.02, 0.98)

    rgba_alb = np.concatenate([rgb, np.ones((size, size, 1), dtype=np.float32)], axis=-1).astype(np.float32)
    alb_tmp = bpy.data.images.new("DemoChalice_Albedo_Tmp", width=size, height=size, alpha=True)
    _ = len(alb_tmp.pixels)
    alb_tmp.pixels.foreach_set(rgba_alb.ravel())
    alb_tmp.update()
    alb_path = os.path.join(tex_dir, "demo_albedo.png")
    alb_tmp.filepath_raw = alb_path
    alb_tmp.file_format = "PNG"
    alb_tmp.save()
    bpy.data.images.remove(alb_tmp)
    img_alb = bpy.data.images.load(alb_path)
    img_alb.colorspace_settings.name = "sRGB"
    img_alb.pack()

    rgh_val = np.clip(rough + 0.14, 0.25, 0.78).astype(np.float32)
    rgba_rgh = np.stack([rgh_val, rgh_val, rgh_val, np.ones_like(rgh_val)], axis=-1).astype(np.float32)
    rgh_tmp = bpy.data.images.new("DemoChalice_Roughness_Tmp", width=size, height=size, alpha=True)
    _ = len(rgh_tmp.pixels)
    rgh_tmp.pixels.foreach_set(rgba_rgh.ravel())
    rgh_tmp.update()
    rgh_path = os.path.join(tex_dir, "demo_roughness.png")
    rgh_tmp.filepath_raw = rgh_path
    rgh_tmp.file_format = "PNG"
    rgh_tmp.save()
    bpy.data.images.remove(rgh_tmp)
    img_rgh = bpy.data.images.load(rgh_path)
    img_rgh.colorspace_settings.name = "Non-Color"
    img_rgh.pack()

    return img_alb, img_rgh


def build_demo_glb(out_glb: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    out_dir = os.path.dirname(os.path.abspath(out_glb))
    os.makedirs(out_dir, exist_ok=True)

    # Build clean watertight high-poly revolved mesh (~15,360 tris) with UV seams and flutes
    n_rings = 96
    n_segs = 80
    height_m = 1.0
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    ring_verts: list[list[bmesh.types.BMVert]] = []
    for iz in range(n_rings + 1):
        t = iz / n_rings
        z = t * height_m
        r_base = max(0.008 if 0 < iz < n_rings else 0.002, _profile_radius_at_z(t))
        # Modulate belly/crown with 12 clean ribs/flutes for baked normal & AO relief
        flute_w = 0.0
        if 0.24 <= t <= 0.66:
            flute_w = 0.016 * math.sin(((t - 0.24) / 0.42) * math.pi)
        elif 0.78 <= t <= 0.89:
            flute_w = 0.009 * math.sin(((t - 0.78) / 0.11) * math.pi)

        row = []
        for iseg in range(n_segs):
            ang = (2.0 * math.pi * iseg) / n_segs
            r = max(0.002, r_base + flute_w * math.cos(12.0 * ang))
            v = bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
            row.append(v)
        ring_verts.append(row)

    # Side quad grid + UV coords
    for iz in range(n_rings):
        v0_norm = iz / n_rings
        v1_norm = (iz + 1) / n_rings
        for iseg in range(n_segs):
            jseg = (iseg + 1) % n_segs
            u0 = iseg / n_segs
            u1 = (iseg + 1) / n_segs
            f = bm.faces.new(
                (
                    ring_verts[iz][iseg],
                    ring_verts[iz][jseg],
                    ring_verts[iz + 1][jseg],
                    ring_verts[iz + 1][iseg],
                )
            )
            f.smooth = True
            uvs = ((u0, v0_norm), (u1, v0_norm), (u1, v1_norm), (u0, v1_norm))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    # Watertight flat caps at bottom & top finial tip
    v_bot = bm.verts.new((0.0, 0.0, 0.0))
    v_top = bm.verts.new((0.0, 0.0, height_m + 0.004))
    for iseg in range(n_segs):
        jseg = (iseg + 1) % n_segs
        fb = bm.faces.new((ring_verts[0][jseg], ring_verts[0][iseg], v_bot))
        for loop in fb.loops:
            loop[uv_layer].uv = (0.5, 0.01)
        ft = bm.faces.new((ring_verts[-1][iseg], ring_verts[-1][jseg], v_top))
        for loop in ft.loops:
            loop[uv_layer].uv = (0.5, 0.99)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("DemoChalice_High")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("DemoChalice_High", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Material with procedural high-contrast PBR maps
    img_alb, img_rgh = _create_procedural_textures(out_dir)
    mat = bpy.data.materials.new("DemoChalice_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.20
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = img_alb
    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = img_rgh
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    obj.data.materials.append(mat)

    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )
    tri_count = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    print(f"[Forge3D Demo] Generated {out_glb} ({tri_count:,} tris)")


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        print("Usage: blender -b -P scripts/generate_demo_asset.py -- <out_glb>", file=sys.stderr)
        return 1
    build_demo_glb(argv[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
