"""Generic Phase 1 Preview Renderer: Source_High | Mesh_LOD0 Lit | Quad Wireframe | Baked Maps 2x2.

CLI:
    blender -b --python-exit-code 1 -P render_preview.py -- \
        --source-blend <stage1.blend> \
        --output-blend <stage3_or_4.blend> \
        --tex-dir <tex_dir> \
        --out-png <preview_phase1.png>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import bpy
import mathutils
import numpy as np

FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Render Phase 1 comparison PNG")
    ap.add_argument("--source-blend", required=True)
    ap.add_argument("--output-blend", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--out-png", required=True)
    return ap.parse_args(argv)


def configure_studio(center: mathutils.Vector, diag: float) -> bpy.types.Object:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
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
    for d in prefs.devices:
        d.use = d.type == chosen
    sc.cycles.device = "GPU" if chosen != "CPU" else "CPU"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = False

    sc.render.resolution_x = 512
    sc.render.resolution_y = 512
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.0

    if sc.world is None:
        sc.world = bpy.data.worlds.new("PreviewWorld")
    sc.world.use_nodes = True
    bg = next((n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    # Camera aiming at bbox center from front-left 3/4 view
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    sc.collection.objects.link(cam_obj)
    view_dir = mathutils.Vector((-0.42, -0.92, 0.24)).normalized()
    dist = max(diag * 1.55, 0.45)
    cam_obj.location = center + view_dir * dist
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam_obj

    # Neutral 3-point lighting scaled cleanly by diag
    lights = [
        ("Key", (-1.1, -1.3, 1.4), 2.8, diag * 0.9, (1.0, 0.98, 0.95)),
        ("Fill", (1.2, -1.0, 0.7), 1.4, diag * 1.2, (0.90, 0.94, 1.0)),
        ("Rim", (0.2, 1.4, 1.2), 2.2, diag * 0.8, (0.95, 0.97, 1.0)),
    ]
    for lname, off, energy, sz, col in lights:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy * (diag * diag) * 14.0
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        lo.location = center + mathutils.Vector(off) * diag
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)

    return cam_obj


def append_object(blend_path: str, obj_name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(blend_path, link=False) as (data_from, data_to):
        if obj_name not in data_from.objects:
            raise RuntimeError(f"Object '{obj_name}' not found in {blend_path}")
        data_to.objects = [obj_name]
    for o in bpy.data.objects:
        if o not in before and o.type == "MESH":
            if o.name not in bpy.context.scene.collection.objects:
                bpy.context.scene.collection.objects.link(o)
            o.hide_render = False
            o.hide_viewport = False
            return o
    raise RuntimeError(f"Failed to append '{obj_name}' from {blend_path}")


def bbox_center_and_diag(obj: bpy.types.Object) -> tuple[mathutils.Vector, float]:
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return mathutils.Vector((0.0, 0.0, 0.0)), 1.0
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    bmin = co.min(axis=0)
    bmax = co.max(axis=0)
    center = mathutils.Vector(0.5 * (bmin + bmax))
    diag = float(np.linalg.norm(bmax - bmin))
    return center, max(diag, 0.1)


def load_display_rgba(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    if w <= 0 or h <= 0:
        bpy.data.images.remove(img)
        return None
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape(h, w, 4)


def resize_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape[:2]
    ys = np.clip((np.arange(out_h) * in_h / out_h).astype(np.int32), 0, in_h - 1)
    xs = np.clip((np.arange(out_w) * in_w / out_w).astype(np.int32), 0, in_w - 1)
    return arr[ys[:, None], xs[None, :]]


def draw_label(canvas: np.ndarray, text: str, x0: int, y_top_row: int, scale: int = 2) -> None:
    """Draw crisp bitmap label in bottom-up image coordinates (y_top_row is near H-1)."""
    h, w, _ = canvas.shape
    tw = len(text) * 6 * scale + 10
    th = 7 * scale + 8
    y0 = max(0, y_top_row - th)
    x1 = min(w, x0 + tw)
    canvas[y0:y_top_row, x0:x1, :3] = canvas[y0:y_top_row, x0:x1, :3] * 0.35

    cx = x0 + 5
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for gr, row_bits in enumerate(glyph):
            for gc, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                py = y_top_row - 5 - gr * scale
                px = cx + gc * scale
                if 0 <= py - scale + 1 and py < h and 0 <= px and px + scale <= w:
                    canvas[py - scale + 1 : py + 1, px : px + scale, :3] = 0.96
        cx += 6 * scale


def main() -> int:
    args = parse_args(list(sys.argv))
    out_png = str(Path(args.out_png).resolve())
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    src_obj = append_object(str(Path(args.source_blend).resolve()), "Source_High")
    center, diag = bbox_center_and_diag(src_obj)
    configure_studio(center, diag)

    with tempfile.TemporaryDirectory(prefix="forge3d_prev_") as tmp:
        p_src = os.path.join(tmp, "src.png")
        p_lit = os.path.join(tmp, "lit.png")
        p_wire = os.path.join(tmp, "wire.png")

        sc = bpy.context.scene
        sc.render.filepath = p_src
        bpy.ops.render.render(write_still=True)

        bpy.data.objects.remove(src_obj, do_unlink=True)
        lod0 = append_object(str(Path(args.output_blend).resolve()), "Mesh_LOD0")
        sc.render.filepath = p_lit
        bpy.ops.render.render(write_still=True)

        # Clay + quad-edge Wireframe overlay
        clay_mat = bpy.data.materials.new("_PrevClay")
        clay_mat.use_nodes = True
        bsdf_c = clay_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf_c:
            bsdf_c.inputs["Base Color"].default_value = (0.80, 0.82, 0.85, 1.0)
            bsdf_c.inputs["Roughness"].default_value = 0.65
        lod0.data.materials.clear()
        lod0.data.materials.append(clay_mat)

        wire_mat = bpy.data.materials.new("_PrevWire")
        wire_mat.use_nodes = True
        bsdf_w = wire_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf_w:
            bsdf_w.inputs["Base Color"].default_value = (0.04, 0.05, 0.08, 1.0)
            bsdf_w.inputs["Roughness"].default_value = 0.90

        wire_obj = lod0.copy()
        wire_obj.data = lod0.data.copy()
        wire_obj.name = "_PrevWireObj"
        wire_obj.modifiers.clear()
        sc.collection.objects.link(wire_obj)
        wire_obj.data.materials.clear()
        wire_obj.data.materials.append(wire_mat)
        wm = wire_obj.modifiers.new("Wire", "WIREFRAME")
        wm.thickness = max(diag * 0.0020, 0.0012)
        wm.use_replace = True
        wm.use_even_offset = False

        sc.render.filepath = p_wire
        bpy.ops.render.render(write_still=True)

        im_src = load_display_rgba(p_src)
        im_lit = load_display_rgba(p_lit)
        im_wire = load_display_rgba(p_wire)

    # Composite 2048 x 512 PNG
    canvas = np.full((512, 2048, 4), 1.0, dtype=np.float32)
    canvas[:, :, :3] = 0.10
    if im_src is not None:
        canvas[:, 0:512] = resize_nearest(im_src, 512, 512)
    if im_lit is not None:
        canvas[:, 512:1024] = resize_nearest(im_lit, 512, 512)
    if im_wire is not None:
        canvas[:, 1024:1536] = resize_nearest(im_wire, 512, 512)

    tex_dir = str(Path(args.tex_dir).resolve())
    maps = [
        (os.path.join(tex_dir, "albedo.png"), 256, 1536, "ALBEDO"),
        (os.path.join(tex_dir, "normal.png"), 256, 1792, "NORMAL"),
        (os.path.join(tex_dir, "ao.png"), 0, 1536, "AO"),
        (os.path.join(tex_dir, "curvature.png"), 0, 1792, "CURVATURE"),
    ]
    for mpath, ry, rx, lbl in maps:
        arr = load_display_rgba(mpath)
        if arr is not None:
            canvas[ry : ry + 256, rx : rx + 256] = resize_nearest(arr, 256, 256)
        draw_label(canvas, lbl, rx + 6, ry + 250, scale=2)

    # Vertical panel dividers
    for xdiv in (512, 1024, 1536):
        canvas[:, xdiv - 1 : xdiv + 1, :3] = 0.35
    canvas[255:257, 1536:2048, :3] = 0.35
    canvas[:, 1791:1793, :3] = 0.35

    draw_label(canvas, "SOURCE HIGH", 12, 502, scale=2)
    draw_label(canvas, "OUTPUT LOW-POLY", 524, 502, scale=2)
    draw_label(canvas, "QUAD TOPOLOGY", 1036, 502, scale=2)

    out_img = bpy.data.images.new("_PreviewOut", width=2048, height=512, alpha=False, float_buffer=False)
    out_img.colorspace_settings.name = "Non-Color"
    out_img.pixels.foreach_set(np.clip(canvas, 0.0, 1.0).ravel())
    out_img.filepath_raw = out_png
    out_img.file_format = "PNG"
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"
    bpy.context.scene.render.image_settings.color_depth = "8"
    bpy.context.scene.view_settings.view_transform = "Standard"
    out_img.save()
    bpy.data.images.remove(out_img)
    print(f"[preview] Saved {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
