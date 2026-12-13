"""Generate an animated before/after wipe GIF for README.md from verified Phase 3 QA renders.

Usage:
    python scripts/build_readme_gif.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "docs" / "examples" / "phase3_benchmarks.json"
OUT_GIF = ROOT / "docs" / "examples" / "forge3d_before_after.gif"
CHECK_SHEET = ROOT / "out" / "gif_check_frames.png"

# Exact tile geometry from scripts/honest_qa_metrics.py::compose_comparison_sheet
TILE_W = 488
TILE_H = 450
GAP = 16
X_MARGIN = 24
Y_ROW1 = 120
Y_ROW2 = 584
TOP_CROP = 36  # Strips original SRC/OUT top-left label pill cleanly, identically for SRC & OUT
BOT_CROP = 4

W, H = 960, 444
HEADER_H = 58
FOOTER_H = 40
PANEL_W = 456
PANEL_H = 326
PANEL_Y = HEADER_H + 10
LEFT_X = 18
RIGHT_X = W - 18 - PANEL_W


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _extract_pair(cmp_img: Image.Image, col_idx: int) -> tuple[Image.Image, Image.Image]:
    """Slice registered (src, out) views resized to PANEL_W x PANEL_H."""
    x0 = X_MARGIN + col_idx * (TILE_W + GAP) + 2
    x1 = X_MARGIN + col_idx * (TILE_W + GAP) + TILE_W - 2
    src_crop = cmp_img.crop((x0, Y_ROW1 + TOP_CROP, x1, Y_ROW1 + TILE_H - BOT_CROP))
    out_crop = cmp_img.crop((x0, Y_ROW2 + TOP_CROP, x1, Y_ROW2 + TILE_H - BOT_CROP))
    return (
        src_crop.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS),
        out_crop.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS),
    )


def _draw_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, bg: tuple[int, int, int], fg: tuple[int, int, int], font) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    draw.rounded_rectangle([x, y, x + tw + pad_x * 2, y + th + pad_y * 2 + 2], radius=5, fill=bg)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=font)


def _render_frame(
    entry: dict,
    model_idx: int,
    total_models: int,
    front_pair: tuple[Image.Image, Image.Image],
    close_pair: tuple[Image.Image, Image.Image],
    wipe_frac: float,
    fonts: dict,
) -> Image.Image:
    """Render one frame where wipe_frac in [0..1] sweeps AFTER over BEFORE from left to right."""
    frame = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(frame)

    # Top bar
    draw.rectangle([0, 0, W, HEADER_H], fill=(19, 25, 36))
    draw.line([0, HEADER_H, W, HEADER_H], fill=(42, 54, 74), width=1)

    title = (
        f"Forge3D  |  {entry['label']}: {entry['source_tris']:,} -> {entry['lod0_tris']:,} tris "
        f"(-{entry['reduction_pct']:.1f}%)"
    )
    stats = (
        f"IoU {entry['mean_iou']:.3f}  |  SSIM {entry['turntable_ssim']:.3f}  |  "
        f"{entry['quad_pct']:.0f}% Quads  |  QA {entry['score']:.1f}/100"
    )
    draw.text((18, 8), title, fill=(242, 246, 252), font=fonts["title"])
    draw.text((18, 33), f"Source: {entry['source_name']}   ->   forge3d input.glb --tris {entry['lod0_tris']} --profile {entry['profile']}", fill=(150, 168, 194), font=fonts["sub"])
    sb = draw.textbbox((0, 0), stats, font=fonts["badge"])
    draw.text((W - 18 - (sb[2] - sb[0]), 10), stats, fill=(92, 225, 168), font=fonts["badge"])

    split_px = int(round(PANEL_W * max(0.0, min(1.0, wipe_frac))))
    for px, (src_im, out_im), view_lbl in (
        (LEFT_X, front_pair, "FRONT TURNTABLE"),
        (RIGHT_X, close_pair, "DETAIL CLOSE-UP"),
    ):
        panel = src_im.copy()
        if split_px > 0:
            panel.paste(out_im.crop((0, 0, split_px, PANEL_H)), (0, 0))
        frame.paste(panel, (px, PANEL_Y))
        draw.rectangle([px, PANEL_Y, px + PANEL_W, PANEL_Y + PANEL_H], outline=(52, 66, 90), width=2)

        # Wipe divider line when mid-transition
        if 4 < split_px < PANEL_W - 4:
            lx = px + split_px
            draw.line([lx, PANEL_Y + 2, lx, PANEL_Y + PANEL_H - 2], fill=(72, 228, 255), width=3)

        # Corner tags
        _draw_pill(draw, px + 8, PANEL_Y + 8, view_lbl, (20, 26, 38), (195, 210, 232), fonts["tag"])
        if split_px <= 16:
            _draw_pill(draw, px + PANEL_W - 154, PANEL_Y + 8, "BEFORE: HIGH-POLY", (92, 42, 42), (255, 224, 224), fonts["tag"])
        elif split_px >= PANEL_W - 16:
            _draw_pill(draw, px + PANEL_W - 156, PANEL_Y + 8, "AFTER: LOW-POLY BAKED", (22, 86, 56), (218, 255, 236), fonts["tag"])
        else:
            _draw_pill(draw, px + 8, PANEL_Y + PANEL_H - 28, "AFTER (BAKED)", (22, 86, 56), (218, 255, 236), fonts["tag"])
            _draw_pill(draw, px + PANEL_W - 118, PANEL_Y + PANEL_H - 28, "BEFORE (RAW)", (92, 42, 42), (255, 224, 224), fonts["tag"])

    # Footer progress dots + profile badge
    fy0 = H - FOOTER_H
    draw.rectangle([0, fy0, W, H], fill=(17, 22, 32))
    draw.line([0, fy0, W, fy0], fill=(38, 48, 66), width=1)
    verdict_txt = f"0 code edits across {total_models} categories  |  Lost3D: 0  |  Outward Normals: {entry['outward_normal_pct']:.0f}%"
    draw.text((18, fy0 + 11), verdict_txt, fill=(168, 184, 206), font=fonts["sub"])

    dot_r = 5
    dot_gap = 18
    dots_x0 = W - 22 - (total_models - 1) * dot_gap
    dot_y = fy0 + FOOTER_H // 2
    for idx in range(total_models):
        cx = dots_x0 + idx * dot_gap
        col = (72, 228, 255) if idx == model_idx else (62, 74, 96)
        draw.ellipse([cx - dot_r, dot_y - dot_r, cx + dot_r, dot_y + dot_r], fill=col)

    return frame


def main() -> int:
    benchmarks = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    by_cat = {b["category"]: b for b in benchmarks}
    ordered = [
        by_cat[k]
        for k in ("ai_hero", "vehicle", "animal", "humanoid", "prop", "weapon")
        if k in by_cat
    ]
    if not ordered:
        raise RuntimeError("No benchmark entries found in phase3_benchmarks.json")

    fonts = {
        "title": _load_font(19, bold=True),
        "badge": _load_font(15, bold=True),
        "sub": _load_font(13, bold=False),
        "tag": _load_font(12, bold=True),
    }

    # Wipe curve: hold BEFORE -> sweep -> pause 50/50 -> finish sweep -> hold AFTER -> quick sweep back
    schedule = [
        (0.00, 480),
        (0.18, 70),
        (0.36, 70),
        (0.50, 560),
        (0.68, 70),
        (0.86, 70),
        (1.00, 960),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []
    check_tiles: list[Image.Image] = []

    for m_idx, entry in enumerate(ordered):
        cmp_path = ROOT / entry["comparison_png"]
        cmp_img = Image.open(cmp_path).convert("RGB")
        front_pair = _extract_pair(cmp_img, 0)
        close_pair = _extract_pair(cmp_img, 3)

        model_frames = []
        for frac, dur in schedule:
            fr = _render_frame(entry, m_idx, len(ordered), front_pair, close_pair, frac, fonts)
            qfr = fr.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            frames.append(qfr)
            durations.append(dur)
            model_frames.append(fr)

        if m_idx in (0, 1, 3):  # Capture BEFORE / 50-50 / AFTER visual inspection sheet
            check_tiles.extend([model_frames[0], model_frames[3], model_frames[6]])

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    if check_tiles:
        cols = 3
        rows = len(check_tiles) // cols
        sheet = Image.new("RGB", (cols * W, rows * H), (10, 12, 18))
        for i, tile in enumerate(check_tiles):
            r, c = divmod(i, cols)
            sheet.paste(tile, (c * W, r * H))
        CHECK_SHEET.parent.mkdir(parents=True, exist_ok=True)
        sheet.resize((1920, int(round(1920 * sheet.height / sheet.width))), Image.Resampling.LANCZOS).save(CHECK_SHEET)

    size_mb = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"[Forge3D GIF] Wrote {OUT_GIF} ({len(frames)} frames, {W}x{H}, {size_mb:.2f} MB)")
    if CHECK_SHEET.is_file():
        print(f"[Forge3D GIF] Check sheet: {CHECK_SHEET}")
    if size_mb > 4.5:
        print(f"[Forge3D GIF] WARNING: size {size_mb:.2f} MB > 4.5 MB limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
