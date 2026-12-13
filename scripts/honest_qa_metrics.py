"""Pure-NumPy Honest QA Metrics & Side-by-Side Comparison Sheet Compositor.

Zero external dependencies beyond Python stdlib and NumPy so this module runs
identically inside Blender Python and system Python. Optionally uses `lpips` +
`torch` if installed, and labels the metric backend honestly without faking LPIPS.

Coordinate convention:
    All 2D image arrays passed into this module MUST be top-down (row 0 = top,
    col 0 = left), float32 in [0.0, 1.0].
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


_LPIPS_CACHE: dict[str, Any] = {"checked": False, "fn": None, "device": "cpu"}


# ---------------------------------------------------------------------------
# Pure-NumPy Image & Geometry Primitives
# ---------------------------------------------------------------------------


def gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Return normalized 1D Gaussian kernel of odd length `size`."""
    size = max(3, int(size) | 1)
    half = size // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * max(sigma, 1e-4) ** 2))
    k /= np.maximum(k.sum(), 1e-8)
    return k.astype(np.float32)


def convolve_separable_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Reflect-padded separable 2D convolution on (H, W) or (H, W, C) float32 arrays."""
    k = np.asarray(kernel, dtype=np.float32).ravel()
    r = len(k) // 2
    if r == 0:
        return img.astype(np.float32, copy=True)

    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]

    # Axis 0 (vertical)
    pad_y = ((r, r), (0, 0)) if arr.ndim == 2 else ((r, r), (0, 0), (0, 0))
    py = np.pad(arr, pad_y, mode="reflect")
    acc_y = np.zeros_like(arr, dtype=np.float32)
    for i, wi in enumerate(k):
        if wi != 0.0:
            acc_y += wi * py[i : i + h]

    # Axis 1 (horizontal)
    pad_x = ((0, 0), (r, r)) if arr.ndim == 2 else ((0, 0), (r, r), (0, 0))
    px = np.pad(acc_y, pad_x, mode="reflect")
    acc_xy = np.zeros_like(arr, dtype=np.float32)
    for j, wj in enumerate(k):
        if wj != 0.0:
            acc_xy += wj * px[:, j : j + w]

    return acc_xy


def binary_dilate(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Vectorized 2D binary dilation using an octagonal/Euclidean disc structuring element."""
    m = np.asarray(mask, dtype=bool)
    r = int(radius)
    if r <= 0 or m.size == 0 or not m.any():
        return m.copy()
    h, w = m.shape
    padded = np.pad(m, ((r, r), (r, r)), mode="constant", constant_values=False)
    out = np.zeros_like(m, dtype=bool)
    r2 = r * r + 1
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r2:
                y0 = r + dy
                x0 = r + dx
                out |= padded[y0 : y0 + h, x0 : x0 + w]
    return out


def binary_erode(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Vectorized 2D binary erosion (complement of background dilation with boundary padding)."""
    m = np.asarray(mask, dtype=bool)
    r = int(radius)
    if r <= 0 or m.size == 0:
        return m.copy()
    padded = np.pad(~m, ((1, 1), (1, 1)), mode="constant", constant_values=True)
    dil = binary_dilate(padded, radius=r)
    return ~dil[1:-1, 1:-1]


def connected_components_2d(mask: np.ndarray) -> list[dict]:
    """4-connected components BFS over nonzero pixels, sorted descending by area `px`."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    h, w = m.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(m)
    comps: list[dict] = []

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        px = 0
        sum_y = 0
        sum_x = 0
        y0 = y1 = sy
        x0 = x1 = sx
        while q:
            cy, cx = q.popleft()
            px += 1
            sum_y += cy
            sum_x += cx
            if cy < y0:
                y0 = cy
            if cy > y1:
                y1 = cy
            if cx < x0:
                x0 = cx
            if cx > x1:
                x1 = cx
            if cy > 0 and m[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and m[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and m[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and m[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                q.append((cy, cx + 1))

        comps.append(
            {
                "px": px,
                "bbox": (int(y0), int(x0), int(y1), int(x1)),
                "centroid": (round(sum_y / px, 1), round(sum_x / px, 1)),
            }
        )

    comps.sort(key=lambda c: c["px"], reverse=True)
    return comps


def sobel_grad(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gradients (gx, gy, mag) normalized to ~[0, 1] scale."""
    g = np.asarray(gray, dtype=np.float32)
    p = np.pad(g, ((1, 1), (1, 1)), mode="reflect")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    mag = np.sqrt(gx * gx + gy * gy)
    return gx.astype(np.float32), gy.astype(np.float32), mag.astype(np.float32)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert top-down sRGB [0,1] array (..., 3) into CIE L*a*b* (D65)."""
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # sRGB to XYZ (D65, normalized by reference white Xn=0.95047, Yn=1.00000, Zn=1.08883)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_val = 116.0 * fy - 16.0
    a_val = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)
    return np.stack([l_val, a_val, b_val], axis=-1).astype(np.float32)


def composite_over_bg(
    rgba: np.ndarray, bg_rgb: tuple[float, float, float] = (0.14, 0.15, 0.18)
) -> tuple[np.ndarray, np.ndarray]:
    """Composite straight or premultiplied-safe RGBA top-down float32 over flat studio background."""
    arr = np.asarray(rgba, dtype=np.float32)
    if arr.shape[-1] == 3:
        alpha = np.ones(arr.shape[:2], dtype=np.float32)
        return np.clip(arr, 0.0, 1.0), alpha
    alpha = np.clip(arr[..., 3], 0.0, 1.0)
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    bg = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    comp = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    return np.clip(comp, 0.0, 1.0), alpha


def region_label_2d(cy: float, cx: float, h: int, w: int) -> str:
    """Map top-down 2D centroid to human-readable quadrant/zone label."""
    ny = cy / max(1.0, float(h))
    nx = cx / max(1.0, float(w))
    vy = "upper" if ny < 0.36 else ("lower" if ny > 0.64 else "mid")
    vx = "left" if nx < 0.38 else ("right" if nx > 0.62 else "center")
    return f"{vy}-{vx}"


def region_label_3d(pt: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> str:
    """Map world-space 3D point (-Y forward, +Z up) into a readable anatomical/spatial zone."""
    span = np.maximum(np.asarray(bmax, dtype=np.float64) - np.asarray(bmin, dtype=np.float64), 1e-6)
    rel = (np.asarray(pt, dtype=np.float64) - np.asarray(bmin, dtype=np.float64)) / span
    nx, ny, nz = float(rel[0]), float(rel[1]), float(rel[2])
    z_lbl = "upper" if nz > 0.68 else ("lower" if nz < 0.34 else "mid")
    y_lbl = "front" if ny < 0.38 else ("back" if ny > 0.62 else "core")
    # Model faces -Y, so model's own right side is -X and left side is +X
    x_lbl = "right" if nx < 0.42 else ("left" if nx > 0.58 else "center")
    return f"{z_lbl}-{y_lbl}-{x_lbl}"


# ---------------------------------------------------------------------------
# Quantitative Visual & Geometric Metrics
# ---------------------------------------------------------------------------


def compute_silhouette_metrics(
    alpha_src: np.ndarray,
    alpha_out: np.ndarray,
    thresh: float = 0.5,
    diff_dilate_px: int = 2,
) -> dict:
    """Compute Silhouette IoU, recall, precision, and coherent missing/extra silhouette blobs."""
    m_src = np.asarray(alpha_src) > thresh
    m_out = np.asarray(alpha_out) > thresh
    h, w = m_src.shape

    src_area = int(m_src.sum())
    out_area = int(m_out.sum())
    inter = int((m_src & m_out).sum())
    union = int((m_src | m_out).sum())

    iou = float(inter) / float(max(1, union))
    recall = float(inter) / float(max(1, src_area))
    precision = float(inter) / float(max(1, out_area))

    missing_mask = m_src & ~binary_dilate(m_out, radius=diff_dilate_px)
    extra_mask = m_out & ~binary_dilate(m_src, radius=diff_dilate_px)

    raw_missing = connected_components_2d(missing_mask)
    raw_extra = connected_components_2d(extra_mask)

    missing_blobs = []
    for c in raw_missing[:3]:
        cy, cx = c["centroid"]
        missing_blobs.append(
            {
                "px": c["px"],
                "frac": round(float(c["px"]) / float(max(1, src_area)), 5),
                "bbox": c["bbox"],
                "centroid": c["centroid"],
                "region": region_label_2d(cy, cx, h, w),
            }
        )

    extra_blobs = []
    for c in raw_extra[:3]:
        cy, cx = c["centroid"]
        extra_blobs.append(
            {
                "px": c["px"],
                "frac": round(float(c["px"]) / float(max(1, src_area)), 5),
                "bbox": c["bbox"],
                "centroid": c["centroid"],
                "region": region_label_2d(cy, cx, h, w),
            }
        )

    return {
        "iou": round(iou, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "src_area_px": src_area,
        "out_area_px": out_area,
        "largest_missing_frac": missing_blobs[0]["frac"] if missing_blobs else 0.0,
        "largest_extra_frac": extra_blobs[0]["frac"] if extra_blobs else 0.0,
        "missing_blobs": missing_blobs,
        "extra_blobs": extra_blobs,
    }


def _ssim_map(a: np.ndarray, b: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    c1 = 0.01**2
    c2 = 0.03**2
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    k64 = np.asarray(kernel, dtype=np.float64)
    k64 = k64 / np.maximum(k64.sum(), 1e-12)
    r = len(k64) // 2

    def _conv(arr: np.ndarray) -> np.ndarray:
        if r == 0:
            return arr
        h, w = arr.shape[:2]
        pad_y = ((r, r), (0, 0)) if arr.ndim == 2 else ((r, r), (0, 0), (0, 0))
        py = np.pad(arr, pad_y, mode="reflect")
        ay = np.zeros_like(arr, dtype=np.float64)
        for i, wi in enumerate(k64):
            ay += wi * py[i : i + h]
        pad_x = ((0, 0), (r, r)) if arr.ndim == 2 else ((0, 0), (r, r), (0, 0))
        px = np.pad(ay, pad_x, mode="reflect")
        ax = np.zeros_like(arr, dtype=np.float64)
        for j, wj in enumerate(k64):
            ax += wj * px[:, j : j + w]
        return ax

    mu_a = _conv(a64)
    mu_b = _conv(b64)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(0.0, _conv(a64 * a64) - mu_a2)
    sig_b2 = np.maximum(0.0, _conv(b64 * b64) - mu_b2)
    sig_ab = _conv(a64 * b64) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0).astype(np.float32)


def compute_foreground_ssim(
    rgb_src: np.ndarray,
    rgb_out: np.ndarray,
    m_src: np.ndarray,
    m_out: np.ndarray,
) -> dict:
    """Wang et al. (2004) windowed SSIM evaluated strictly over foreground union+margin."""
    a = np.clip(np.asarray(rgb_src, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(rgb_out, dtype=np.float32), 0.0, 1.0)
    m_eval = binary_dilate(np.asarray(m_src, dtype=bool) | np.asarray(m_out, dtype=bool), radius=3)
    eval_px = int(m_eval.sum())
    if eval_px == 0:
        m_eval = np.ones(a.shape[:2], dtype=bool)
        eval_px = int(m_eval.size)

    k = gaussian_kernel_1d(11, 1.5)
    ssim_rgb_map = _ssim_map(a, b, k).mean(axis=-1)

    y_a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    y_b = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    ssim_y_map = _ssim_map(y_a, y_b, k)

    vals_rgb = ssim_rgb_map[m_eval]
    vals_y = ssim_y_map[m_eval]
    return {
        "ssim_rgb": round(float(vals_rgb.mean()), 4),
        "ssim_luma": round(float(vals_y.mean()), 4),
        "ssim_p10": round(float(np.percentile(vals_rgb, 10)), 4),
        "eval_px": eval_px,
    }


def _try_lpips_alex(
    rgb_src: np.ndarray, rgb_out: np.ndarray, m_eval: np.ndarray
) -> float | None:
    """Optionally compute neural LPIPS-Alex on foreground crop if torch+lpips are installed."""
    global _LPIPS_CACHE
    if not _LPIPS_CACHE["checked"]:
        _LPIPS_CACHE["checked"] = True
        try:
            import torch  # type: ignore
            import lpips  # type: ignore

            model = lpips.LPIPS(net="alex", verbose=False)
            model.eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(dev)
            _LPIPS_CACHE["fn"] = model
            _LPIPS_CACHE["device"] = dev
        except Exception:
            _LPIPS_CACHE["fn"] = None

    fn = _LPIPS_CACHE.get("fn")
    if fn is None:
        return None
    try:
        import torch  # type: ignore

        ys, xs = np.nonzero(m_eval)
        if len(ys) < 16:
            return None
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop_a = resize_bilinear(rgb_src[y0:y1, x0:x1], 256, 256)
        crop_b = resize_bilinear(rgb_out[y0:y1, x0:x1], 256, 256)
        ta = torch.from_numpy(crop_a.transpose(2, 0, 1)[None]).float().to(_LPIPS_CACHE["device"]) * 2.0 - 1.0
        tb = torch.from_numpy(crop_b.transpose(2, 0, 1)[None]).float().to(_LPIPS_CACHE["device"]) * 2.0 - 1.0
        with torch.no_grad():
            val = float(fn(ta, tb).item())
        return round(max(0.0, val), 4)
    except Exception:
        return None


def compute_perceptual_distance(
    rgb_src: np.ndarray,
    rgb_out: np.ndarray,
    m_src: np.ndarray,
    m_out: np.ndarray,
) -> dict:
    """Compute foreground-masked 3-scale CIE Lab + gradient pyramid distance (and LPIPS if installed)."""
    a = np.clip(np.asarray(rgb_src, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(rgb_out, dtype=np.float32), 0.0, 1.0)
    m_eval = binary_dilate(np.asarray(m_src, dtype=bool) | np.asarray(m_out, dtype=bool), radius=3)
    if not m_eval.any():
        m_eval = np.ones(a.shape[:2], dtype=bool)

    weights = (0.50, 0.30, 0.20)
    cur_a, cur_b, cur_m = a, b, m_eval
    total_ms = 0.0

    for scale_idx, w in enumerate(weights):
        if scale_idx > 0:
            nh = max(8, cur_a.shape[0] // 2)
            nw = max(8, cur_a.shape[1] // 2)
            cur_a = cur_a[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
            cur_b = cur_b[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
            cur_m = cur_m[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2).any(axis=(1, 3))
            if not cur_m.any():
                cur_m = np.ones(cur_a.shape[:2], dtype=bool)

        lab_a = srgb_to_lab(cur_a)
        lab_b = srgb_to_lab(cur_b)
        d_lab_map = np.clip(np.linalg.norm(lab_a - lab_b, axis=-1) / 50.0, 0.0, 1.0)
        d_lab = float(d_lab_map[cur_m].mean())

        ya = 0.299 * cur_a[..., 0] + 0.587 * cur_a[..., 1] + 0.114 * cur_a[..., 2]
        yb = 0.299 * cur_b[..., 0] + 0.587 * cur_b[..., 1] + 0.114 * cur_b[..., 2]
        gxa, gya, maga = sobel_grad(ya)
        gxb, gyb, magb = sobel_grad(yb)
        d_grad_map = np.clip(np.abs(maga - magb) / (np.maximum(maga, 0.05) + 0.15), 0.0, 1.0)
        d_grad = float(d_grad_map[cur_m].mean())

        strong = cur_m & (maga > 0.04)
        if strong.any():
            denom = np.maximum(maga[strong] * magb[strong], 1e-6)
            cos_sim = np.clip((gxa[strong] * gxb[strong] + gya[strong] * gyb[strong]) / denom, -1.0, 1.0)
            d_dir = float((0.5 * (1.0 - cos_sim)).mean())
        else:
            d_dir = d_grad

        total_ms += w * (0.40 * d_lab + 0.35 * d_grad + 0.25 * d_dir)

    ms_dist = round(float(total_ms), 4)
    lpips_val = _try_lpips_alex(a, b, m_eval)
    if lpips_val is not None:
        return {
            "distance": lpips_val,
            "backend": "lpips_alex",
            "ms_lab_grad_distance": ms_dist,
            "lpips_distance": lpips_val,
        }
    return {
        "distance": ms_dist,
        "backend": "ms_lab_grad_pyramid",
        "ms_lab_grad_distance": ms_dist,
        "lpips_distance": None,
    }


def compute_closeup_feature_retention(
    rgb_src: np.ndarray,
    rgb_out: np.ndarray,
    m_src: np.ndarray,
    m_out: np.ndarray,
) -> dict:
    """Detect whether high-contrast interior facial/detail features survived into the low-poly render."""
    a = np.clip(np.asarray(rgb_src, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(rgb_out, dtype=np.float32), 0.0, 1.0)
    ms = np.asarray(m_src, dtype=bool)
    mo = np.asarray(m_out, dtype=bool)
    h, w = ms.shape

    m_inner = binary_erode(ms, radius=4)
    if int(m_inner.sum()) < 100:
        m_inner = ms
    if int(m_inner.sum()) < 16:
        return {
            "has_salient_features": False,
            "feature_recall": 1.0,
            "feature_energy_ratio": 1.0,
            "gradient_corr": 1.0,
            "salient_px": 0,
            "missing_salient_px": 0,
            "missing_salient_blobs": [],
        }

    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    k_dog = gaussian_kernel_1d(7, 2.0)

    _, _, mag_a = sobel_grad(ya)
    _, _, mag_b = sobel_grad(yb)
    dog_a = np.abs(ya - convolve_separable_2d(ya, k_dog))
    dog_b = np.abs(yb - convolve_separable_2d(yb, k_dog))

    e_src = 0.65 * mag_a + 0.35 * dog_a
    e_out = (0.65 * mag_b + 0.35 * dog_b) * mo.astype(np.float32)

    e_inner = e_src[m_inner]
    thr = max(0.06, float(np.percentile(e_inner, 80)))
    f_src = m_inner & (e_src >= thr)
    salient_px = int(f_src.sum())
    has_salient = bool(salient_px >= 30 and float(np.percentile(e_inner, 98)) >= 0.08)

    if not has_salient:
        return {
            "has_salient_features": False,
            "feature_recall": 1.0,
            "feature_energy_ratio": 1.0,
            "gradient_corr": 1.0,
            "salient_px": salient_px,
            "missing_salient_px": 0,
            "missing_salient_blobs": [],
        }

    f_out_match = binary_dilate(e_out >= (0.55 * thr), radius=3)
    matched = f_src & f_out_match
    feature_recall = float(matched.sum()) / float(max(1, salient_px))

    f_src_dil = binary_dilate(f_src, radius=2)
    src_e_mean = float(e_src[f_src_dil].mean()) if f_src_dil.any() else 0.0
    out_e_mean = float(e_out[f_src_dil].mean()) if f_src_dil.any() else 0.0
    energy_ratio = float(np.clip(out_e_mean / max(1e-6, src_e_mean), 0.0, 2.0))

    ea = e_src[m_inner]
    eb = e_out[m_inner]
    va = ea - ea.mean()
    vb = eb - eb.mean()
    denom = float(np.sqrt(np.sum(va * va) * np.sum(vb * vb)))
    grad_corr = float(np.sum(va * vb) / denom) if denom > 1e-8 else 0.0

    missing_f = f_src & ~f_out_match
    missing_px = int(missing_f.sum())
    comps = connected_components_2d(missing_f)
    missing_blobs = []
    for c in comps[:4]:
        if c["px"] < 12:
            continue
        cy, cx = c["centroid"]
        missing_blobs.append(
            {
                "px": c["px"],
                "frac_of_salient": round(float(c["px"]) / float(max(1, salient_px)), 4),
                "region": region_label_2d(cy, cx, h, w),
                "centroid": c["centroid"],
            }
        )

    return {
        "has_salient_features": True,
        "feature_recall": round(feature_recall, 4),
        "feature_energy_ratio": round(energy_ratio, 4),
        "gradient_corr": round(grad_corr, 4),
        "salient_px": salient_px,
        "missing_salient_px": missing_px,
        "missing_salient_blobs": missing_blobs,
    }


def cluster_3d_outlier_points(
    pts: np.ndarray,
    dists: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    diag: float,
    dist_thresh_ratio: float = 0.025,
    cell_ratio: float = 0.030,
) -> list[dict]:
    """Group coherent 3D surface deviation outliers into spatial clusters."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    dists_arr = np.asarray(dists, dtype=np.float64)
    if len(pts_arr) == 0 or len(dists_arr) != len(pts_arr) or diag <= 1e-8:
        return []

    thresh_m = dist_thresh_ratio * float(diag)
    idx = np.where(dists_arr > thresh_m)[0]
    if len(idx) == 0:
        return []

    cell = max(cell_ratio * float(diag), 1e-4)
    bmin_arr = np.asarray(bmin, dtype=np.float64)
    out_pts = pts_arr[idx]
    out_d = dists_arr[idx]
    qcoords = np.floor((out_pts - bmin_arr) / cell).astype(np.int64)

    voxel_to_pts: dict[tuple[int, int, int], list[int]] = {}
    for k, qc in enumerate(qcoords):
        key = (int(qc[0]), int(qc[1]), int(qc[2]))
        voxel_to_pts.setdefault(key, []).append(k)

    neighbors_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    visited_cells: set[tuple[int, int, int]] = set()
    clusters: list[dict] = []
    total_pts = max(1, len(pts_arr))

    for seed in voxel_to_pts:
        if seed in visited_cells:
            continue
        visited_cells.add(seed)
        q: deque[tuple[int, int, int]] = deque([seed])
        member_indices: list[int] = []
        while q:
            cx, cy, cz = q.popleft()
            member_indices.extend(voxel_to_pts[(cx, cy, cz)])
            for dx, dy, dz in neighbors_26:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in voxel_to_pts and nb not in visited_cells:
                    visited_cells.add(nb)
                    q.append(nb)

        cnt = len(member_indices)
        pt_frac = float(cnt) / float(total_pts)
        c_pts = out_pts[member_indices]
        c_d = out_d[member_indices]
        span_ratio = float(np.linalg.norm(c_pts.max(axis=0) - c_pts.min(axis=0))) / float(diag)
        mean_d_ratio = float(c_d.mean()) / float(diag)
        max_d_ratio = float(c_d.max()) / float(diag)

        keep = (pt_frac >= 0.005 and max_d_ratio >= 0.035) or (
            span_ratio >= 0.08 and mean_d_ratio >= 0.030 and pt_frac >= 0.003
        )
        if not keep:
            continue

        centroid = c_pts.mean(axis=0)
        clusters.append(
            {
                "point_count": cnt,
                "point_frac": round(pt_frac, 5),
                "span_ratio": round(span_ratio, 4),
                "mean_dist_ratio": round(mean_d_ratio, 4),
                "max_dist_ratio": round(max_d_ratio, 4),
                "centroid": [round(float(x), 4) for x in centroid],
                "region": region_label_3d(centroid, bmin, bmax),
            }
        )

    clusters.sort(key=lambda c: c["point_frac"], reverse=True)
    return clusters


def compute_honest_score(summary_metrics: dict, failed_gates: list[str]) -> float:
    """Compute a continuous honest 0.0..100.0 score directly from measured quality metrics."""
    def _clamp01(x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    mean_iou = float(summary_metrics.get("mean_iou", 0.0))
    mean_ssim = float(summary_metrics.get("mean_ssim", 0.0))
    mean_dist = float(summary_metrics.get("mean_perceptual_dist", 1.0))
    feat_recall = float(summary_metrics.get("closeup_feature_recall", 0.0))
    p95_src_out = float(summary_metrics.get("p95_src_to_out_ratio", 0.05))
    n_lost_3d = int(summary_metrics.get("lost_3d_cluster_count", 0))
    n_miss_sil = int(summary_metrics.get("missing_sil_blob_count", 0))
    tech_frac = _clamp01(summary_metrics.get("tech_fraction", 0.0))

    s_sil = 30.0 * _clamp01(mean_iou)
    s_vis = 30.0 * _clamp01(0.65 * mean_ssim + 0.35 * max(0.0, 1.0 - 2.0 * mean_dist))
    s_feat_raw = 25.0 * _clamp01(0.50 * feat_recall + 0.50 * max(0.0, 1.0 - p95_src_out / 0.04))
    s_feat = max(0.0, s_feat_raw - 8.0 * n_lost_3d - 6.0 * n_miss_sil)
    s_tech = 15.0 * tech_frac

    raw = max(0.0, min(100.0, s_sil + s_vis + s_feat + s_tech))
    if raw >= 99.5 and (mean_iou < 0.995 or mean_ssim < 0.995):
        raw = 99.4
    if failed_gates and raw >= 95.0:
        raw = min(raw, 89.9)
    return round(raw, 1)


# ---------------------------------------------------------------------------
# Pure-NumPy Bitmap Font & Side-by-Side Comparison Sheet Compositor
# ---------------------------------------------------------------------------

FONT_5X7: dict[str, list[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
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
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "<": ["00010", "00100", "01000", "10000", "01000", "00100", "00010"],
    ">": ["01000", "00100", "00010", "00001", "00010", "00100", "01000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
    "?": ["01110", "10001", "00001", "00110", "00100", "00000", "00100"],
    ",": ["00000", "00000", "00000", "00000", "00000", "00100", "01000"],
    "[": ["01110", "01000", "01000", "01000", "01000", "01000", "01110"],
    "]": ["01110", "00010", "00010", "00010", "00010", "00010", "01110"],
    "'": ["00100", "00100", "01000", "00000", "00000", "00000", "00000"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
}


def draw_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: int = 2,
    color: tuple[float, float, float] = (0.95, 0.96, 0.98),
    bg: tuple[float, float, float] | None = None,
) -> None:
    """Draw bitmap text on a top-down (H, W, C) canvas starting at top-left (x, y)."""
    h, w = canvas.shape[:2]
    s_txt = str(text).upper()
    pad = max(2, scale)
    if bg is not None:
        bx0 = max(0, x - pad)
        by0 = max(0, y - pad)
        bx1 = min(w, x + len(s_txt) * 6 * scale + pad)
        by1 = min(h, y + 7 * scale + pad)
        if by1 > by0 and bx1 > bx0:
            canvas[by0:by1, bx0:bx1, :3] = bg

    cx = int(x)
    cy = int(y)
    col_arr = np.asarray(color, dtype=np.float32)
    for ch in s_txt:
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for gr, row_bits in enumerate(glyph):
            py0 = cy + gr * scale
            py1 = py0 + scale
            if py1 <= 0 or py0 >= h:
                continue
            for gc, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                px0 = cx + gc * scale
                px1 = px0 + scale
                if px1 <= 0 or px0 >= w:
                    continue
                canvas[max(0, py0) : min(h, py1), max(0, px0) : min(w, px1), :3] = col_arr
        cx += 6 * scale


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for top-down (H, W, C) arrays."""
    arr = np.asarray(img, dtype=np.float32)
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return arr.copy()
    if in_h <= 1 or in_w <= 1:
        return np.broadcast_to(arr[:1, :1], (out_h, out_w, arr.shape[2])).copy()

    ys = np.linspace(0.0, float(in_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, float(in_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    tl = arr[y0[:, None], x0[None, :]]
    tr = arr[y0[:, None], x1[None, :]]
    bl = arr[y1[:, None], x0[None, :]]
    br = arr[y1[:, None], x1[None, :]]

    top = tl * (1.0 - wx) + tr * wx
    bot = bl * (1.0 - wx) + br * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0).astype(np.float32)


def _draw_box(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fill: tuple[float, float, float] | None = None,
    border: tuple[float, float, float] | None = None,
    bw: int = 2,
) -> None:
    if fill is not None:
        canvas[y0:y1, x0:x1, :3] = fill
    if border is not None:
        canvas[y0 : y0 + bw, x0:x1, :3] = border
        canvas[y1 - bw : y1, x0:x1, :3] = border
        canvas[y0:y1, x0 : x0 + bw, :3] = border
        canvas[y0:y1, x1 - bw : x1, :3] = border


def compose_comparison_sheet(views: dict, report: dict) -> np.ndarray:
    """Compose a 2048x1380 top-down float32 RGBA side-by-side QA comparison sheet.

    `views` maps view keys ("front", "side", "back", "closeup") to dicts containing
    top-down RGB arrays `"src_rgb"` and `"out_rgb"` plus per-view `"metrics"`.
    """
    W, H = 2048, 1380
    canvas = np.full((H, W, 4), [0.06, 0.07, 0.09, 1.0], dtype=np.float32)

    verdict = str(report.get("verdict", "FAILED"))
    passed = verdict == "PASSED"
    score = float(report.get("score", 0.0))

    # Top verdict banner (y=0..104)
    banner_col = (0.10, 0.55, 0.28) if passed else (0.76, 0.16, 0.16)
    canvas[0:104, :, :3] = banner_col
    draw_text(
        canvas,
        f"FORGE3D HONEST QA | {verdict} ({score:.1f}/100)",
        28,
        20,
        scale=3,
        color=(1.0, 1.0, 1.0),
    )

    m = report.get("metrics", {})
    sub = (
        f"ASSET: {report.get('name', '?')} | PROFILE: {report.get('profile', '?')} | "
        f"TRIS: {m.get('source_tris', '?')} -> {m.get('lod0_tris', '?')} "
        f"({float(report.get('quad_ratio', 0.0)) * 100.0:.1f}% QUADS) | "
        f"BONES: {m.get('bone_count', 0)}"
    )
    draw_text(canvas, sub[:145], 28, 66, scale=2, color=(0.94, 0.96, 0.98))

    # 4-Column x 2-Row Turntable Grid
    view_order = [
        ("front", "FRONT"),
        ("side", "SIDE"),
        ("back", "BACK"),
        ("closeup", "CLOSE-UP"),
    ]
    tw, th = 488, 450
    gap = 16
    x_margin = 24
    y_row1 = 120
    y_row2 = 584
    y_strip = 1044

    for col_idx, (vkey, vtitle) in enumerate(view_order):
        x0 = x_margin + col_idx * (tw + gap)
        x1 = x0 + tw
        vdata = views.get(vkey, {})
        src_rgb = vdata.get("src_rgb")
        out_rgb = vdata.get("out_rgb")
        vm = vdata.get("metrics", {})

        # Row 1: Source High
        _draw_box(canvas, x0, y_row1, x1, y_row1 + th, fill=(0.12, 0.13, 0.16), border=(0.24, 0.27, 0.34), bw=2)
        if src_rgb is not None:
            tile_s = resize_bilinear(src_rgb, th - 4, tw - 4)
            canvas[y_row1 + 2 : y_row1 + th - 2, x0 + 2 : x1 - 2, :3] = tile_s
        draw_text(canvas, f"SRC {vtitle}", x0 + 10, y_row1 + 10, scale=2, color=(0.98, 0.98, 0.99), bg=(0.08, 0.10, 0.13))

        # Row 2: Output Low-Poly Normal-Lit
        _draw_box(canvas, x0, y_row2, x1, y_row2 + th, fill=(0.12, 0.13, 0.16), border=(0.24, 0.27, 0.34), bw=2)
        if out_rgb is not None:
            tile_o = resize_bilinear(out_rgb, th - 4, tw - 4)
            canvas[y_row2 + 2 : y_row2 + th - 2, x0 + 2 : x1 - 2, :3] = tile_o
        draw_text(canvas, f"OUT {vtitle}", x0 + 10, y_row2 + 10, scale=2, color=(0.98, 0.98, 0.99), bg=(0.08, 0.10, 0.13))

        # Metric Strip
        viou = float(vm.get("iou", 0.0))
        vssim = float(vm.get("ssim_rgb", 0.0))
        vdist = float(vm.get("perceptual_dist", 1.0))
        if viou >= 0.85 and vssim >= 0.75 and vdist <= 0.25:
            scol = (0.12, 0.62, 0.32)
        elif viou >= 0.78 and vssim >= 0.68 and vdist <= 0.32:
            scol = (0.78, 0.52, 0.12)
        else:
            scol = (0.78, 0.18, 0.18)

        _draw_box(canvas, x0, y_strip, x1, y_strip + 36, fill=(0.10, 0.12, 0.16), border=scol, bw=2)
        canvas[y_strip + 2 : y_strip + 34, x0 + 2 : x0 + 10, :3] = scol
        strip_txt = f"IOU:{viou:.3f}  SSIM:{vssim:.3f}  DIST:{vdist:.3f}"
        draw_text(canvas, strip_txt, x0 + 18, y_strip + 11, scale=2, color=(0.94, 0.96, 0.99))

    # Bottom Panel (y=1094..1364)
    y_bot0, y_bot1 = 1094, 1364
    _draw_box(canvas, 24, y_bot0, 1016, y_bot1, fill=(0.09, 0.10, 0.13), border=(0.24, 0.27, 0.34), bw=2)
    draw_text(canvas, "MEASURED METRICS SUMMARY", 40, y_bot0 + 12, scale=2, color=(0.58, 0.82, 1.0))

    metric_lines = [
        f"SILHOUETTE IOU : MEAN={m.get('mean_iou', 0.0):.3f} | MIN={m.get('min_iou', 0.0):.3f} | CLOSEUP={m.get('closeup_iou', 0.0):.3f}",
        f"NORMAL-LIT SSIM: MEAN={m.get('mean_ssim', 0.0):.3f} | CLOSEUP={m.get('closeup_ssim', 0.0):.3f}",
        f"PERCEPTUAL DIST: MEAN={m.get('mean_perceptual_dist', 0.0):.3f} ({m.get('perceptual_backend', '?')})",
        f"CLOSEUP DETAIL : RECALL={m.get('closeup_feature_recall', 0.0):.3f} | ENERGY={m.get('closeup_feature_energy_ratio', 0.0):.3f}",
        f"3D SURFACE DRIFT: P95(S->O)={m.get('p95_src_to_out_ratio', 0.0)*100:.2f}% | P95(O->S)={m.get('p95_out_to_src_ratio', 0.0)*100:.2f}%",
        f"3D FEATURE LOSS: LOST={m.get('lost_3d_cluster_count', 0)} | FUSED={m.get('fused_3d_cluster_count', 0)} | SIL BLOBS={m.get('missing_sil_blob_count', 0)}",
        f"MESH / UV      : NM={m.get('non_manifold_edges', '?')} | UV_COV={m.get('uv_coverage', 0.0):.2f} | UV_OVL={m.get('uv_overlap', 0.0):.3f}",
        f"BAKE / RIG     : NRM_B={m.get('normal_blue_mean', 0.0):.2f} | MAX_W={m.get('max_weights_per_vert', 0)} | UNWEIGHTED={m.get('unweighted_verts', 0)}",
    ]
    for idx, line in enumerate(metric_lines):
        draw_text(canvas, line[:79], 40, y_bot0 + 44 + idx * 26, scale=2, color=(0.88, 0.91, 0.95))

    _draw_box(canvas, 1032, y_bot0, 2024, y_bot1, fill=(0.09, 0.10, 0.13), border=(0.24, 0.27, 0.34), bw=2)
    draw_text(canvas, "FAILURES & WARNINGS (PLAIN REPORT)", 1048, y_bot0 + 12, scale=2, color=(1.0, 0.78, 0.45))

    failures = list(report.get("failures", []))
    warnings = list(report.get("warnings", []))
    notes: list[tuple[str, tuple[float, float, float]]] = []
    for f_msg in failures:
        notes.append((f"[FAIL] {f_msg}", (1.0, 0.56, 0.56)))
    for w_msg in warnings:
        notes.append((f"[WARN] {w_msg}", (1.0, 0.80, 0.42)))

    if not notes:
        draw_text(
            canvas,
            "NO HARD FAILURES. INSPECT METRICS & RENDERS ABOVE.",
            1048,
            y_bot0 + 52,
            scale=2,
            color=(0.45, 0.90, 0.58),
        )
    else:
        wrapped: list[tuple[str, tuple[float, float, float]]] = []
        for msg, col in notes:
            if len(msg) <= 76:
                wrapped.append((msg, col))
            else:
                split_at = msg.rfind(" ", 40, 77)
                if split_at <= 0:
                    split_at = 76
                wrapped.append((msg[:split_at], col))
                rest = msg[split_at:].lstrip()
                if rest:
                    wrapped.append((("  " + rest)[:76], col))
        for idx, (msg, col) in enumerate(wrapped[:8]):
            draw_text(canvas, msg, 1048, y_bot0 + 44 + idx * 26, scale=2, color=col)

    return canvas
