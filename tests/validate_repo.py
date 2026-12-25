"""Zero-dependency CI validation suite for Forge3D Mobile 3D Pipeline."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = [
    (re.compile(r"C:\\\\?Users\\\\?" + r"PC\\b", re.IGNORECASE), "hardcoded personal user profile path"),
    (re.compile(r"\bghp_" + r"[A-Za-z0-9]{20,}"), "GitHub personal access token"),
    (re.compile(r"herpy" + r"berpy", re.IGNORECASE), "personal account string"),
]

REQUIRED_PROFILES = ("hero", "npc", "clothes", "creature", "prop", "vehicle", "weapon")

REQUIRED_CS = (
    "unity_package/Editor/Forge3DMobileImporter.cs",
    "unity_package/Runtime/FaceExpressionSwapper.cs",
    "unity_package/Runtime/ModularEquipmentAttacher.cs",
)

REQUIRED_DOCS = (
    "README.md",
    "LICENSE",
    "requirements.txt",
    "docs/PROFILES_AND_CLI.md",
    "docs/QUAD_PROPS_AND_STYLIZED_MOBILE_GUIDE.md",
    "docs/SOTA_RESEARCH.md",
    "docs/WORKFLOW_AND_INPUT_RULES.md",
    "docs/INTERVIEW_PREP.md",
    "docs/examples/phase3_benchmarks.json",
)

REQUIRED_MEDIA: tuple[str, ...] = (
    "docs/examples/forge3d_before_after.gif",
    "docs/examples/phase3_5models_grid.png",
)


def check_python_syntax() -> list[str]:
    errors: list[str] = []
    root_scripts = [ROOT / name for name in ("forge3d.py", "forge3d_image.py", "forge3d_cutout.py", "forge3d_mobile.py", "forge3d_vessel.py", "forge3d_finishes.py", "demo.py") if (ROOT / name).is_file()]
    py_files = sorted(
        root_scripts
        + list((ROOT / "scripts").glob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
        + list((ROOT / "comfyui_forge3d").glob("*.py"))
    )
    if not py_files:
        return ["No Python scripts found under scripts/"]
    for p in py_files:
        try:
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=str(p))
        except Exception as exc:
            errors.append(f"Syntax error in {p.relative_to(ROOT)}: {exc}")
    print(f"[PASS] Python AST syntax check ({len(py_files)} files)")
    return errors


def check_budgets_json() -> list[str]:
    errors: list[str] = []
    bp = ROOT / "config" / "budgets.json"
    if not bp.is_file():
        return ["Missing config/budgets.json"]
    try:
        cfg = json.loads(bp.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON in config/budgets.json: {exc}"]

    profiles = cfg.get("profiles", {})
    for pname in REQUIRED_PROFILES:
        prof = profiles.get(pname)
        if not isinstance(prof, dict):
            errors.append(f"Missing budget profile: {pname}")
            continue
        l0 = int(prof.get("lod0_max_tris", 0))
        l1 = int(prof.get("lod1_max_tris", 0))
        l2 = int(prof.get("lod2_max_tris", 0))
        if not (0 < l2 < l1 < l0):
            errors.append(f"Non-monotonic LOD budgets in {pname}: LOD0={l0}, LOD1={l1}, LOD2={l2}")

    qa = cfg.get("qa", {})
    for key in ("non_manifold_max", "max_weights", "max_edge_stretch", "uv_cov", "ray_miss"):
        if key not in qa:
            errors.append(f"Missing QA threshold key in budgets.json: {key}")

    if not errors:
        print(f"[PASS] budgets.json schema check ({len(profiles)} profiles)")
    return errors


def check_unity_and_shader() -> list[str]:
    errors: list[str] = []
    for rel in REQUIRED_CS:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size < 100:
            errors.append(f"Missing or empty C# file: {rel}")

    shader_p = ROOT / "unity_package" / "Shaders" / "Forge3D_StylizedMobile.shader"
    if not shader_p.is_file():
        errors.append("Missing unity_package/Shaders/Forge3D_StylizedMobile.shader")
    else:
        stext = shader_p.read_text(encoding="utf-8")
        for token in (
            'Shader "Forge3D/StylizedMobile"',
            "CBUFFER_START(UnityPerMaterial)",
            "#pragma multi_compile_instancing",
            '"LightMode" = "UniversalForward"',
            '"LightMode" = "ShadowCaster"',
            '"LightMode" = "DepthOnly"',
        ):
            if token not in stext:
                errors.append(f"Shader missing required token: {token}")

    if not errors:
        print("[PASS] Unity 6 C# scripts & StylizedMobile URP HLSL shader check")
    return errors


def check_docs_media_and_hygiene() -> list[str]:
    errors: list[str] = []
    for rel in REQUIRED_DOCS + REQUIRED_MEDIA:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing required portfolio file: {rel}")

    scan_exts = {".py", ".ps1", ".cs", ".shader", ".json", ".md", ".yml", ".yaml"}
    skip_dirs = {".git", ".venv_rigger", "tools", "out", "unity_test_project", "__pycache__"}
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            fp = Path(dirpath) / fn
            if fp.suffix.lower() not in scan_exts:
                continue
            scanned += 1
            text = fp.read_text(encoding="utf-8", errors="replace")
            for pat, desc in FORBIDDEN_PATTERNS:
                if pat.search(text):
                    errors.append(f"Hygiene failure ({desc}) in {fp.relative_to(ROOT)}")

    if not errors:
        print(f"[PASS] Docs, curated media, & hygiene scan ({scanned} text files)")
    return errors


def check_honest_qa_metrics() -> list[str]:
    errors: list[str] = []
    try:
        import numpy as np
        sys.path.insert(0, str(ROOT / "scripts"))
        from honest_qa_metrics import (
            compute_closeup_feature_retention,
            compute_foreground_ssim,
            compute_honest_score,
            compute_perceptual_distance,
            compute_silhouette_metrics,
        )
    except Exception as exc:
        return [f"Failed to import honest_qa_metrics: {exc}"]

    # Synthetic 160x160 circular face render with high-contrast eyes and mouth
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w]
    face_mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 52 ** 2
    alpha_src = face_mask.astype(np.float32)
    rgb_src = np.full((h, w, 3), 0.14, dtype=np.float32)
    rgb_src[face_mask] = [0.78, 0.56, 0.42]
    # Add high-contrast eyes and mouth inside eroded region
    rgb_src[62:70, 58:68] = [0.06, 0.05, 0.05]
    rgb_src[62:70, 92:102] = [0.06, 0.05, 0.05]
    rgb_src[96:104, 66:94] = [0.18, 0.04, 0.04]

    sil_same = compute_silhouette_metrics(alpha_src, alpha_src)
    ssim_same = compute_foreground_ssim(rgb_src, rgb_src, face_mask, face_mask)
    pdist_same = compute_perceptual_distance(rgb_src, rgb_src, face_mask, face_mask)
    feat_same = compute_closeup_feature_retention(rgb_src, rgb_src, face_mask, face_mask)

    if sil_same["iou"] != 1.0 or ssim_same["ssim_rgb"] != 1.0 or pdist_same["distance"] != 0.0 or feat_same["feature_recall"] != 1.0:
        errors.append(
            f"Identical face check failed: iou={sil_same['iou']}, ssim={ssim_same['ssim_rgb']}, "
            f"dist={pdist_same['distance']}, feat={feat_same['feature_recall']}"
        )

    # Erase eyes and mouth -> feature_recall must drop sharply (< 0.35)
    rgb_erased = np.full((h, w, 3), 0.14, dtype=np.float32)
    rgb_erased[face_mask] = [0.78, 0.56, 0.42]
    feat_lost = compute_closeup_feature_retention(rgb_src, rgb_erased, face_mask, face_mask)
    if feat_lost["feature_recall"] >= 0.35:
        errors.append(f"Erased eyes/mouth not caught: feature_recall={feat_lost['feature_recall']}")

    # Remove a ~3.5% protruding limb/accessory blob from output silhouette
    alpha_limb = alpha_src.copy()
    alpha_src_with_acc = alpha_src.copy()
    acc_blob = ((xx - 138) ** 2 + (yy - 80) ** 2) <= 10 ** 2
    alpha_src_with_acc[acc_blob] = 1.0
    sil_lost = compute_silhouette_metrics(alpha_src_with_acc, alpha_limb)
    if sil_lost["largest_missing_frac"] <= 0.02:
        errors.append(f"Missing limb/accessory blob not caught: largest_missing_frac={sil_lost['largest_missing_frac']}")

    # Realistic imperfect metrics must NOT yield fake 100/100
    degraded_score = compute_honest_score(
        {
            "mean_iou": 0.92,
            "mean_ssim": 0.84,
            "mean_perceptual_dist": 0.11,
            "closeup_feature_recall": 0.88,
            "p95_src_to_out_ratio": 0.012,
            "lost_3d_cluster_count": 0,
            "missing_sil_blob_count": 0,
            "tech_fraction": 1.0,
        },
        [],
    )
    if degraded_score >= 95.0:
        errors.append(f"Honest score inflated for degraded metrics: {degraded_score}")

    if not errors:
        print("[PASS] Honest QA synthetic metric sensitivity check (IoU/SSIM/feature loss/score)")
    return errors


def main() -> int:
    all_errors: list[str] = []
    all_errors.extend(check_python_syntax())
    all_errors.extend(check_budgets_json())
    all_errors.extend(check_unity_and_shader())
    all_errors.extend(check_docs_media_and_hygiene())
    all_errors.extend(check_honest_qa_metrics())

    if all_errors:
        print("\n[FAIL] Validation errors:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print("\nALL REPO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
