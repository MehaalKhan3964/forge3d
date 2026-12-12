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

REQUIRED_PROFILES = ("hero", "npc", "clothes", "creature", "prop")

REQUIRED_CS = (
    "unity_package/Editor/Forge3DMobileImporter.cs",
    "unity_package/Runtime/FaceExpressionSwapper.cs",
    "unity_package/Runtime/ModularEquipmentAttacher.cs",
)

REQUIRED_DOCS = (
    "README.md",
    "LICENSE",
    "docs/QUAD_PROPS_AND_STYLIZED_MOBILE_GUIDE.md",
    "docs/SOTA_RESEARCH.md",
    "docs/WORKFLOW_AND_INPUT_RULES.md",
    "docs/INTERVIEW_PREP.md",
)

REQUIRED_MEDIA = (
    "docs/media/env_diorama_with_chotu.png",
    "docs/media/env_showcase_sheet.png",
    "docs/media/chotu_before_after_lods.png",
    "docs/media/chotu_showcase_sheet.png",
    "docs/media/chotu_v3_vs_v2_comparison.png",
    "docs/media/chotu_v3_strict_judge.png",
    "docs/media/prop_chai_cart_stall_strict_judge.png",
)


def check_python_syntax() -> list[str]:
    errors: list[str] = []
    py_files = sorted(list((ROOT / "scripts").glob("*.py")) + list((ROOT / "tests").glob("*.py")))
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


def main() -> int:
    all_errors: list[str] = []
    all_errors.extend(check_python_syntax())
    all_errors.extend(check_budgets_json())
    all_errors.extend(check_unity_and_shader())
    all_errors.extend(check_docs_media_and_hygiene())

    if all_errors:
        print("\n[FAIL] Validation errors:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print("\nALL REPO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
