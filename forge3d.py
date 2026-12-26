"""Forge3D Cross-Platform CLI — Generic AI 3D Mesh -> Game-Ready Low-Poly Pipeline.

Usage:
    forge3d input.glb --tris 2000 --profile hero
    python forge3d.py input.glb --tris 2000 --profile prop --out out/my_prop --preview
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import forge3d_image
from forge3d_mobile import estimate

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"
BUDGETS_PATH = ROOT / "config" / "budgets.json"

ALL_PROFILES = (
    "hero",
    "humanoid",
    "npc",
    "clothes",
    "creature",
    "animal",
    "prop",
    "vehicle",
    "weapon",
)


def find_blender(explicit: str = "") -> str:
    """Locate Blender executable across Windows, macOS, and Linux without hardcoded paths."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Specified Blender executable not found: {explicit}")

    env_b = os.environ.get("FORGE3D_BLENDER", "").strip()
    if env_b and Path(env_b).is_file():
        return env_b

    which_b = shutil.which("blender")
    if which_b and Path(which_b).is_file():
        return which_b

    sys_name = platform.system()
    candidates: list[str] = []
    if sys_name == "Windows":
        for root_env in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA"):
            base = os.environ.get(root_env)
            if base:
                candidates.extend(sorted(glob.glob(os.path.join(base, "Blender Foundation", "Blender*", "blender.exe")), reverse=True))
    elif sys_name == "Darwin":
        candidates.extend([
            "/Applications/Blender.app/Contents/MacOS/Blender",
            os.path.expanduser("~/Applications/Blender.app/Contents/MacOS/Blender"),
        ])
    else:
        candidates.extend([
            "/usr/bin/blender",
            "/usr/local/bin/blender",
            "/snap/bin/blender",
        ])

    for cand in candidates:
        if Path(cand).is_file():
            return cand

    raise FileNotFoundError(
        "Blender executable not found. Install Blender 4.2+/5.x, add it to PATH, or set FORGE3D_BLENDER."
    )


def resolve_profile_and_type(profile_arg: str, budgets_path: Path) -> tuple[str, str, dict]:
    """Map user --profile/--type into (asset_type, budget_profile, profile_dict)."""
    cfg = json.loads(budgets_path.read_text(encoding="utf-8"))
    type_map = cfg.get("type_to_profile", {})
    profiles = cfg.get("profiles", {})
    prof_name = type_map.get(profile_arg, profile_arg)
    if prof_name not in profiles:
        prof_name = "hero"
    return profile_arg, prof_name, profiles[prof_name]


def _tail_lines(path: Path, n: int = 20) -> list[str]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-n:]


def run_blender_stage(
    blender_exe: str,
    label: str,
    blend_file: Path | None,
    script_path: Path,
    script_args: list[str],
    log_file: Path,
    allow_reject_exit: bool = False,
    reject_sentinel: Path | None = None,
) -> int:
    """Invoke a Blender Python stage cleanly and stream short logs."""
    if reject_sentinel is not None and reject_sentinel.is_file():
        reject_sentinel.unlink()

    cmd = [blender_exe, "-b"]
    if blend_file is not None:
        cmd.append(str(blend_file))
    cmd.extend(["--python-exit-code", "1", "-P", str(script_path), "--", *script_args])

    t0 = time.perf_counter()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
        env = {**os.environ, "FORGE3D_HOST_PYTHON": sys.executable}
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
    dt = time.perf_counter() - t0

    if proc.returncode == 0:
        print(f"[Forge3D] OK       {label} ({dt:.1f}s)")
        return 0
    if allow_reject_exit and (proc.returncode == 2 or (reject_sentinel is not None and reject_sentinel.is_file())):
        print(f"[Forge3D] REJECTED {label} ({dt:.1f}s) — see {log_file}")
        return 2

    print(f"[Forge3D] FAIL     {label} (exit={proc.returncode}, {dt:.1f}s) — last 20 log lines:")
    for line in _tail_lines(log_file, 20):
        print(f"  {line}")
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="forge3d",
        epilog="Launch the GUI with python forge3d.py studio or run python forge3d.py multiview --help",
        description="Forge3D: Convert an image (TripoSR, SPAR3D or lathe) or 3D mesh into a game-ready low-poly asset.",
    )
    ap.add_argument("input_model", nargs="?", default="", help="Input mesh (.glb/.gltf/.fbx/.obj) or image (.png/.jpg/.webp)")
    ap.add_argument("--list-profiles", action="store_true", help="Print available asset profiles and budget defaults, then exit")
    ap.add_argument("--tris", type=int, default=0, help="Target LOD0 triangle count (0 = profile default)")
    ap.add_argument(
        "--profile",
        default=None,
        choices=list(ALL_PROFILES),
        help="Asset profile (default: prop for images, hero for meshes)",
    )
    ap.add_argument("--name", default="", help="Output asset name (default: input stem)")
    ap.add_argument("--out", default="", help="Output directory (default: ./out/<name>)")
    ap.add_argument("--format", dest="formats", default="fbx,glb", help="Comma-separated formats (fbx,glb,obj)")
    ap.add_argument("--device", choices=("default", "low"), default="default",
                    help="Experimental low-end triangle and bake defaults. Explicit --tris and --tex-size win.")
    ap.add_argument("--ref-rig", type=Path, help="Reference rig blend for humanoid or clothing weight transfer")
    ap.add_argument("--slot", choices=("auto", "top", "bottom", "shoes", "hands", "hair", "accessory"), default="auto")
    ap.add_argument("--preserve-trim-uvs", action="store_true", help="Reuse authored UVs and matching textures")
    ap.add_argument("--trim-dir", type=Path, help="Prepared material folder. Implies --preserve-trim-uvs")
    ap.add_argument("--glb-lods", action="store_true", help="Write additional standalone GLBs for lower LODs")
    ap.add_argument("--lods", type=int, choices=range(1, 5), default=3, help="Number of LODs to generate (1..4, default: 3)")
    ap.add_argument("--sharp-angle", type=float, default=38.0, help="Normal angle threshold (deg) for hard edges")
    ap.add_argument("--symmetry", default="auto", choices=["auto", "on", "off"], help="X-symmetry mirroring mode")
    ap.add_argument("--rig", default="auto", choices=["auto", "on", "off"], help="Auto-rig mode")
    ap.add_argument(
        "--remesher",
        default="auto",
        choices=["auto", "autoremesher", "quadriflow", "decimate"],
        help="Retopology backend",
    )
    ap.add_argument(
        "--style",
        default="auto",
        choices=["auto", "detailed", "faceted", "stylized_quad"],
        help="Baking/shading preset",
    )
    ap.add_argument("--height", type=float, default=-1.0, help="Normalize height in meters (-1 = profile default, 0 = native)")
    ap.add_argument("--pivot", default="bottom", choices=["bottom", "center"], help="Origin grounding mode")
    ap.add_argument("--facing", default="auto", choices=["auto", "-Y", "+Y", "+X", "-X"], help="Source forward axis override")
    ap.add_argument("--tex-size", type=int, default=0, help="Texture map resolution (0 = profile default)")
    ap.add_argument("--no-delight", action="store_true", help="Disable albedo directional delighting")
    ap.add_argument("--stylize-bake", action="store_true", help="Apply optional stylized crease/bilateral look-dev pass")
    ap.add_argument("--hard-flat", action="store_true", help="Use flat shading instead of weighted normals")
    ap.add_argument("--with-fingers", action="store_true", help="Add 6 Mecanim finger bones on humanoid rigs")
    ap.add_argument("--skip-qa", action="store_true", help="Skip Stage 5 Strict Judge QA gate before export")
    ap.add_argument("--force", action="store_true", help="Export even if Strict Judge QA rejects")
    ap.add_argument("--preview", action="store_true", help="Render before/after & texture preview PNG")
    ap.add_argument("--blender", default="", help="Explicit path to Blender executable")
    ap.add_argument("--finish", choices=("source", "celestial", "antique"),
                    help="Build a round prop with direct ring LODs and this material. Requires --backend lathe.")
    forge3d_image.add_options(ap)
    return ap


def print_profiles(budgets_path: Path = BUDGETS_PATH) -> int:
    """Print configured asset profiles and default budgets from config/budgets.json."""
    if not budgets_path.is_file():
        print(f"[Forge3D] ERROR: budgets.json not found: {budgets_path}", file=sys.stderr)
        return 1
    cfg = json.loads(budgets_path.read_text(encoding="utf-8"))
    type_map = cfg.get("type_to_profile", {})
    profiles = cfg.get("profiles", {})
    print("Forge3D Asset Profiles (config/budgets.json):")
    print(f"  {'Profile':<10} {'Target':<10} {'LOD0/LOD1/LOD2':<18} {'Tex':<6} {'Bones':<6} {'Height':<7}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 18} {'-' * 6} {'-' * 6} {'-' * 7}")
    for pname in ALL_PROFILES:
        mapped = type_map.get(pname, pname)
        p = profiles.get(mapped, {})
        lods = f"{p.get('lod0_max_tris', '?')}/{p.get('lod1_max_tris', '?')}/{p.get('lod2_max_tris', '?')}"
        tex = f"{p.get('texture_size', '?')}"
        bones = f"{p.get('max_bones', 0)}"
        ht = float(p.get("default_height_m", 0.0))
        ht_str = f"{ht:.2f}m" if ht > 0 else "native"
        print(f"  {pname:<10} {mapped:<10} {lods:<18} {tex:<6} {bones:<6} {ht_str:<7}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["studio"]:
        launcher = argparse.ArgumentParser(description="Open Forge3D Studio in a new Blender session.")
        launcher.add_argument("--blender", default="")
        opts = launcher.parse_args(argv[1:])
        env = dict(os.environ, FORGE3D_HOST_PYTHON=sys.executable)
        subprocess.Popen([find_blender(opts.blender), "--factory-startup",
                          "--python", str(SCRIPTS_DIR / "studio.py")], env=env)
        return 0
    if argv[:1] == ["multiview"]:
        from scripts.multiview import main as multiview_main
        return multiview_main(argv[1:])
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.list_profiles:
        return print_profiles(BUDGETS_PATH)
    if args.check_triposr:
        if args.input_model:
            ap.error("--check-triposr runs without an input file")
        try:
            forge3d_image.check_runtime(args)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"[Forge3D] ERROR: {exc}", file=sys.stderr)
            return 1
        return 0
    if not args.input_model:
        ap.error("the following arguments are required: input_model (or pass --list-profiles)")

    in_path = Path(args.input_model).expanduser().resolve()
    if not in_path.is_file():
        print(f"[Forge3D] ERROR: Input file not found: {in_path}", file=sys.stderr)
        return 1

    image_input = in_path.suffix.lower() in forge3d_image.IMAGE_TYPES
    args.profile = args.profile or ("prop" if image_input else "hero")
    if args.auto_mask and args.image_mask:
        ap.error("Choose either --auto-mask or --image-mask")
    if args.low_vram and args.backend != "spar3d":
        ap.error("--low-vram is specific to SPAR3D")
    if not image_input and (args.auto_mask or args.backend != "triposr"):
        ap.error("Choose an image input to use a reconstruction backend")
    if args.image_mask and not image_input:
        ap.error("--image-mask requires an image input")
    if image_input and (args.trim_dir or args.preserve_trim_uvs):
        ap.error("Generated UVs do not match external trim maps. Use --trim-dir on a separately UV-mapped mesh.")
    if args.tris < 0 or args.tex_size < 0:
        ap.error("--tris and --tex-size must be non-negative")
    if args.ref_rig:
        if args.rig == "off" or args.profile not in ("hero", "humanoid", "npc", "clothes"):
            ap.error("--ref-rig requires rigging and a humanoid or clothes profile")
        args.ref_rig = args.ref_rig.expanduser().resolve()
        if not args.ref_rig.is_file():
            ap.error(f"Missing reference rig: {args.ref_rig}")
    if args.slot != "auto" and (args.profile != "clothes" or args.rig == "off"):
        ap.error("--slot requires --profile clothes and rigging")
    if args.trim_dir:
        args.trim_dir = args.trim_dir.expanduser().resolve()
        if not any((args.trim_dir / name).is_file() for name in ("albedo.png", "trim_albedo.png", "char_albedo.png")):
            ap.error(f"Missing albedo map in {args.trim_dir}")
        args.preserve_trim_uvs = True
    if args.preserve_trim_uvs and args.tex_size:
        ap.error("Preserved maps keep their resolution. Resize before import or use the Tatami packer.")
    if args.glb_lods and "glb" not in [f.strip().lower() for f in args.formats.split(",")]:
        ap.error("--glb-lods requires glb in --format")
    blender_exe = find_blender(args.blender)
    if not BUDGETS_PATH.is_file():
        print(f"[Forge3D] ERROR: budgets.json not found: {BUDGETS_PATH}", file=sys.stderr)
        return 1

    asset_name = args.name.strip() or re.sub(r"[^A-Za-z0-9_\-]", "_", in_path.stem)
    out_dir = Path(args.out).expanduser().resolve() if args.out else (ROOT / "out" / asset_name)
    logs_dir = out_dir / "logs"
    tex_dir = out_dir / "textures"
    qa_dir = out_dir / "qa"
    export_dir = out_dir / "export"
    for d in (out_dir, logs_dir, tex_dir, qa_dir, export_dir):
        d.mkdir(parents=True, exist_ok=True)

    asset_type, budget_profile, prof_cfg = resolve_profile_and_type(args.profile, BUDGETS_PATH)
    if args.device != "default":
        preset = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))["devices"][args.device][budget_profile]
        args.tris = args.tris or preset["tris"]
        if not args.preserve_trim_uvs:
            args.tex_size = args.tex_size or preset["tex_size"]
        else:
            print("[Forge3D] Preserving supplied material resolution, including on low devices.")
    height = args.height
    if height < 0.0:
        height = float(prof_cfg.get("default_height_m", 0.0))

    stage1_blend = out_dir / "stage1_sanitized.blend"
    stage2_blend = out_dir / "stage2_retopo_lods.blend"
    stage3_blend = out_dir / "stage3_uv_baked.blend"
    stage4_blend = out_dir / "stage4_rigged.blend"
    stage1_json = out_dir / "stage1.json"
    stage2_json = out_dir / "stage2.json"
    stage3_json = out_dir / "stage3.json"
    stage4_json = out_dir / "stage4.json"
    qa_json = qa_dir / "qa_report.json"

    t_all = time.perf_counter()
    print(f"[Forge3D] Input: {in_path.name} | Profile: {args.profile} -> {budget_profile} | Tris target: {args.tris or prof_cfg['lod0_max_tris']}")

    if args.finish:
        if not image_input or args.backend != "lathe" or asset_type != "prop":
            ap.error("--finish requires a prop image with --backend lathe")
        from forge3d_vessel import build
        try:
            return build(args, in_path, asset_name, out_dir, height, blender_exe, run_blender_stage)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"[Forge3D] Vessel build failed: {exc}", file=sys.stderr)
            return 1

    source_report = None
    if image_input:
        try:
            in_path, source_report = forge3d_image.generate(args, in_path, out_dir, logs_dir / "stage00.log")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[Forge3D] Image generation failed: {exc}", file=sys.stderr)
            return 1

    # Stage 1 (+ Stage 2 geometric measurement & symmetry detection)
    s1_args = [
        str(in_path),
        str(stage1_blend),
        "--type",
        asset_type,
        "--height",
        f"{height}",
        "--pivot",
        args.pivot,
        "--facing",
        args.facing,
        "--report",
        str(stage1_json),
    ]
    rc = run_blender_stage(blender_exe, "Stage 1: Import & Measure", None, SCRIPTS_DIR / "01_sanitize_ai_mesh.py", s1_args, logs_dir / "stage01.log")
    if rc != 0:
        return rc

    # Stage 2: Feature-aware quad retopology, symmetry mirroring, sharp edges & LODs
    s2_args = [
        str(stage2_blend),
        "--type",
        asset_type,
        "--role",
        budget_profile,
        "--style",
        args.style,
        "--remesher",
        args.remesher,
        "--sharp-angle",
        f"{args.sharp_angle}",
        "--symmetry",
        args.symmetry,
        "--lods",
        str(args.lods),
        "--budgets",
        str(BUDGETS_PATH),
        "--report",
        str(stage2_json),
    ]
    if args.tris > 0:
        s2_args.extend(["--target-tris", str(args.tris)])
    if args.hard_flat:
        s2_args.append("--hard-flat")
    rc = run_blender_stage(blender_exe, "Stage 2: Quad Retopo & LODs", stage1_blend, SCRIPTS_DIR / "02_retopo_lods.py", s2_args, logs_dir / "stage02.log")
    if rc != 0:
        return rc

    # Stage 3: Detail-preserving bake (Albedo, Normal, AO, Curvature, ORM) + generic delighting
    s3_args = [
        str(stage3_blend),
        str(tex_dir),
        "--type",
        asset_type,
        "--role",
        budget_profile,
        "--style",
        args.style,
        "--sharp-angle",
        f"{args.sharp_angle}",
        "--budgets",
        str(BUDGETS_PATH),
        "--report",
        str(stage3_json),
    ]
    if args.device == "low" and asset_type == "prop" and not args.preserve_trim_uvs:
        s3_args.append("--share-lod-uvs")
    if args.preserve_trim_uvs:
        s3_args.append("--preserve-trim-uvs")
    if args.trim_dir:
        s3_args.extend(["--trim-dir", str(args.trim_dir)])
    if args.tex_size > 0:
        s3_args.extend(["--tex-size", str(args.tex_size)])
    if args.no_delight:
        s3_args.append("--no-delight")
    if args.stylize_bake:
        s3_args.append("--stylize-bake")
    rc = run_blender_stage(blender_exe, "Stage 3: Bake & Delight", stage2_blend, SCRIPTS_DIR / "03_uv_and_bake.py", s3_args, logs_dir / "stage03.log")
    if rc != 0:
        return rc

    # Stage 4: Auto-rigging (humanoid Mecanim / creature / prop collider / skip)
    rig_blend = stage3_blend
    if args.rig != "off":
        s4_args = [str(stage4_blend), "--budgets", str(BUDGETS_PATH), "--report", str(stage4_json)]
        if args.ref_rig:
            s4_args.extend(["--ref-rig", str(args.ref_rig)])
        if asset_type in ("humanoid", "hero", "npc"):
            rig_script = SCRIPTS_DIR / "04_rig_humanoid.py"
            s4_args.extend(["--profile", budget_profile])
            if args.with_fingers:
                s4_args.append("--with-fingers")
            rig_label = "Stage 4: Humanoid Auto-Rig"
        elif asset_type == "clothes":
            rig_script = SCRIPTS_DIR / "04e_rig_clothes.py"
            s4_args.extend(["--slot", args.slot])
            rig_label = "Stage 4: Clothes Rig"
        elif asset_type in ("creature", "animal"):
            rig_script = SCRIPTS_DIR / "04b_rig_creature.py"
            rig_label = "Stage 4: Creature Auto-Rig"
        else:
            rig_script = SCRIPTS_DIR / "04c_rig_prop.py"
            s4_args.extend(["--name", asset_name, "--static"])
            rig_label = "Stage 4: Static Prop & Collider"

        rc = run_blender_stage(blender_exe, rig_label, stage3_blend, rig_script, s4_args, logs_dir / "stage04.log")
        if rc != 0:
            return rc
        rig_blend = stage4_blend
    else:
        stage4_json.write_text(json.dumps({"stage": "04_skipped", "bone_count": 0}, indent=2), encoding="utf-8")

    # Honest Quality Checks (Stage 5)
    qa_arg_list: list[str] = []
    if not args.skip_qa:
        s5_args = [
            str(qa_dir),
            asset_name,
            "--type",
            asset_type,
            "--profile",
            budget_profile,
            "--style",
            args.style,
            "--budgets",
            str(BUDGETS_PATH),
            "--tex-dir",
            str(tex_dir),
            "--source-blend",
            str(stage1_blend),
        ]
        if args.preserve_trim_uvs:
            s5_args.append("--preserve-trim-uvs")
        if args.slot != "auto":
            s5_args.extend(["--slot", args.slot])
        if args.tris > 0:
            s5_args.extend(["--target-tris", str(args.tris)])
        qa_rc = run_blender_stage(
            blender_exe,
            "Stage 5: Honest Quality Checks",
            rig_blend,
            SCRIPTS_DIR / "05_strict_judge_qa.py",
            s5_args,
            logs_dir / "stage05.log",
            allow_reject_exit=True,
            reject_sentinel=qa_json,
        )
        qa_cmp_png = qa_dir / f"{asset_name}_qa_comparison.png"
        if qa_json.is_file():
            try:
                qrep = json.loads(qa_json.read_text(encoding="utf-8"))
                qm = qrep.get("metrics", {})
                qverdict = qrep.get("verdict", "FAILED")
                print(
                    f"[Forge3D] QA {qverdict} ({qrep.get('score', 0.0):.1f}/100) | "
                    f"IoU={qm.get('mean_iou', 0.0):.3f} | SSIM={qm.get('mean_ssim', 0.0):.3f} | "
                    f"Dist={qm.get('mean_perceptual_dist', 0.0):.3f} ({qm.get('perceptual_backend', '?')}) | "
                    f"FeatRec={qm.get('closeup_feature_recall', 0.0):.3f} | Lost3D={qm.get('lost_3d_cluster_count', 0)}"
                )
                for fmsg in qrep.get("failures", [])[:6]:
                    print(f"  [FAIL] {fmsg}")
                if qa_cmp_png.is_file():
                    print(f"[Forge3D] QA Comparison PNG: {qa_cmp_png}")
                if qa_rc != 0 and qverdict == "FAILED":
                    qa_rc = 2
            except Exception:
                pass

        if qa_rc != 0 and not args.force:
            print(
                f"[Forge3D] REFUSED export: Honest Quality Checks failed (exit={qa_rc}). "
                f"Inspect {qa_cmp_png} or pass --force to export anyway.",
                file=sys.stderr,
            )
            return qa_rc
        qa_arg_list = ["--qa-report", str(qa_json)]

    # Stage 6: Dual Export (Quad FBX/OBJ + Triangulated FBX/GLB + Textures)
    s6_args = [
        str(export_dir),
        asset_name,
        "--type",
        asset_type,
        "--style",
        args.style,
        "--tex-dir",
        str(tex_dir),
        "--format",
        args.formats,
        "--sharp-angle",
        f"{args.sharp_angle}",
        "--slot", args.slot,
        "--budgets", str(BUDGETS_PATH),
        "--device", args.device,
        *qa_arg_list,
    ]
    if source_report:
        s6_args.extend(["--source-report", str(source_report)])
    if args.glb_lods:
        s6_args.append("--glb-lods")
    if args.force:
        s6_args.append("--force")
    rc = run_blender_stage(blender_exe, "Stage 6: Dual Export (Quad + Tri)", rig_blend, SCRIPTS_DIR / "06_export_unity.py", s6_args, logs_dir / "stage06.log")
    if rc != 0:
        return rc

    report = estimate(export_dir)
    print(f"[Forge3D] All exported maps, ASTC estimate incl. mipmaps: {report['astc_all_maps_bytes']/1048576:.2f} MiB | mobile_report.json")

    for warning in report["warnings"]:
        print(f"[Forge3D] Mobile warning: {warning}")

    # Optional Side-by-Side Preview Render
    preview_png = out_dir / "preview_phase1.png"
    if args.preview:
        prev_args = [
            "--source-blend",
            str(stage1_blend),
            "--output-blend",
            str(rig_blend),
            "--tex-dir",
            str(export_dir / "textures"),
            "--out-png",
            str(preview_png),
        ]
        rc = run_blender_stage(blender_exe, "Preview: Source vs Low-Poly + Maps", None, SCRIPTS_DIR / "render_preview.py", prev_args, logs_dir / "preview.log")
        if rc != 0:
            return rc

    # Print concise summary
    s1 = json.loads(stage1_json.read_text(encoding="utf-8"))
    s2 = json.loads(stage2_json.read_text(encoding="utf-8"))
    man = json.loads((export_dir / "asset_manifest.json").read_text(encoding="utf-8"))
    total_s = time.perf_counter() - t_all
    sym = s1.get("symmetry", {})
    print(
        f"[Forge3D] DONE in {total_s:.1f}s | {s1['source_high_stats']['triangles']:,} -> "
        f"{man['lods']['tris']} tris | quad={man['quad_ratio']*100:.1f}% | "
        f"sym={sym.get('is_symmetric')} ({sym.get('symmetry_score', 0):.2f}) | "
        f"bones={man['rig']['bone_count']} | out={export_dir}"
    )
    if args.preview and preview_png.is_file():
        print(f"[Forge3D] Preview PNG: {preview_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
