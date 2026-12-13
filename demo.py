"""Forge3D One-Command Demo — procedurally builds a high-poly prop and runs the full pipeline.

Usage:
    python demo.py
    python demo.py --tris 1200 --out out/demo
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import forge3d  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a self-contained end-to-end Forge3D demo.")
    ap.add_argument("--tris", type=int, default=1200, help="Target LOD0 triangle budget (default: 1200)")
    ap.add_argument("--out", default="out/demo", help="Output directory (default: out/demo)")
    ap.add_argument("--blender", default="", help="Explicit path to Blender executable")
    args = ap.parse_args(argv)

    blender_exe = forge3d.find_blender(args.blender)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_glb = out_dir / "demo_source.glb"
    result_dir = out_dir / "result"

    gen_script = ROOT / "scripts" / "generate_demo_asset.py"
    print(f"[Forge3D Demo] Generating procedural high-poly source GLB via {Path(blender_exe).name}...")
    proc = subprocess.run(
        [blender_exe, "-b", "--python-exit-code", "1", "-P", str(gen_script), "--", str(demo_glb)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not demo_glb.is_file():
        print("[Forge3D Demo] Failed to generate demo asset:", file=sys.stderr)
        for line in proc.stdout.splitlines()[-15:] + proc.stderr.splitlines()[-15:]:
            print(f"  {line}", file=sys.stderr)
        return proc.returncode or 1

    cli_args = [
        str(demo_glb),
        "--profile",
        "prop",
        "--tris",
        str(args.tris),
        "--name",
        "forge3d_demo",
        "--out",
        str(result_dir),
        "--preview",
    ]
    if args.blender:
        cli_args.extend(["--blender", args.blender])

    rc = forge3d.main(cli_args)
    if rc == 0:
        print(f"[Forge3D Demo] Exported bundle : {result_dir / 'export'}")
        print(f"[Forge3D Demo] QA comparison   : {result_dir / 'qa' / 'forge3d_demo_qa_comparison.png'}")
        print(f"[Forge3D Demo] Side-by-side PNG: {result_dir / 'preview_phase1.png'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
