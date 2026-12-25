"""Convert flat Comfy Tatami map exports to a UV-ready Forge3D material."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfyui_forge3d.packing import pack_material


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder with basecolor, normal, roughness, ao and optional metallic PNGs")
    parser.add_argument("output", type=Path, help="New or empty material directory")
    parser.add_argument("--size", type=int, choices=(128, 256, 512, 1024, 2048), default=256, help="Maximum edge in pixels")
    parser.add_argument("--normal-format", required=True, choices=("directx", "opengl"), help="Input convention, output is OpenGL +Y")
    args = parser.parse_args()
    try:
        pack_material(args.source, args.output, args.size, args.normal_format)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Material ready in {args.output}. Use --trim-dir with a matching UV-mapped mesh.")


if __name__ == "__main__":
    main()
