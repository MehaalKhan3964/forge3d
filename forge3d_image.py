"""Offline image-to-mesh stage. TripoSR runs in its own Python environment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageOps

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}


def add_options(parser):
    group = parser.add_argument_group("Local image-to-3D")
    group.add_argument("--backend", choices=("triposr", "spar3d", "lathe"), default="triposr",
                       help="Image reconstruction backend. Lathe revolves upright round objects on CPU.")
    group.add_argument("--auto-mask", action="store_true", help="Segment with a locally available IS-Net ONNX file")
    group.add_argument("--isnet-weights", type=Path, default=Path.home()/".u2net"/"isnet-general-use.onnx")
    group.add_argument("--spar3d-dir", type=Path, default=os.getenv("FORGE3D_SPAR3D_DIR"))
    group.add_argument("--spar3d-python", type=Path, default=os.getenv("FORGE3D_SPAR3D_PYTHON", sys.executable))
    group.add_argument("--spar3d-weights", type=Path, default=os.getenv("FORGE3D_SPAR3D_WEIGHTS"))
    group.add_argument("--low-vram", action="store_true", help="Enable SPAR3D's reduced memory mode")
    group.add_argument("--triposr-dir", type=Path, default=os.getenv("FORGE3D_TRIPOSR_DIR"),
                       help="Local TripoSR checkout containing run.py")
    group.add_argument("--triposr-python", type=Path, default=os.getenv("FORGE3D_TRIPOSR_PYTHON", sys.executable),
                       help="Python executable in the TripoSR environment")
    group.add_argument("--triposr-weights", type=Path, default=os.getenv("FORGE3D_TRIPOSR_WEIGHTS"),
                       help="Optional local directory with config.yaml and model.ckpt, otherwise use the HF cache")
    group.add_argument("--check-triposr", action="store_true", help="Check the local runtime without generating a mesh")
    group.add_argument("--image-mask", type=Path, help="White foreground on black, matching the oriented input size")
    group.add_argument("--inference-device", choices=("cuda:0", "cpu"), default="cuda:0")
    group.add_argument("--mc-resolution", type=int, choices=(128, 192, 256, 384, 512), default=256)
    group.add_argument("--chunk-size", type=int, default=8192, help="TripoSR rendering chunk size")
    group.add_argument("--source-tex-size", type=int, choices=(256, 512, 1024, 2048), default=1024,
                       help="Intermediate texture edge before the final mobile bake")


def _runtime(args):
    if not args.triposr_dir:
        raise ValueError("Set --triposr-dir or FORGE3D_TRIPOSR_DIR to a local TripoSR checkout.")
    repo = args.triposr_dir.expanduser().resolve()
    # Preserve venv symlinks. Resolving python3 can silently switch to the system environment.
    python = args.triposr_python.expanduser().absolute()
    for file in (repo / "run.py", python):
        if not file.is_file():
            raise ValueError(f"Missing TripoSR runtime file: {file}")
    weights = "stabilityai/TripoSR"
    if args.triposr_weights:
        root = args.triposr_weights.expanduser().resolve()
        for file in (root / "config.yaml", root / "model.ckpt"):
            if not file.is_file() or file.stat().st_size == 0:
                raise ValueError(f"Missing or empty TripoSR model file: {file}")
        weights = str(root)
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"}
    return python, repo, weights, env


# Executed by the selected environment, not by Blender or the Forge3D interpreter.
_PROBE = """
import sys
import torch, xatlas, moderngl, rembg, torchmcubes
from tsr.system import TSR
from tsr.bake_texture import bake_texture
from huggingface_hub import hf_hub_download
if sys.argv[1] == "stabilityai/TripoSR":
    for name in ("config.yaml", "model.ckpt"):
        hf_hub_download(sys.argv[1], name, local_files_only=True)
hf_hub_download("facebook/dino-vitb16", "config.json", local_files_only=True)
if sys.argv[2] != "cpu" and not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this interpreter. Check PyTorch or select --inference-device cpu.")
print("PyTorch", torch.__version__, "device", torch.cuda.get_device_name(0) if sys.argv[2] != "cpu" else "CPU")
"""


def check_runtime(args):
    python, repo, weights, env = _runtime(args)
    proc = subprocess.run([str(python), "-c", _PROBE, weights, args.inference_device],
                          cwd=repo, env=env, timeout=120)
    if proc.returncode:
        raise RuntimeError("TripoSR preflight failed. Check the interpreter, local model and cached DINO config.")
    print("[Forge3D] TripoSR imports and model paths available. Inference and OpenGL baking still require a trial run.")


def prepare_image(path, mask_path, prepared, auto_weights=None, preserve_alpha=False):
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGBA")
    mode = "alpha"
    if mask_path:
        with Image.open(mask_path.expanduser()) as opened:
            mask = ImageOps.exif_transpose(opened).convert("L")
        if mask.size != image.size:
            raise ValueError("--image-mask must match the oriented image dimensions")
        image.putalpha(mask)
        mode = "mask"
    elif auto_weights is not None:
        from forge3d_cutout import segment
        mask = segment(image, auto_weights.expanduser())
        mask.save(prepared.parent / "foreground.png")
        image.putalpha(mask)
        mode = "isnet"
    elif image.getchannel("A").getextrema() == (255, 255):
        mode = "opaque"
        print("[Forge3D] Opaque image: using the full frame. Use a cutout or --image-mask for cluttered backgrounds.")
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("Empty foreground. Check transparency or --image-mask.")
    if preserve_alpha:
        if mode == "opaque":
            raise ValueError("This backend needs an alpha cutout, --image-mask or --auto-mask.")
        image.save(prepared)
        return mode
    subject = image.crop(bounds)
    edge = round(1024 * 0.85)
    scale = edge / max(subject.size)
    subject = subject.resize(tuple(max(1, round(x * scale)) for x in subject.size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1024, 1024), (128, 128, 128))
    canvas.paste(subject, ((1024 - subject.width) // 2, (1024 - subject.height) // 2), subject.getchannel("A"))
    canvas.save(prepared)
    return mode


def bind_material(folder):
    """xatlas writes mesh.obj, while TripoSR saves the atlas separately."""
    mesh = folder / "mesh.obj"
    atlas = folder / "texture.png"
    if not mesh.is_file() or not atlas.is_file():
        raise ValueError("TripoSR must produce 0/mesh.obj and 0/texture.png with --bake-texture.")
    with Image.open(atlas) as im:
        if im.format != "PNG":
            raise ValueError("Invalid TripoSR texture format")
        im.load()
    counts = {"v": 0, "vt": 0, "f": 0}
    obj = folder / "source.obj"
    with mesh.open(encoding="utf-8") as src, obj.open("w", encoding="utf-8", newline="\n") as dst:
        dst.write("mtllib source.mtl\n")
        for line in src:
            parts = line.split()
            if not parts or parts[0] in ("mtllib", "usemtl"):
                continue
            key = parts[0]
            if key == "f":
                corners = [item.split("/") for item in parts[1:]]
                if len(corners) < 3 or any(len(c) < 2 or not c[1] for c in corners):
                    raise ValueError("TripoSR produced faces without UV coordinates.")
                if counts["f"] == 0:
                    dst.write("usemtl Forge3D_Source\n")
            if key in counts:
                counts[key] += 1
            dst.write(line)
    if not all(counts.values()):
        raise ValueError("TripoSR returned an empty or untextured mesh.")
    (folder / "source.mtl").write_text(
        "newmtl Forge3D_Source\nKd 1 1 1\nKs 0 0 0\nd 1\nmap_Kd texture.png\n", encoding="ascii")
    return obj


def generate(args, image, out, log):
    if args.backend == "triposr":
        python, repo, weights, env = _runtime(args)
    root = out / "image_source"
    root.mkdir(exist_ok=True)
    # Use a new run folder to prevent a failed process from reusing an older mesh.
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    prepared = run / "prepared.png"
    mode = prepare_image(image, args.image_mask, prepared,
                         args.isnet_weights if args.auto_mask else None, args.backend != "triposr")
    (run / "0").mkdir()  # Upstream only creates it when rembg is active.
    if args.backend == "lathe":
        from forge3d_cutout import lathe
        with Image.open(prepared) as cutout:
            settings = lathe(cutout, run / "0", args.source_tex_size)
        log.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        return record(run, bind_material(run / "0"), mode, {"backend": "lathe", **settings})
    if args.backend == "spar3d":
        return spar3d(args, run, log, mode)
    command = [str(python), str(repo / "run.py"), str(prepared), "--no-remove-bg",
               "--pretrained-model-name-or-path", weights, "--device", args.inference_device,
               "--chunk-size", str(args.chunk_size), "--mc-resolution", str(args.mc_resolution),
               "--model-save-format", "obj", "--bake-texture", "--texture-resolution", str(args.source_tex_size),
               "--output-dir", str(run)]
    print(f"[Forge3D] Stage 0: offline TripoSR, log {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.run(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if proc.returncode:
        raise RuntimeError(f"TripoSR exited with code {proc.returncode}. See {log} or run --check-triposr.")
    obj = bind_material(run / "0")
    metadata = {"backend": "TripoSR", "weights": "local" if args.triposr_weights else weights,
                "mc_resolution": args.mc_resolution, "chunk_size": args.chunk_size,
                "texture_size": args.source_tex_size, "requested_device": args.inference_device}
    return record(run, obj, mode, metadata)


def record(run, obj, mode, metadata):
    metadata["input_mode"] = mode
    metadata["prepared_sha256"] = hashlib.sha256((run / "prepared.png").read_bytes()).hexdigest()
    report = run / "generation.json"
    report.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Forge3D] Reusable textured source: {obj}")
    return obj, report


def spar3d(args, run, log, mode):
    import struct
    if not args.spar3d_dir or not args.spar3d_weights:
        raise ValueError("Set --spar3d-dir and --spar3d-weights to local directories.")
    repo = args.spar3d_dir.expanduser().resolve()
    weights = args.spar3d_weights.expanduser().resolve()
    python = args.spar3d_python.expanduser().absolute()
    for file in (repo / "spar3d" / "system.py", weights / "config.yaml", weights / "model.safetensors", python):
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing SPAR3D runtime file: {file}")
    dest = run / "0" / "mesh.glb"
    worker = Path(__file__).resolve().parent / "scripts" / "spar3d_worker.py"
    command = [str(python), str(worker), str(repo), str(weights), str(run / "prepared.png"), str(dest),
               args.inference_device, str(args.source_tex_size), str(int(args.low_vram))]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"}
    print(f"[Forge3D] Stage 0: SPAR3D, log {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.run(command, cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode or not dest.is_file():
        raise RuntimeError(f"SPAR3D did not complete. See {log}")
    with dest.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or struct.unpack("<4sII", header) != (b"glTF", 2, dest.stat().st_size):
            raise ValueError(f"Invalid SPAR3D GLB. See {log}")
    return record(run, dest, mode, {"backend": "SPAR3D", "weights": "local", "low_vram": args.low_vram,
                                    "texture_size": args.source_tex_size, "requested_device": args.inference_device})
