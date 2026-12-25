"""Run the upstream SPAR3D API with an existing transparent cutout."""
import sys
from contextlib import nullcontext
from pathlib import Path


def main():
    repo, weights, source, dest, device, size, low = sys.argv[1:]
    sys.path.insert(0, repo)
    import torch
    from PIL import Image
    from spar3d.system import SPAR3D
    from spar3d.utils import foreground_crop

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device unavailable. Check SPAR3D's PyTorch environment.")
    model = SPAR3D.from_pretrained(weights, config_name="config.yaml",
                                    weight_name="model.safetensors", low_vram_mode=low == "1")
    model.to(device)
    model.eval()
    with Image.open(source) as img:
        cropped = foreground_crop(img.convert("RGBA"), 1.3)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    with torch.no_grad(), amp:
        mesh, _ = model.run_image([cropped], bake_resolution=int(size), remesh="none",
                                  vertex_count=-1, return_points=True)
    if isinstance(mesh, list):
        mesh = mesh[0]
    mesh.export(str(Path(dest)), include_normals=True)


if __name__ == "__main__":
    main()
