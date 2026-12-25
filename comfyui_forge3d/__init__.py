"""An optional ComfyUI output node. Copy this folder into ComfyUI/custom_nodes."""
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

from .packing import write_maps


def _image(tensor, scalar):
    if len(tensor.shape) != 4 or tensor.shape[0] != 1 or tensor.shape[3] != 3:
        raise ValueError("Use one RGB IMAGE per material map (batch size 1).")
    values = tensor[0].detach().cpu().float().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in material map")
    image = Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8))
    return image.convert("L") if scalar else image


class Forge3DTatamiOutput:
    CATEGORY = "Forge3D"
    FUNCTION = "pack"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "basecolor": ("IMAGE",), "normal": ("IMAGE",),
                "roughness": ("IMAGE",), "ao": ("IMAGE",),
                "material": ("STRING", {"default": "stone"}),
                "size": (["256", "512", "128", "1024", "2048"],),
                "normal_format": (["directx", "opengl"],),
            },
            "optional": {"metallic": ("IMAGE",)},
        }

    def pack(self, basecolor, normal, roughness, ao, material, size, normal_format, metallic=None):
        import folder_paths

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", material):
            raise ValueError("Use a material name of 1-64 letters, digits, underscores or hyphens.")
        if str(size) not in self.INPUT_TYPES()["required"]["size"][0]:
            raise ValueError("Unsupported texture size.")
        maps = {"basecolor": _image(basecolor, False), "normal": _image(normal, False),
                "roughness": _image(roughness, True), "ao": _image(ao, True)}
        if metallic is not None:
            maps["metallic"] = _image(metallic, True)
        root = Path(folder_paths.get_output_directory()) / "Forge3D"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=material + "-", dir=root))
        write_maps(maps, output, int(size), normal_format)
        print(f"[Forge3D] Material ready. Use --trim-dir \"{output}\"")
        return {"ui": {"images": [{"filename": "albedo.png", "type": "output",
                                   "subfolder": "Forge3D/" + output.name}]}}


NODE_CLASS_MAPPINGS = {"Forge3DTatamiOutput": Forge3DTatamiOutput}
NODE_DISPLAY_NAME_MAPPINGS = {"Forge3DTatamiOutput": "Forge3D · Pack Tatami Material"}
