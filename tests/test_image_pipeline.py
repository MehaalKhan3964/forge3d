"""Integration contracts exercised without model weights, GPU, Blender or a ComfyUI server."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forge3d
import forge3d_image as stage
from comfyui_forge3d import Forge3DTatamiOutput
from comfyui_forge3d.packing import pack_material


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Forge tests ")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.asset = self.work / "small object.png"
        self.out = self.work / "output"
        self.backend = self.work / "local TripoSR"
        self.backend.mkdir()
        self.runner = self.backend / "run.py"
        self.runner.write_text("""
import os, sys
from pathlib import Path
from PIL import Image
assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
def flag(name):
    return sys.argv[sys.argv.index(name)+1]
assert flag("--model-save-format") == "obj"
assert "--bake-texture" in sys.argv and "--no-remove-bg" in sys.argv
assert flag("--mc-resolution") == "192" and flag("--chunk-size") == "4096"
assert flag("--texture-resolution") == "512"
target = Path(flag("--output-dir")) / "0"
assert target.is_dir()
with Image.open(sys.argv[1]) as im:
    assert im.size == (1024, 1024) and im.mode == 'RGB'
    assert im.getpixel((0,0)) == (128,128,128)
(target/"mesh.obj").write_text("v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nvt 0 0\\nvt 1 0\\nvt 0 1\\nf 1/1 2/2 3/3\\n")
Image.new("RGB",(16,16),(55,65,75)).save(target/"texture.png")
""", encoding="utf-8")
        self.flags = [str(self.asset), "--out", str(self.out), "--triposr-dir", str(self.backend),
                      "--triposr-python", sys.executable, "--device", "low", "--mc-resolution", "192",
                      "--chunk-size", "4096", "--source-tex-size", "512"]
        im = Image.new("RGBA", (12, 10))
        im.paste((73, 75, 85, 255), (3, 2, 9, 8))
        im.save(self.asset)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("FORGE3D_TRIPOSR_DIR", "FORGE3D_TRIPOSR_WEIGHTS", "FORGE3D_TRIPOSR_PYTHON"):
            os.environ.pop(key, None)

    def run_cli(self, args, result=0):
        stages = {}
        def dispatch(exe, label, blend, script, params, log, **kwargs):
            stages[script.name[:2]] = params
            return result if script.name.startswith("06") else 0
        with patch.object(forge3d, "find_blender", return_value="blender"), \
             patch.object(forge3d, "run_blender_stage", dispatch), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return forge3d.main(args), stages

    def test_real_subprocess_and_stage_contract(self):
        status, stages = self.run_cli(self.flags, 12)
        self.assertEqual(status, 12)
        obj = Path(stages["01"][0])
        self.assertEqual(obj.name, "source.obj")
        self.assertIn("usemtl Forge3D_Source\nf ", obj.read_text())
        self.assertIn("map_Kd texture.png", obj.with_suffix(".mtl").read_text())
        self.assertIn("prop", stages["01"])
        self.assertIn("250", stages["02"])
        self.assertIn("256", stages["03"])
        report = Path(stages["06"][stages["06"].index("--source-report") + 1])
        meta = json.loads(report.read_text())
        self.assertEqual(meta["input_mode"], "alpha")
        self.assertEqual(meta["backend"], "TripoSR")
        self.assertEqual(len(meta["prepared_sha256"]), 64)
        self.assertNotIn(str(self.work), report.read_text())

    def test_failed_reruns_never_use_old_mesh(self):
        self.assertEqual(self.run_cli(self.flags, 12)[0], 12)
        self.runner.write_text("raise SystemExit(0)")
        self.assertEqual(self.run_cli(self.flags), (1, {}))
        self.runner.write_text("raise SystemExit(8)")
        self.assertEqual(self.run_cli(self.flags), (1, {}))

    def test_mask_and_invalid_inputs(self):
        prepared = self.work / "prepared.png"
        mask = self.work / "mask.png"
        Image.new("L", (12, 10), 0).save(mask)
        with self.assertRaisesRegex(ValueError, "Empty foreground"):
            stage.prepare_image(self.asset, mask, prepared)
        Image.new("L", (5, 5), 255).save(mask)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            stage.prepare_image(self.asset, mask, prepared)
        Image.new("L", (12, 10), 255).save(mask)
        self.assertEqual(stage.prepare_image(self.asset, mask, prepared), "mask")
        with Image.open(prepared) as im:
            self.assertEqual(im.getpixel((512, 512)), (73, 75, 85))

    def test_missing_runtime_and_weights(self):
        self.assertEqual(self.run_cli(["--check-triposr"]), (1, {}))
        self.assertEqual(self.run_cli(self.flags + ["--triposr-weights", str(self.work)]), (1, {}))

    def test_invalid_uv(self):
        (self.work / "mesh.obj").write_text("v 0 0 0\nvt 0 0\nf 1 2 3\n")
        Image.new("RGB", (8, 8)).save(self.work / "texture.png")
        with self.assertRaisesRegex(ValueError, "UV"):
            stage.bind_material(self.work)


class FakeImage:
    def __init__(self, image):
        self.values = np.asarray(image, dtype=np.float32) / 255
        self.shape = (1, *self.values.shape)

    def __getitem__(self, index):
        return self

    def detach(self):
        return self

    cpu = float = detach

    def numpy(self):
        return self.values


class NodeTests(unittest.TestCase):
    def test_comfy_matches_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            values = {}
            for name, rgb in {"basecolor": (33, 67, 111), "normal": (125, 161, 249),
                              "roughness": (65,)*3, "ao": (200,)*3, "metallic": (32,)*3}.items():
                im = Image.new("RGB", (8, 8), rgb)
                im.save(src / (name + ".png"))
                values[name] = FakeImage(im)
            pack_material(src, src / "cli", 256, "directx")
            with patch.dict(sys.modules, folder_paths=SimpleNamespace(get_output_directory=lambda: tmp)):
                node = Forge3DTatamiOutput()
                with self.assertRaises(ValueError):
                    node.pack(**values, material="../bad", size="256", normal_format="directx")
                result = node.pack(**values, material="brick", size="256", normal_format="directx")
            output = src / result["ui"]["images"][0]["subfolder"]
            for name in ("albedo.png", "normal.png", "mask_orm.png"):
                self.assertEqual((src / "cli" / name).read_bytes(), (output / name).read_bytes())

    def test_workflow_links(self):
        graph = json.loads((ROOT / "examples/pack_tatami_comfyui.json").read_text())
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(nodes[5]["type"], "Forge3DTatamiOutput")
        for link, source, socket, dest, index, kind in graph["links"]:
            self.assertEqual(nodes[source]["outputs"][socket]["links"], [link])
            port = nodes[dest]["inputs"][index]
            self.assertEqual(port["link"], link)
            self.assertEqual(port["name"] + ".png", nodes[source]["widgets_values"][0])
            self.assertEqual(kind, "IMAGE")
