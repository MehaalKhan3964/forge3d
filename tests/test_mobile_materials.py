"""Regression tests for the mobile CLI, Tatami packing and the Blender SciPy fallback."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import forge3d
import forge_filters
from pack_tatami import pack_material


class TestMaterials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.dst = self.src / "packed"
        for name, color in (("basecolor", (90, 70, 40)), ("normal", (128, 204, 230)), ("ao", 202), ("roughness", 61)):
            Image.new("L" if isinstance(color, int) else "RGB", (8, 8), color).save(self.src / (name + ".png"))

    def test_directx_and_defaults(self):
        pack_material(self.src, self.dst, 4, "directx")
        with Image.open(self.dst / "mask_orm.png") as im:
            self.assertEqual(im.size, (4, 4))
            self.assertEqual(im.getpixel((0, 0)), (0, 202, 0, 194))
        with Image.open(self.dst / "normal.png") as im:
            self.assertLess(im.getpixel((0, 0))[1], 128)
        with self.assertRaises(ValueError):
            pack_material(self.src, self.dst, 4, "directx")

    def test_metal_and_no_upscale(self):
        Image.new("L", (8, 8), 244).save(self.src / "metallic.png")
        pack_material(self.src, self.dst, 256, "opengl")
        with Image.open(self.dst / "mask_orm.png") as im:
            self.assertEqual(im.size, (8, 8))
            self.assertEqual(im.getpixel((0, 0))[0], 244)
        with Image.open(self.dst / "normal.png") as im:
            self.assertGreater(im.getpixel((0, 0))[1], 128)

    def test_invalid_maps_fail_before_writing(self):
        Image.new("L", (2, 2), 1).save(self.src / "ao.png")
        with self.assertRaises(ValueError):
            pack_material(self.src, self.dst, 128, "opengl")
        self.assertFalse(self.dst.exists())


class TestMobileCLI(unittest.TestCase):
    def stages(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "test.glb"
            model.touch()
            (root / "albedo.png").touch()
            calls = {}
            def dispatch(exe, label, blend, script, params, log, **kwargs):
                calls[script.name[:2]] = params
                return 9 if script.name.startswith("06") else 0
            argv = [str(model), "--out", str(root / "out"), "--device", "low"]
            argv.extend(arg.replace("$DIR", str(root)) for arg in args)
            with patch.object(forge3d, "find_blender", return_value="blender"), patch.object(forge3d, "run_blender_stage", dispatch):
                self.assertEqual(forge3d.main(argv), 9)
            return calls

    def test_low_preset(self):
        stages = self.stages("--profile", "prop", "--lods", "4", "--glb-lods")
        for stage in ("02", "05"):
            self.assertEqual(stages[stage][stages[stage].index("--target-tris") + 1], "250")
        self.assertEqual(stages["03"][stages["03"].index("--tex-size") + 1], "256")
        self.assertIn("--glb-lods", stages["06"])

    def test_explicit_overrides_and_alias(self):
        stages = self.stages("--profile", "animal", "--tex-size", "128", "--tris", "450")
        self.assertIn("450", stages["02"])
        self.assertIn("128", stages["03"])
        self.assertNotIn("--glb-lods", stages["06"])

    def test_clothes_and_trim(self):
        stages = self.stages("--profile", "clothes", "--ref-rig", "$DIR/test.glb", "--slot", "top", "--trim-dir", "$DIR")
        self.assertIn("--ref-rig", stages["04"])
        for stage in ("04", "05", "06"):
            self.assertIn("top", stages[stage])
        for stage in ("03", "05"):
            self.assertIn("--preserve-trim-uvs", stages[stage])
        self.assertNotIn("--tex-size", stages["03"])

    def test_all_profiles_have_low_budgets(self):
        cfg = json.loads(forge3d.BUDGETS_PATH.read_text())
        for key, profile in cfg["profiles"].items():
            preset = cfg["devices"]["low"][key]
            self.assertLessEqual(preset["tris"], profile["lod0_max_tris"])
            self.assertLessEqual(preset["tex_size"], profile["texture_size"])


class TestFilters(unittest.TestCase):
    def test_fallback_matches_native(self):
        grid = np.zeros((10, 10, 10), dtype=bool)
        grid[2:8, 2:8, 2:8] = True
        grid[4:6, 4:6, 4:6] = False
        expected = forge_filters.solidify(grid, True)
        distances = forge_filters.distance_indices(grid[4])
        with patch.object(forge_filters, "ndimage", None), patch.dict(os.environ, FORGE3D_HOST_PYTHON=sys.executable):
            np.testing.assert_array_equal(forge_filters.solidify(grid, True), expected)
            for result, reference in zip(forge_filters.distance_indices(grid[4]), distances):
                np.testing.assert_array_equal(result, reference)
