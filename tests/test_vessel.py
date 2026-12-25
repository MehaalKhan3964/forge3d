"""Validate the ring budgets and generated PBR maps without a GPU."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from forge3d_cutout import silhouette
from forge3d_finishes import paint
from forge3d_vessel import ring_profile


class VesselTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with Image.open(examples/"vessel.png") as image, Image.open(examples/"vessel-mask.png") as mask:
            cutout = image.convert("RGBA")
            cutout.putalpha(mask)
            cls.shape = silhouette(cutout)

    def test_profile_endpoints_and_budgets(self):
        for budget in (1200, 600, 300, 250, 125, 62, 31):
            data = ring_profile(self.shape[-1], budget)
            self.assertLessEqual(data["triangles"], budget)
            self.assertEqual(data["sides"] % 2, 0)
            self.assertEqual(data["rings"][0][0], 0)
            self.assertEqual(data["rings"][-1][0], 1)
            self.assertEqual(data["rings"], sorted(data["rings"]))
            if budget >= 300:
                self.assertGreater(data["profile_iou"], .95)

    def test_tiny_budget_rejected(self):
        with self.assertRaisesRegex(ValueError, "triangles"):
            ring_profile(self.shape[-1], 18)

    def test_cylinder(self):
        data = ring_profile(np.full(128, 20.), 250)
        self.assertEqual(len(data["rings"]), 2)
        self.assertEqual(data["profile_iou"], 1.)

    def test_all_finishes_have_real_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for finish in ("celestial", "antique", "source"):
                with self.subTest(finish=finish):
                    folder = Path(tmp)/finish
                    paint(self.shape, finish, 128, folder)
                    with Image.open(folder/"albedo.png") as rgb:
                        self.assertEqual(rgb.size, (128,128))
                        self.assertGreater(np.asarray(rgb).std(),20)
                    with Image.open(folder/"normal.png") as normals:
                        vectors = np.asarray(normals)/127.5 - 1
                        np.testing.assert_allclose(np.linalg.norm(vectors,axis=2), 1., atol=.01)
                    with Image.open(folder/"mask_orm.png") as mask:
                        m = np.asarray(mask)
                        self.assertEqual(m.shape,(128,128,4))
                        self.assertGreater(m[...,0].max(),100)
                        self.assertGreater(m[...,1].mean(),160)
                        self.assertGreater(m[...,3].std(),3)
