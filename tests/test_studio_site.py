"""Ensure the hosted GLB downloads still match the geometry and image offsets in the viewer."""
import base64
from io import BytesIO
import json
from pathlib import Path
import unittest

from PIL import Image

from forge3d_mobile import read_glb


class StudioSiteTests(unittest.TestCase):
    def test_web_samples(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        js = (docs/"studio"/"scene.js").read_text(encoding="utf8").strip()
        scene = json.loads(js.removeprefix("const scene=").removesuffix(";"))
        self.assertTrue((docs/scene["ref"]).is_file())
        self.assertEqual(len(scene["assets"]), 5)
        for asset in scene["assets"]:
            with self.subTest(name=asset["name"]):
                path = docs / asset["url"]
                doc, blob = read_glb(path)
                self.assertEqual(asset["binaryOffset"], path.stat().st_size-len(blob))
                self.assertEqual(len(asset["maps"]), 3)
                for offset, length, mime in asset["maps"]:
                    with Image.open(BytesIO(blob[offset:offset+length])) as im:
                        self.assertEqual(Image.MIME[im.format], mime)
                        self.assertEqual(im.size, (asset["size"],)*2)
                        im.verify()
                prim = doc["meshes"][0]["primitives"][0]
                count = doc["accessors"][prim["indices"]]["count"]
                self.assertEqual(count, asset["levels"][0]["triangles"]*3)
                for level in asset["levels"]:
                    self.assertEqual(len(base64.b64decode(level["idx"])), 12*level["triangles"])
                    for key, width in [("p",3),("n",3),("tangent",4),("uv",2)]:
                        self.assertEqual(len(base64.b64decode(level[key])), 4*width*level["vertices"])
