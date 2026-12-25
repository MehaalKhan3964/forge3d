"""Offline regression checks for cutouts, GLB budgets and atlas UVs."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest

from PIL import Image

from forge3d_cutout import lathe, segment
import forge3d_image
from forge3d_mobile import estimate, mip_bytes, read_glb
from scripts.build_atlas import build_atlas


def sample(path, color, xmax=1):
    image = BytesIO()
    Image.new("RGB", (2, 2), color).save(image, format="PNG")
    data = bytearray()
    views = []
    for raw in [struct.pack("<9f", 0,0,0, 1,0,0, 0,1,0),
                struct.pack("<6f", 0,0, xmax,0, 0,1), struct.pack("<3H", 0,1,2), image.getvalue()]:
        data.extend(b"\0" * (-len(data) % 4))
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
        data.extend(raw)
    doc = {"asset": {"version": "2.0"}, "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                                       "indices": 2, "material": 0}]}],
           "materials": [{"normalTexture": {"index": 0}, "occlusionTexture": {"index": 0},
                          "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                   "metallicRoughnessTexture": {"index": 0}}}],
           "images": [{"bufferView": 3, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "buffers": [{"byteLength": len(data)}], "bufferViews": views,
           "accessors": [dict(bufferView=i, type=t, componentType=5123 if i == 2 else 5126, count=3)
                         for i, t in enumerate(["VEC3", "VEC2", "SCALAR"])]}
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    data.extend(b"\0" * (-len(data) % 4))
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28+len(header)+len(data), len(header), b"JSON")
                     + header + struct.pack("<I4s", len(data), b"BIN\0") + data)


class MobileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.a, self.b = self.root/"a.glb", self.root/"b.glb"

    def test_masked_demo_closed_with_uvs(self):
        parser = argparse.ArgumentParser()
        forge3d_image.add_options(parser)
        examples = Path(__file__).resolve().parents[1]/"examples"
        args = parser.parse_args(["--backend", "lathe", "--image-mask", str(examples/"vessel-mask.png"),
                                  "--source-tex-size", "256"])
        obj, meta = forge3d_image.generate(args, examples/"vessel.png", self.root, self.root/"log")
        self.assertEqual(json.loads(meta.read_text())["input_mode"], "mask")
        edges = Counter()
        for line in obj.read_text().splitlines():
            if line.startswith("f "):
                corners = [token.split("/") for token in line.split()[1:]]
                self.assertTrue(all(int(t[1]) > 0 for t in corners))
                verts = [int(t[0]) for t in corners]
                edges.update(zip(verts, verts[1:]+verts[:1]))
        self.assertTrue(edges)
        self.assertTrue(all(n == edges[b, a] == 1 for (a,b), n in edges.items()))

    def test_missing_inputs(self):
        opaque = Image.new("RGB", (24, 24))
        with self.assertRaisesRegex(ValueError, "cutout"):
            lathe(opaque, self.root, 64)
        with self.assertRaisesRegex(ValueError, "IS-Net"):
            segment(opaque, self.root/"missing.onnx")
        with self.assertRaisesRegex(ValueError, "spar3d-dir"):
            forge3d_image.spar3d(argparse.Namespace(spar3d_dir=None), self.root, None, "alpha")

    def test_astc_tail(self):
        self.assertEqual(mip_bytes(1,1,6), 16)
        self.assertEqual(mip_bytes(8,8,4), 112)
        self.assertEqual(mip_bytes(3,2,1,4), 28)
        with self.assertRaises(ValueError):
            mip_bytes(0,10,4)

    def test_split_warning(self):
        sample(self.a, "red")
        manifest = {"name": "example", "textures": {}, "lods": {"tris": {"LOD0": 1, "LOD1": 1}},
                    "exports": {"glb_by_lod": {"LOD0": self.a.name, "LOD1": self.a.name}}}
        (self.root/"asset_manifest.json").write_text(json.dumps(manifest))
        report = estimate(self.root)
        self.assertEqual(len(report["warnings"]), 2)
        self.assertEqual(report["lods"]["LOD1"]["geometry_bytes"], 66)

    def test_atlas(self):
        sample(self.a, "red")
        sample(self.b, "blue")
        target = self.root/"atlas.glb"
        self.assertEqual(build_atlas([self.a,self.b], target, 32, 2, spacing=2), (64,32))
        self.assertEqual([n["translation"][0] for n in read_glb(target)[0]["nodes"]], [-1, 1])
        doc, data = read_glb(target)
        self.assertEqual(len(doc["materials"]), 1)
        for i, mesh in enumerate(doc["meshes"]):
            prim = mesh["primitives"][0]
            self.assertEqual(prim["material"], 0)
            uv = doc["accessors"][prim["attributes"]["TEXCOORD_0"]]
            self.assertEqual(uv["min"][0], .5*i+2/64)
            self.assertEqual(uv["max"][0], .5*i+30/64)
        view = doc["bufferViews"][doc["images"][0]["bufferView"]]
        with Image.open(BytesIO(data[view["byteOffset"]:])) as atlas:
            self.assertEqual(atlas.getpixel((31,0)), (255,0,0))
            self.assertEqual(atlas.getpixel((32,0)), (0,0,255))
        with self.assertRaisesRegex(ValueError, "new output"):
            build_atlas([self.a,self.b], target)

    def test_no_uv_tiling(self):
        sample(self.a, "red", 1.1)
        with self.assertRaisesRegex(ValueError, "Tiling"):
            build_atlas([self.a,self.a], self.b)
        self.assertFalse(self.b.exists())
