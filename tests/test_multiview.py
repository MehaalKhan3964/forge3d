"""Check the actual shipped assemblies and independent camera inputs."""
import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from forge3d_mobile import read_glb
from scripts.multiview import Views, bands, NAMES

ROOT = Path(__file__).resolve().parents[1]


class MultiViewTest(unittest.TestCase):
    def test_parts(self):
        self.assertEqual(bands("Top:.35,Base:1"), [("Top",0,.35),("Base",.35,1)])
        for value in ("Top:.9", "A:.6,A:1", "A:.4,B:.2,C:1", "A:0", "A:nan"):
            with self.assertRaises(ValueError):
                bands(value)

    def test_side_mask_changes_depth(self):
        # Four simple test silhouettes. Narrow only the right view at its waist.
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            y,x = np.mgrid[-40:41,-40:41]
            mask = (x/28)**2+(y/36)**2 < 1
            for name in NAMES:
                Image.fromarray(np.uint8(mask)*255).convert("LA").save(folder/(name+".png"))
            def write(name, alpha):
                rgba = np.zeros((*alpha.shape,4), np.uint8)
                rgba[:,:,3] = alpha*255
                Image.fromarray(rgba).save(folder/(name+".png"))
            with self.assertRaises(ValueError):
                Views(folder)
            for name in NAMES:
                write(name, mask)
            a = Views(folder).field(96,.5)
            write("right",mask & ((abs(y+12)>5)|(abs(x)<12)))
            b = Views(folder).field(96,.5)
            self.assertEqual(a.shape,b.shape)
            mid = a.shape[1]//2
            self.assertGreater((a[32,mid,:]>0).sum(), (b[32,mid,:]>0).sum()+8)

    def test_shipped_assemblies(self):
        budgets = json.loads((ROOT/"config/budgets.json").read_text())["profiles"]
        for key,profile,count in [("vendor","npc",3),("mobile","npc",6),("kiosk","prop",7),
                                  ("talwar","weapon",4),("kettle","prop",4)]:
            folder = ROOT/"docs/bazaar"/key
            art = folder if key!="mobile" else folder.parent/"vendor"
            self.assertTrue((art/"views.png").is_file())
            levels = json.loads((folder/"model.json").read_text())["levels"]
            self.assertEqual(len(levels),3)
            expected = [p["name"] for p in levels[0]["parts"]]
            self.assertEqual(len(set(expected)),count)
            previous = float("inf")
            for i,level in enumerate(levels):
                path = folder/f"lod{i}.glb"
                doc,blob = read_glb(path)
                self.assertEqual(path.stat().st_size,level["bytes"])
                self.assertEqual([n["name"] for n in doc["nodes"]],expected)
                self.assertEqual(len(doc["materials"]),1)
                self.assertEqual(doc["scenes"][0]["nodes"],list(range(count)))
                def buffer(idx):
                    view = doc["bufferViews"][idx]
                    start = view["byteOffset"]
                    return blob[start:start+view["byteLength"]]
                def array(idx,cols):
                    accessor = doc["accessors"][idx]
                    dtype = {5123:"<u2",5126:"<f4"}[accessor["componentType"]]
                    values = np.frombuffer(buffer(accessor["bufferView"]),dtype).reshape(-1,cols)
                    self.assertEqual(len(values),accessor["count"])
                    return values
                for j, image in enumerate(doc["images"]):
                    with Image.open(BytesIO(buffer(image["bufferView"]))) as im:
                        self.assertEqual(im.size,(level["size"]>>j,)*2)
                        im.verify()
                total = vertices = 0
                for node,part in zip(doc["nodes"],level["parts"]):
                    prim = doc["meshes"][node["mesh"]]["primitives"][0]
                    attrs = prim["attributes"]
                    pos = array(attrs["POSITION"],3)
                    norm = array(attrs["NORMAL"],3)
                    uv = array(attrs["TEXCOORD_0"],2)
                    faces = array(prim["indices"],1).reshape(-1,3)
                    self.assertEqual(node["name"],part["name"])
                    self.assertEqual(len(pos),part["vertices"])
                    self.assertEqual(len(faces),part["triangles"])
                    self.assertLess(faces.max(),len(pos))
                    self.assertTrue(np.isfinite(pos).all())
                    self.assertTrue(np.ptp(pos,axis=0).min()>0)
                    self.assertTrue(((0<=uv)&(uv<=1)).all())
                    np.testing.assert_allclose(np.linalg.norm(norm,axis=1),1,atol=.001)
                    a,b,c = pos[faces].transpose(1,0,2)
                    self.assertTrue((np.linalg.norm(np.cross(b-a,c-a),axis=1)>0).all())
                    total += len(faces)
                    vertices += len(pos)
                self.assertEqual(total,level["triangles"])
                self.assertEqual(vertices,level["vertices"])
                self.assertLess(total,previous)
                self.assertLessEqual(total,budgets[profile][f"lod{i}_max_tris"])
                if key=="mobile":
                    self.assertLessEqual(total,1200 >> i)
                    self.assertLessEqual(level["size"],512 >> i)
                    self.assertGreaterEqual(min(level["silhouetteIoU"].values()),.90)
                previous = total
