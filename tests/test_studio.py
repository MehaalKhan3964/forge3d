"""Studio planning, view validation and modular reconstruction without requiring Blender."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import forge3d
from scripts import multiview, studio_job
from scripts.view_bake import camera_weights, fragments, overlap

ROOT = Path(__file__).resolve().parents[1]


class StudioTests(unittest.TestCase):
    def test_three_axis_layout(self):
        tree = dict(axis="y",at=.25,first="Lid",second=dict(axis="x",at=.4,first="Side",
                    second=dict(axis="z",at=.5,first="Back",second="Face")))
        cells = np.zeros((80,70,62),np.uint8)
        regions = multiview.regions(cells.shape, layout=tree)
        for region in regions.values():
            cells[region] += 1
        self.assertTrue((cells==1).all())
        self.assertEqual(cells[regions["Face"]].shape, (60,42,31))
        for key,value in [("first","Side"), ("axis","r"), ("at",.999), ("at","0.2")]:
            with self.assertRaises(ValueError):
                multiview.regions(cells.shape,layout={**tree,key:value})

    def test_collapsed_fragment_before_uv_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"fragment.npz"
            v = np.vstack([np.eye(3),np.eye(3)+1])
            f = np.array([[3,4,5],[0,1,2],[5,4,3]])
            uv = np.arange(18).reshape(-1,2)/18
            np.savez(file,v=v,n=np.vstack([np.eye(3),np.zeros((3,3))]),f=f,uv=uv)
            points, faces = multiview.load_part(file,None,False,1.)
            self.assertEqual(faces.shape,(1,3))
            np.testing.assert_allclose(points[:,6:],uv[3:6])

    def test_budget(self):
        limits = [700,350,175]
        budgets = multiview.allocate([20000,5000,600,20],limits)
        self.assertTrue((budgets.sum(axis=0)<=limits).all())
        self.assertTrue((budgets>=24).all())
        self.assertTrue((np.diff(budgets,axis=1)<=0).all())
        with self.assertRaises(ValueError):
            multiview.allocate([1,2,3],[90,60,30])

    def test_occluded_camera(self):
        views = type("V",(),{"width":1.,"depth":1.})()
        depths = np.zeros((4,40,40))
        depths[0] = .25
        # The front camera is blocked for the first point and open for the second.
        points = np.array([[0,.5,0,.6,0,.8],[0,.5,.25,.6,0,.8]])
        _,_,weight = camera_weights(points,views,depths)
        self.assertEqual(weight[0,0],0.)
        self.assertEqual(weight[0,1],1.)
        self.assertGreater(weight[1,0],weight[1,1])
        np.testing.assert_allclose(weight.sum(1),1)

    def test_rasterization(self):
        tris = np.array([[[0,0],[1,0],[1,1]],[[1,1],[0,1],[0,0]]],float)
        result = np.zeros((24,24),bool)
        for _,y,x,b in fragments(tris,24,24):
            result[y,x] = True
            np.testing.assert_allclose(b.sum(1),1.)
        self.assertEqual(overlap(result,np.ones_like(result)),1.)

    def test_cli_and_profiles(self):
        with patch.object(multiview,"build") as build:
            code = forge3d.main(["multiview","test","--profile","weapon","--device","low","--check"])
        self.assertEqual(code,0)
        args = build.call_args.args[0]
        self.assertEqual(args.budgets,[700,350,175])
        self.assertEqual(args.size,256)

    def test_auto_plan(self):
        params = dict(source=str(ROOT/"docs/bazaar/vendor/views.png"),profile="npc",device="low",
                      route="auto",blender="blender",grid=192,rig="auto",fingers=True)
        for asset in ("vendor","talwar","kiosk","kettle"):
            params["source"] = str(ROOT/f"docs/bazaar/{asset}/views.png")
            args = studio_job.plan(params,Path("out"))
            self.assertEqual(args[0],"multiview")
            self.assertNotIn("--with-fingers",args)
        params["source"] = str(ROOT/"docs/bazaar/vendor/lod0.glb")
        args = studio_job.plan(params,Path("out"))
        self.assertIn("--with-fingers",args)
        self.assertNotIn("multiview",args)

    def test_reject_bad_sheet(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,"front.png"):
                multiview.Views(Path(directory))

    def test_batch_skips_export_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base/"out").mkdir()
            (base/"out"/"old.glb").touch()
            (base/"views").mkdir()
            (base/"views"/"front.png").touch()
            (base/"prop.obj").touch()
            self.assertEqual(studio_job.batch_inputs(base),[base/"prop.obj",base/"views"])


if __name__=="__main__":
    unittest.main()
