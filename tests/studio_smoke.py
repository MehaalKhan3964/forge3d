"""Optional Blender integration test, run from a fresh background session."""
import json
from pathlib import Path
import sys
import tempfile

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import studio

assert bpy.app.background
studio.register()
s = bpy.context.scene.forge3d
with tempfile.TemporaryDirectory() as work:
    s.output = work
    assert bpy.ops.forge.example()=={"FINISHED"}
    example = list(bpy.context.selected_objects)
    keys = [key for obj in example for key in obj.data.shape_keys.key_blocks if key.name.startswith("Forge")]
    assert len(keys)==7
    for key in keys:
        assert any((v.co-b.co).length>.002 for v,b in zip(key.data,key.relative_key.data)),key.name
    print("PASS seven example morph targets")
    for shape in ("Crate","Barrel","Column","Arch","Box","Ball","Cylinder","Ring","Eye","Finger"):
        s.form = shape
        assert bpy.ops.forge.add()=={"FINISHED"}
        assert all(len(o.data.polygons) for o in bpy.context.selected_objects)
    obj = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    s.feature = "Index finger"
    assert bpy.ops.forge.region(action="bind")=={"FINISHED"}
    s.scale = (1.25,1.,1.)
    assert bpy.ops.forge.region(action="edit")=={"FINISHED"}
    assert len(obj.data.shape_keys.key_blocks)==2
    assert bpy.ops.forge.save()=={"FINISHED"}
    glb = next(Path(work).glob("edit-*/*.glb"))
    raw = glb.read_bytes()
    metadata = json.loads(raw[20:20+int.from_bytes(raw[12:16],"little")])
    assert metadata["meshes"][0]["primitives"][0]["targets"]
    print("PASS ten procedural generators, vertex binding, shape keys and edited GLB export")
    if studio.HOST:
        s.source = str(ROOT/"docs/bazaar/vendor/views.png")
        s.preset = "standing"
        s.grid = 144
        s.profile = "npc"
        s.device = "low"
        s.character = True
        proc = studio.start_job(s)
        assert proc.wait(timeout=180)==0, (Path(s.last)/"build.log").read_text(encoding="utf8")[-1500:]
        studio.load_output(s,0)
        assert len(bpy.context.selected_objects)==6
        assert (Path(s.last)/"preview.html").is_file()
        print("PASS automatic route, conversion and GLB import")

        import shutil
        inputs = Path(work)/"input"
        inputs.mkdir()
        for name in ("talwar","vendor"):
            shutil.copyfile(ROOT/f"docs/bazaar/{name}/views.png",inputs/f"{name}.png")
        (inputs/"broken.png").write_bytes(b"bad")
        s.batch = True
        s.directory = str(inputs)
        s.preset = "custom"
        s.character = False
        proc = studio.start_job(s)
        assert proc.wait(timeout=180)==0, (Path(s.last)/"build.log").read_text(encoding="utf8")[-1500:]
        studio.load_output(s,1)
        assert "2/3" in s.status, (Path(s.last)/"batch.json").read_text()
        print("PASS batch import and isolation of failed input")
        s.batch = False
        s.profile = "prop"
        s.source = str(ROOT/"examples/vessel.png")
        s.mask = str(ROOT/"examples/vessel-mask.png")
        s.route = "lathe"
        proc = studio.start_job(s)
        assert proc.wait(timeout=180)==0, (Path(s.last)/"build.log").read_text(encoding="utf8")[-1500:]
        studio.load_output(s,0)
        print("PASS single-image lathe build")
