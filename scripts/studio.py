"""Forge3D Studio. Run with python forge3d.py studio in a source checkout."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import webbrowser

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
HOST = os.getenv("FORGE3D_HOST_PYTHON")
RUNNING = None

FEATURES = ["Mouth","Nose","Eyes","Left eye","Right eye","Brows","Jaw","Head","Torso",
            "Left arm","Right arm","Left leg","Right leg","Left hand","Right hand",
            "Thumb","Index finger","Middle finger","Ring finger","Little finger","Custom"]


def choices(names):
    return [(name,name,"") for name in names]


class StudioSettings(PropertyGroup):
    source: StringProperty(name="Input", subtype="FILE_PATH")
    batch: BoolProperty(name="Batch folder")
    folder: BoolProperty(name="Separate PNG folder")
    directory: StringProperty(name="Folder", subtype="DIR_PATH")
    output: StringProperty(name="Builds", subtype="DIR_PATH", default=str(ROOT/"out"/"studio"))
    route: EnumProperty(name="Method",items=[
        ("auto","Automatic","Detect a mesh, four views or a configured single-image backend"),
        ("views","Four views","Front, right, back, left in a 2 by 2 sheet or folder"),
        ("mesh","Existing mesh","Use the full Forge3D mesh pipeline"),
        ("lathe","Turned prop","Round, upright objects"),
        ("triposr","TripoSR","Requires a configured local environment"),
        ("spar3d","SPAR3D","Requires local weights and environment")])
    profile: EnumProperty(name="Asset",items=choices(["prop","hero","npc","weapon","clothes","vehicle","creature"]))
    device: EnumProperty(name="Budget",items=[("default","Profile",""),("low","Low-end phone","")])
    height: FloatProperty(name="Height (m)",description="Zero uses profile defaults",min=0,max=100,default=0)
    grid: IntProperty(name="Detail grid",min=64,max=320,default=224)
    preset: EnumProperty(name="Parts",items=[
        ("custom","Custom cuts or layout","Leave blank for a single mesh"),
        ("standing","Standing character · 6","For vendor-like proportions, check fit after conversion"),
        ("vendor","Head, torso, legs","For vendor-like proportions"),
        ("sword","Blade, guard, grip, pommel","For an upright sword, point up")])
    parts: StringProperty(name="Cuts",description="Part names and end fractions, measured down from the top")
    layout: StringProperty(name="Layout JSON",subtype="FILE_PATH")
    character: BoolProperty(name="Standing A-pose",description="Adjust arm depth and torso projection")
    metal: BoolProperty(name="Estimate metal map")
    tatami: StringProperty(name="Tatami maps",subtype="DIR_PATH")
    normal: EnumProperty(name="Normals",items=choices(["opengl","directx"]))
    mask: StringProperty(name="Mask",subtype="FILE_PATH")
    finish: EnumProperty(name="Finish",items=choices(["source","celestial","antique"]))
    rig: EnumProperty(name="Rig",items=choices(["auto","off","on"]))
    fingers: BoolProperty(name="Finger bones",description="Optional humanoid rig bones for the full mesh pipeline")
    status: StringProperty(default="Ready")
    last: StringProperty()
    level: IntProperty(name="LOD",min=0,max=2,default=0)
    feature: EnumProperty(name="Region",items=choices(FEATURES))
    custom: StringProperty(name="Name",default="Detail")
    soften: IntProperty(name="Blend edge rings",min=0,max=10,default=2)
    offset: FloatVectorProperty(name="Offset",size=3,subtype="TRANSLATION")
    scale: FloatVectorProperty(name="Size",size=3,default=(1,1,1),min=.05,max=5)
    form: EnumProperty(name="Shape",items=choices(["Crate","Barrel","Column","Arch","Box","Ball","Cylinder","Ring","Eye","Finger"]))
    size: FloatProperty(name="Size (m)",min=.005,max=25,default=.5)
    sides: IntProperty(name="Segments",default=12,min=6,max=48)
    color: FloatVectorProperty(name="Color",subtype="COLOR",size=3,default=(.14,.34,.33),min=0,max=1)


def settings(context):
    return context.scene.forge3d


def path(value):
    return str(Path(bpy.path.abspath(value)).expanduser().absolute()) if value.strip() else ""


def start_job(s):
    if not HOST:
        raise ValueError("Launch with python forge3d.py studio")
    job = {k:getattr(s,k) for k in ("profile","route","height","device","parts","grid","rig",
                                   "character","fingers","metal","finish")}
    job.update(source=path(s.directory if s.folder or s.batch else s.source), batch=s.batch,
               mask=path(s.mask) if not s.batch and s.route not in ("mesh","views") else "",
               tatami=path(s.tatami) if not s.batch and s.route=="mesh" else "", normal=s.normal,
               layout=path(s.layout), blender=bpy.app.binary_path)
    if s.preset != "custom":
        job["layout"] = ""
        job["parts"] = ""
        if s.preset=="standing":
            job["layout"] = str(ROOT/"examples"/"standing-parts.json")
        elif s.preset=="vendor":
            job["parts"] = "Head:0.33,Torso:0.77,Legs:1"
        elif s.preset=="sword":
            job["parts"] = "Blade:0.558,Guard:0.69,Grip:0.853,Pommel:1"
        job["character"] = s.preset in ("standing","vendor")
    if not job["source"] or not s.output.strip():
        raise ValueError("Choose an input and a builds folder")
    target = Path(path(s.output))
    target.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="build-",dir=target))
    s.last = str(run)
    spec = run/"job.json"
    spec.write_text(json.dumps(job,indent=2),encoding="utf8")
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Keep Blender's bundled modules out of the standalone host interpreter.
    for key in ("PYTHONHOME","PYTHONPATH"):
        env.pop(key,None)
    with (run/"build.log").open("wb") as log:
        return subprocess.Popen([HOST,"-u",str(ROOT/"scripts"/"studio_job.py"),str(spec)],
                                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def load_output(s,level):
    run = Path(s.last)
    if (run/"batch.json").is_file():
        if bpy.context.mode!="OBJECT":
            raise ValueError("Switch to Object Mode to import")
        records = json.loads((run/"batch.json").read_text(encoding="utf8"))
        count = 0
        cursor = 0
        for record in records:
            if len(record.get("files",[]))<=level:
                continue
            file = run/record["folder"]/record["files"][level]
            if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(file)):
                continue
            selected = list(bpy.context.selected_objects)
            xs = [(o.matrix_world @ Vector(c)).x for o in selected if o.type=="MESH" for c in o.bound_box]
            parent = bpy.data.objects.new(record["source"],None)
            bpy.context.collection.objects.link(parent)
            for obj in selected:
                if obj.parent is None:
                    obj.parent = parent
            if xs:
                parent.location.x = cursor-min(xs)
                cursor += max(xs)-min(xs)+.25
            count += 1
        s.status = f"Imported {count}/{len(records)} · see batch.json"
        return
    files = json.loads((run/"result.json").read_text(encoding="utf8"))
    if level>=len(files):
        raise ValueError("This build does not contain that LOD")
    file = run/files[level]
    if bpy.context.mode != "OBJECT":
        raise ValueError("Switch to Object Mode to import")
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(file)):
        raise ValueError("Could not import "+file.name)
    s.status = "Imported "+file.name


def poll():
    global RUNNING
    process,scene,run = RUNNING
    if process.poll() is None:
        return .5
    RUNNING = None
    if bpy.context.scene != scene:
        return None
    s = scene.forge3d
    if process.returncode:
        lines = (run/"build.log").read_text(encoding="utf8",errors="replace").splitlines()
        s.status = (lines[-1] if lines else "Build failed")[:180]
    else:
        s.status = "Ready to import"
        s.level = 0
        if bpy.context.mode=="OBJECT":
            try:
                load_output(s,0)
            except (OSError,ValueError,RuntimeError) as error:
                s.status = str(error)
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        area.tag_redraw()
    return None


class FORGE_OT_build(Operator):
    bl_idname = "forge.build"
    bl_label = "Convert and import"

    def execute(self,context):
        global RUNNING
        if RUNNING:
            self.report({"WARNING"},"A build is already running")
            return {"CANCELLED"}
        s = settings(context)
        try:
            job = start_job(s)
        except (OSError,ValueError) as exc:
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}
        s.status = "Converting in background"
        RUNNING = job,context.scene,Path(s.last)
        bpy.app.timers.register(poll,first_interval=.5)
        return {"FINISHED"}


class FORGE_OT_result(Operator):
    bl_idname = "forge.result"
    bl_label = "Open result"
    action: StringProperty()

    def execute(self,context):
        s = settings(context)
        try:
            if self.action=="folder":
                bpy.ops.wm.path_open(filepath=s.last)
            elif self.action=="preview":
                webbrowser.open((Path(s.last)/"preview.html").as_uri())
            else:
                load_output(s,s.level)
        except (OSError,ValueError,RuntimeError) as exc:
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def region_name(s):
    return "Forge · "+(s.custom.strip() if s.feature=="Custom" else s.feature)[:42]


class FORGE_OT_region(Operator):
    """Bind selected vertices once. Each edit creates an independent, reversible shape key."""
    bl_idname = "forge.region"
    bl_label = "Edit region"
    bl_options = {"REGISTER","UNDO"}
    action: StringProperty()

    def execute(self,context):
        obj = context.active_object
        s = settings(context)
        if not obj or obj.type!="MESH" or context.mode not in ("OBJECT","EDIT_MESH"):
            self.report({"ERROR"},"Select a mesh first")
            return {"CANCELLED"}
        name = region_name(s)
        if context.mode=="EDIT_MESH":
            bpy.ops.object.mode_set(mode="OBJECT")
        group = obj.vertex_groups.get(name)
        if self.action=="bind":
            indices = [v.index for v in obj.data.vertices if v.select]
            if not indices:
                self.report({"ERROR"},"Select the feature’s vertices in Edit Mode")
                return {"CANCELLED"}
            if group is not None:
                obj.vertex_groups.remove(group)
            group = obj.vertex_groups.new(name=name)
            group.add(indices,1.,"REPLACE")
            self.report({"INFO"},f"Bound {len(indices)} vertices")
            return {"FINISHED"}
        if group is None:
            self.report({"ERROR"},"Bind this region in Edit Mode first")
            return {"CANCELLED"}
        indices = [v.index for v in obj.data.vertices if any(g.group==group.index for g in v.groups)]
        if not indices:
            return {"CANCELLED"}
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis",from_mix=False)
        basis = obj.data.shape_keys.reference_key.data
        pivot = sum((basis[i].co for i in indices),Vector())/len(indices)
        key = obj.shape_key_add(name=name,from_mix=False)
        weights = {i:1. for i in indices}
        if s.soften:
            adjacency = [set() for _ in obj.data.vertices]
            for edge in obj.data.edges:
                a,b = edge.vertices
                adjacency[a].add(b)
                adjacency[b].add(a)
            frontier = set(indices)
            for ring in range(1,s.soften+1):
                frontier = {j for i in frontier for j in adjacency[i] if j not in weights}
                weights.update({j:1-ring/(s.soften+1) for j in frontier})
        for i,weight in weights.items():
            delta = basis[i].co-pivot
            key.data[i].co = basis[i].co + weight*Vector([
                delta[j]*(s.scale[j]-1)+s.offset[j] for j in range(3)])
        key.value = 1
        obj.active_shape_key_index = len(obj.data.shape_keys.key_blocks)-1
        s.scale = (1,1,1)
        s.offset = (0,0,0)
        return {"FINISHED"}


def primitive(s, context):
    """Build a movable kit around the cursor. All parts remain selectable."""
    from math import sin, cos, pi
    cursor = context.scene.cursor.location.copy()
    scale = s.size
    n = s.sides
    pieces = []
    colors = [tuple(s.color),(.56,.26,.065),(.06,.09,.095),(.94,.9,.78),(.012,.008,.006)]
    materials = {}

    def finish(name, slot):
        obj = context.object
        obj.name = s.form+" · "+name
        if slot not in materials:
            mat = bpy.data.materials.new(obj.name)
            mat.diffuse_color = (*colors[slot],1.)
            mat.roughness = .38 if slot==1 else .65
            mat.metallic = .68 if slot==1 else 0.
            materials[slot] = mat
        obj.data.materials.append(materials[slot])
        pieces.append(obj)
        return obj

    def box(name, at, dims, slot=0):
        bpy.ops.mesh.primitive_cube_add(size=1,location=cursor+Vector(at)*scale)
        obj = finish(name,slot)
        obj.scale = Vector(dims)*scale
        return obj

    def ball(name, at, radii, slot=0):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=n,ring_count=max(4,n//2),radius=1,
                                             location=cursor+Vector(at)*scale)
        obj = finish(name,slot)
        obj.scale = Vector(radii)*scale
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def band(name,z,h,r1,r2,slot):
        bpy.ops.mesh.primitive_cone_add(vertices=n,radius1=r1*scale,radius2=r2*scale,
                                       depth=h*scale,location=cursor+Vector((0,0,z))*scale)
        return finish(name,slot)

    bpy.ops.object.select_all(action="DESELECT")
    if s.form=="Crate":
        box("Case",(0,0,.5),(.92,.92,.92))
        for i in (-1,1):
            for j in (-1,1):
                box("Post",(.45*i,.45*j,.5),(.1,.1,1),1)
                box("Rail",(0,.45*i,.5+.45*j),(.8,.1,.1),1)
                box("Cross rail",(.45*i,0,.5+.45*j),(.1,.8,.1),1)
            box("Brace",(0,.47*i,.5),(1.08,.05,.085),1).rotation_euler.y = i*pi/4
    elif s.form=="Barrel":
        band("Lower",.25,.5,.345,.418,0)
        band("Upper",.75,.5,.418,.345,0)
        for z in (.055,.28,.72,.945):
            r = .44-abs(z-.5)*.146
            band("Hoop",z,.058,r,r,2)
    elif s.form=="Column":
        band("Shaft",.5,.8,.14,.11,0)
        for z in (.05,.95):
            box("Plinth",(0,0,z),(.4,.4,.1),2)
            band("Trim",.5+(z-.5)*.85,.08,.185,.185,1)
    elif s.form=="Arch":
        for i in (-1,1):
            box("Jamb",(.4125*i,0,.25),(.175,.26,.5))
        for i in range(n):
            angles = (i*pi/n,(i+1)*pi/n)
            verts = [(scale*r*cos(a),scale*y,scale*(.5+r*sin(a)))
                     for y in (-.13,.13) for a,r in ((angles[0],.325),(angles[0],.5),
                                                      (angles[1],.5),(angles[1],.325))]
            mesh = bpy.data.meshes.new("Arch block")
            mesh.from_pydata(verts,[],[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
            mesh.update()
            obj = bpy.data.objects.new("Block",mesh)
            context.collection.objects.link(obj)
            obj.location = cursor
            context.view_layer.objects.active = obj
            finish("Voussoir",1 if i==n//2 else 0)
    elif s.form=="Eye":
        ball("White",(0,0,0),(.5,.38,.45),3)
        ball("Iris",(0,-.337,0),(.225,.08,.225))
        ball("Pupil",(0,-.41,0),(.12,.025,.12),4)
        ball("Highlight",(-.052,-.433,.064),(.036,.012,.036),3)
    elif s.form=="Finger":
        for i,(z,r,h) in enumerate(((.2,.105,.23),(.555,.096,.188),(.855,.084,.16))):
            ball("Segment "+str(i+1),(0,0,z),(r,r,h))
    elif s.form=="Box":
        box("Body",(0,0,.5),(1,1,1))
    elif s.form=="Ball":
        ball("Body",(0,0,.5),(.5,.5,.5))
    elif s.form=="Ring":
        bpy.ops.mesh.primitive_torus_add(major_radius=.405*scale,minor_radius=.095*scale,
                                        major_segments=n,minor_segments=6,location=cursor)
        finish("Body",0)
    else:
        band("Body",.5,1,.5,.5,0)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in pieces:
        obj.select_set(True)
    context.view_layer.objects.active = pieces[0]
    return pieces


class FORGE_OT_add(Operator):
    bl_idname = "forge.add"
    bl_label = "Build at cursor"
    bl_options = {"REGISTER","UNDO"}

    def execute(self,context):
        if context.mode!="OBJECT":
            self.report({"ERROR"},"Switch to Object Mode")
            return {"CANCELLED"}
        primitive(settings(context),context)
        return {"FINISHED"}


class FORGE_OT_save(Operator):
    bl_idname = "forge.save"
    bl_label = "Export selected GLB"

    def execute(self,context):
        s = settings(context)
        if context.mode!="OBJECT" or not any(obj.type=="MESH" for obj in context.selected_objects):
            self.report({"ERROR"},"Select the mesh parts in Object Mode first")
            return {"CANCELLED"}
        if not s.output.strip():
            self.report({"ERROR"},"Choose a builds folder")
            return {"CANCELLED"}
        base = Path(path(s.output))
        base.mkdir(parents=True,exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="edit-",dir=base))
        result = bpy.ops.export_scene.gltf(filepath=str(folder/"selection.glb"),export_format="GLB",
                                           use_selection=True,export_morph=True)
        if "FINISHED" in result:
            self.report({"INFO"},"Saved "+str(folder/"selection.glb"))
            s.status = "Saved "+folder.name+"/selection.glb"
        return result


class FORGE_OT_example(Operator):
    """Load the example with editable shapes calibrated to this particular model."""
    bl_idname = "forge.example"
    bl_label = "Load editable chai vendor"
    bl_options = {"REGISTER","UNDO"}

    def execute(self,context):
        if context.mode!="OBJECT":
            self.report({"ERROR"},"Switch to Object Mode")
            return {"CANCELLED"}
        source = ROOT/"docs"/"bazaar"/"vendor"/"lod0.glb"
        if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(source)):
            return {"CANCELLED"}
        objects = {o.name.split(".")[0]:o for o in context.selected_objects if o.type=="MESH"}
        head = objects["Head"]
        for part, obj in objects.items():
            obj.shape_key_add(name="Basis",from_mix=False)
            def add(label, deformation):
                key = obj.shape_key_add(name="Forge · "+label,from_mix=False)
                for v in obj.data.vertices:
                    x,y,z = v.co
                    key.data[v.index].co += Vector(deformation(x,-y,z))
                key.slider_min = -1.
                key.value = 0.

            def weight(radius):
                t = max(0.,1.-radius)
                return t*t*(3.-2.*t)

            if part=="Head":
                def face(x,d,z,width,h,center):
                    return weight((x/width)**2+((z-center)/h)**2)*min(1,max(0,d/.12))

                add("Nose depth",lambda x,d,z:(0,-.024*face(x,d,z,.086,.062,1.265),0))
                add("Smile",lambda x,d,z:(0,0,.018*face(x,d,z,.16,.066,1.205)*min(1,abs(x)/.065)))
                add("Eye spacing",lambda x,d,z:(.14*x*face(x,d,z,.175,.078,1.315),0,0))
                add("Turban height",lambda x,d,z:(0,0,.12*max(z-1.4,0)))
            elif part=="Torso":
                add("Arm spread",lambda x,d,z:(.22*x*weight(max(0,.41-abs(x))/.16),0,0))
                add("Hand length",lambda x,d,z:(0,0,-.045*weight((z-.46)/.2)*weight((.4-abs(x))/.12)))
            elif part=="Legs":
                add("Stance",lambda x,d,z:(.3*x*weight(z/.37),0,0))
        context.view_layer.objects.active = head
        settings(context).status = "Try Shape edits on each mesh"
        return {"FINISHED"}


class FORGE_PT_main(Panel):
    bl_label = "Forge3D Studio"
    bl_idname = "FORGE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Forge3D"

    def draw(self,context):
        s = settings(context)
        ui = self.layout
        ui.operator("forge.example",icon="OUTLINER_OB_ARMATURE")
        ui.prop(s,"batch")
        if not s.batch:
            ui.prop(s,"folder")
        ui.prop(s,"directory" if s.folder or s.batch else "source")
        ui.prop(s,"output")
        ui.prop(s,"route")
        ui.prop(s,"profile")
        ui.prop(s,"device")
        ui.prop(s,"height")
        if s.route in ("auto","views"):
            box = ui.box()
            box.label(text="Four views")
            box.prop(s,"grid")
            box.prop(s,"preset")
            if s.preset=="custom":
                box.prop(s,"layout")
                if not s.layout:
                    box.prop(s,"parts")
                box.prop(s,"character")
            box.prop(s,"metal")
        if s.route not in ("views","lathe"):
            ui.prop(s,"rig",text="Mesh rig")
            if s.profile in ("hero","npc"):
                ui.prop(s,"fingers")
        if s.route=="mesh" and not s.batch:
            ui.prop(s,"tatami")
            if s.tatami:
                ui.prop(s,"normal")
        if s.route=="lathe":
            ui.prop(s,"finish")
        if not s.batch and s.route not in ("mesh","views"):
            ui.prop(s,"mask")
        row = ui.row()
        row.enabled = RUNNING is None
        row.operator("forge.build",icon="PLAY")
        for i in range(0,len(s.status),34):
            ui.label(text=s.status[i:i+34])
        if s.last:
            row = ui.row(align=True)
            row.operator("forge.result",text="Folder").action="folder"
            if (Path(s.last)/"preview.html").is_file():
                row.operator("forge.result",text="Preview").action="preview"
            if RUNNING is None and any((Path(s.last)/file).is_file() for file in ("result.json","batch.json")):
                row = ui.row(align=True)
                row.prop(s,"level")
                row.operator("forge.result",text="Import LOD").action="load"
        tris = sum(len(obj.data.loops)-2*len(obj.data.polygons)
                   for obj in context.selected_objects if obj.type=="MESH")
        ui.label(text=f"Selected base mesh · {tris:,} tris")
        ui.operator("forge.save",icon="EXPORT")


class FORGE_PT_features(Panel):
    bl_label = "Shape edits"
    bl_parent_id = "FORGE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Forge3D"

    def draw(self,context):
        s = settings(context)
        ui = self.layout
        obj = context.active_object
        if obj and obj.type=="MESH" and obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks:
                if key.name.startswith("Forge · "):
                    ui.prop(key,"value",text=key.name[8:],slider=True)
        ui.label(text="Select vertices in Edit Mode")
        ui.prop(s,"feature")
        if s.feature=="Custom":
            ui.prop(s,"custom")
        if context.mode=="EDIT_MESH":
            ui.operator("mesh.separate",text="Detach selected faces").type="SELECTED"
        ui.operator("forge.region",text="Bind selection").action="bind"
        ui.prop(s,"soften")
        ui.prop(s,"offset")
        ui.prop(s,"scale")
        ui.operator("forge.region",text="Create shape key").action="edit"


class FORGE_PT_primitives(Panel):
    bl_label = "Procedural parts"
    bl_parent_id = "FORGE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Forge3D"

    def draw(self,context):
        s = settings(context)
        ui = self.layout
        for field in ("form","size","sides","color"):
            ui.prop(s,field)
        ui.operator("forge.add",icon="ADD")


def register():
    for cls in (StudioSettings,FORGE_OT_example,FORGE_OT_build,FORGE_OT_result,FORGE_OT_region,FORGE_OT_add,
                FORGE_OT_save,FORGE_PT_main,FORGE_PT_features,FORGE_PT_primitives):
        bpy.utils.register_class(cls)
    bpy.types.Scene.forge3d = PointerProperty(type=StudioSettings)


if __name__=="__main__":
    # Only the dedicated fresh session uses an empty scene.
    if HOST and "--factory-startup" in __import__("sys").argv:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    register()
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type=="VIEW_3D":
            area.spaces.active.show_region_ui = True
            area.spaces.active.shading.color_type = "TEXTURE"
            area.spaces.active.region_3d.view_distance = 4
            area.spaces.active.region_3d.view_location = (0,0,.75)
