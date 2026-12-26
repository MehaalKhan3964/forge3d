"""Convert aligned orthographic RGBA turnarounds into modular, textured game meshes."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forge3d import find_blender
from forge3d_mobile import mip_bytes
from scripts.view_bake import bake, depth_maps, overlap, scores

NAMES = ("front", "right", "back", "left")


class Views:
    """Normalize each subject by height. Looking from +X, front is on the left."""

    def __init__(self, path):
        if path.is_dir():
            missing = [n+".png" for n in NAMES if not (path/(n+".png")).is_file()]
            if missing:
                raise ValueError("Missing view files: "+", ".join(missing))
            images = [Image.open(path / (name + ".png")).convert("RGBA") for name in NAMES]
        else:
            image = Image.open(path).convert("RGBA")
            w, h = image.size
            if w % 2 or h % 2:
                raise ValueError("Use an even-width, even-height 2 by 2 sheet")
            images = [image.crop((x, y, x+w//2, y+h//2)) for y in (0, h//2) for x in (0, w//2)]
        self.images = []
        self.masks = []
        for name, image in zip(NAMES, images):
            rgba = np.asarray(image)
            labels, n = ndi.label(rgba[:,:,3] >= 128)
            if not n or labels.min() > 0:
                raise ValueError(f"{name} needs a subject and transparent margins")
            sizes = np.bincount(labels.ravel())[1:]
            mask = labels == 1+sizes.argmax()
            if sizes.sum() > sizes.max()*1.05:
                raise ValueError(f"{name} contains multiple subjects. Supply one connected silhouette.")
            box = ndi.find_objects(mask,1)[0]
            mask = mask[box]
            if min(mask.shape) < 6:
                raise ValueError(f"Insufficient resolution in {name}")
            nearest = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
            self.images.append(rgba[box][tuple(nearest)][:,:,:3])
            self.masks.append(mask)
        aspect = np.array([w/h for h,w in (m.shape for m in self.masks)])
        if np.max(np.abs(np.log(aspect[:2]/aspect[2:]))) > .35:
            raise ValueError("Opposite views disagree in aspect ratio. Check view order.")
        self.width, self.depth = (aspect[:2]+aspect[2:])/2
        self.quality = {}
        for i in (0,1):
            ref = np.asarray(Image.fromarray(self.masks[i]).resize((256,256)))
            other = np.asarray(Image.fromarray(self.masks[i+2][:,::-1]).resize((256,256)))
            self.quality[NAMES[i]+"_"+NAMES[i+2]] = round(overlap(ref,other),4)

    def atlas(self, size):
        canvas = Image.new("RGB", (size,size))
        half = size//2
        for i, image in enumerate(self.images):
            canvas.paste(Image.fromarray(image).resize((half,half),Image.Resampling.LANCZOS),
                         (i%2*half,i//2*half))
        return canvas

    def sections(self, axis, count, height):
        result = []
        for i in (axis, axis+2):
            mask = self.masks[i]
            if i in (1,2):
                mask = mask[:,::-1]
            im = Image.fromarray(mask.astype("uint8")*255)
            sample = np.asarray(im.resize((count,height), Image.Resampling.BILINEAR)) > 100
            # The tight crop can leave a completely filled rectangle. Include its exterior.
            inside = ndi.distance_transform_edt(np.pad(sample,1))[1:-1,1:-1]
            result.append(inside-ndi.distance_transform_edt(~sample))
        return (result[0]+result[1])*.5

    def field(self, resolution, rounding, character=False):
        # Intersect the two pairs of opposing silhouette constraints in X/Y and Z/Y.
        h = int(resolution/max(1,self.width,self.depth))
        w, d = round(h*self.width), round(h*self.depth)
        if min(w,h,d) < 8:
            raise ValueError("Thin silhouette. Increase --grid or use a thicker input.")
        x = self.sections(0,w,h)
        z = self.sections(1,d,h)
        field = np.empty((h,w,d), np.float32)
        for row in range(h):
            a, b = x[row,:,None], z[row,None,:]
            # A smooth intersection preserves the four outlines but softens boxy corners.
            radius = max(.1,min(a.max(),b.max())*rounding)
            field[row] = np.minimum(a,b)-np.maximum(0,radius-np.abs(a-b))**2/(4*radius)
            if character and .34 < row/h < .76:
                # Arms run separately from the waist in a standing A-pose.
                # Limit their depth using their front-view width, not the full torso.
                runs = np.flatnonzero(np.diff(np.r_[False,x[row]>0,False]))
                for lo,hi in runs.reshape(-1,2):
                    if lo < w/2 < hi:
                        if row/h > .55:
                            # The scarf in profile protrudes over only part of the tunic.
                            radius = np.interp(row/h,[.55,.66,.745,.76],[.12,.14,.145,.13])*h
                            limit = np.hypot((np.arange(lo,hi)[:,None]-w/2)*.72,
                                             np.arange(d)[None,:]-d*.52)
                            field[row,lo:hi] = np.minimum(field[row,lo:hi],radius-limit)
                        continue
                    radius = (hi-lo)/2
                    center = (hi+lo-1)/2
                    span = np.hypot(np.arange(lo,hi)[:,None]-center,
                                    (np.arange(d)[None,:]-d*.47)*.94)
                    field[row,lo:hi] = np.minimum(field[row,lo:hi],radius-span)
        return ndi.gaussian_filter(field,1.1 if character else .85)

    def project(self, xyz, normals, faces, character=False):
        # Assign each triangle to one camera. Split UV seams while preserving smooth normals.
        center = normals[faces].mean(1)
        camera = np.argmax(center[:,[2,0,2,0]]*[1, .84,-1,-.84],axis=1)
        if character:
            x,y,z = xyz[faces].mean(1).T
            # Profiles occlude both vest and sash. Don't paint a second hand on the waist.
            front_back = np.where(z>-.008,0,2)
            camera = np.where((y>.22)&(y<.67),front_back,camera)
            camera = np.where((y>.67)&(z>.067),0,camera)
            camera = np.where((y>.67)&(z<=.067)&(z>-.092),np.where(x>0,1,3),camera)
            camera = np.where((y>.67)&(z<-.092),2,camera)
        key = faces*4+camera[:,None]
        unique, ids = np.unique(key,return_inverse=True)
        vi, view = divmod(unique,4)
        x,y,z = xyz[vi].T
        u = np.choose(view,[x/self.width,-z/self.depth,-x/self.width,z/self.depth])+.5
        if character:
            # Pull projected borders slightly inward to account for mismatched sleeve widths.
            u = np.where((view%2==0)&(y>.23)&(y<.66),.5+(u-.5)*.984,u)
            u = np.where((y>.23)&(y<.333)&(np.abs(x)<.216),np.clip(u,.285,.715),u)
            cheek = (y>.665)&(y<.84)
            u = np.where(cheek&(view==0),np.clip(u,.351,.649),u)
            u = np.where(cheek&(view==1),.55-z*1.75,u)
            u = np.where(cheek&(view==3),.45+z*1.75,u)
        return compose(xyz[vi],normals[vi],ids.reshape(-1,3),view,u,1-y)


def compose(xyz, normals, faces, view, u, v):
    # Two texels of guard at the 256 px level prevent bleeding between cameras.
    uv = np.clip(np.column_stack([u,v]),.016,.984)
    uv = (uv + np.column_stack([view%2,view//2]))*.5
    return np.column_stack([xyz,normals,uv]), faces


def hull(field, bounds):
    from skimage.measure import marching_cubes
    h,w,d = field.shape
    start, left, rear = (s.start for s in bounds)
    segment = field[bounds].copy()
    labels, n = ndi.label(segment > 0)
    sizes = np.bincount(labels.ravel())
    if not n or sizes[1:].max() < 20:
        raise ValueError("No shared volume. Check masks and orientations.")
    segment[sizes[labels]<12] = -1
    # Mirror the boundary field to end each part precisely on its shared cut plane.
    padded = np.pad(segment,1,mode="edge")
    for axis in range(3):
        for index in (0,-1):
            sl = [slice(None)]*3
            sl[axis] = index
            padded[tuple(sl)] = -np.maximum(.001,np.abs(padded[tuple(sl)]))
    v,f,_,_ = marching_cubes(padded,level=0,allow_degenerate=False)
    row,x,z = v.T-.5
    verts = np.column_stack([x+left-w/2,h-start-row,z+rear-d/2])/h
    a,b,c = verts[f].transpose(1,0,2)
    if np.sum(np.cross(b-a,c-a)*a) < 0:
        f = f[:,::-1]
    return np.ascontiguousarray(verts,dtype="<f4"), np.ascontiguousarray(f,dtype="<i4")


def png(image):
    out = BytesIO()
    image.save(out,format="PNG")
    return out.getvalue()


def export(path, parts, color, surface=None):
    """One shared atlas, independent named nodes in assembly coordinates."""
    data = bytearray()
    nodes, meshes, buffers, accessors = [], [], [], []
    pbr = dict(baseColorTexture={"index":0},metallicFactor=0,roughnessFactor=.82)
    doc = {"asset":{"version":"2.0","generator":"Forge3D"},"scene":0,
           "scenes":[{"nodes":list(range(len(parts)))}],"nodes":nodes,"meshes":meshes,
           "materials":[{"pbrMetallicRoughness":pbr}],"images":[],"textures":[],
           "accessors":accessors,"bufferViews":buffers}

    def append(raw):
        data.extend(b"\0"*(-len(data)%4))
        buffers.append(dict(buffer=0,byteOffset=len(data),byteLength=len(raw)))
        data.extend(raw)
        return len(buffers)-1

    stats = []
    for name,(points,faces) in parts.items():
        if (len(points)>=65536 or not np.isfinite(points).all() or faces.min()<0
                or faces.max()>=len(points) or not len(faces)):
            raise ValueError(f"Invalid mobile mesh for {name}")
        first = len(accessors)
        for i, arr in enumerate((points[:,:3],points[:,3:6],points[:,6:],faces.ravel())):
            arr = arr.astype("<u2" if i==3 else "<f4")
            acc = dict(bufferView=append(arr.tobytes()),componentType=5123 if i==3 else 5126,
                       count=len(arr),type=["VEC3","VEC3","VEC2","SCALAR"][i])
            if i==0:
                acc.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
            accessors.append(acc)
        nodes.append({"name":name,"mesh":len(meshes)})
        meshes.append({"name":name,"primitives":[{"material":0,"indices":first+3,
                       "attributes":{"POSITION":first,"NORMAL":first+1,"TEXCOORD_0":first+2}}]})
        stats.append(dict(name=name,vertices=len(points),triangles=len(faces)))
    for i, image in enumerate([color,surface] if surface else [color]):
        doc["images"].append({"bufferView":append(png(image)),"mimeType":"image/png"})
        doc["textures"].append({"source":i})
    if surface:
        pbr.update(metallicRoughnessTexture={"index":1},metallicFactor=1,roughnessFactor=1)
    doc["buffers"]=[{"byteLength":len(data)}]
    data.extend(b"\0"*(-len(data)%4))
    header=json.dumps(doc,separators=(",",":")).encode()
    header+=b" "*(-len(header)%4)
    path.write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(header)+len(data),len(header),b"JSON")
                     +header+struct.pack("<I4s",len(data),b"BIN\0")+data)
    return dict(parts=stats,vertices=sum(p["vertices"] for p in stats),
                triangles=sum(p["triangles"] for p in stats),size=color.width,bytes=path.stat().st_size)


def material(atlas):
    red,green,blue = np.asarray(atlas).transpose(2,0,1).astype(float)
    metal = ((red>green*1.12)&(green>1.32*blue)&(green>red*.49))|((blue>=green)&(blue>100))
    mask = np.zeros((*red.shape,3),dtype=np.uint8)
    mask[:,:,1] = np.where(metal,94,132)
    mask[:,:,2] = np.where(metal,196,14)
    return Image.fromarray(mask).resize((atlas.width//2,)*2,Image.Resampling.LANCZOS)


def bands(spec):
    parts = []
    start = 0.
    for item in spec.split(","):
        name, end = item.rsplit(":",1)
        end = float(end)
        name = name.strip()
        if not name or name in [p[0] for p in parts] or not start < end <= 1:
            raise ValueError("Use unique part names and increasing fractions from the top")
        parts.append((name,start,end))
        start = end
    if start!=1:
        raise ValueError("Last part must end at 1")
    return parts


def regions(shape, spec=None, layout=None):
    """Partition one grid. Both sides of a cut share a grid plane and origin."""
    root = tuple(slice(0, size) for size in shape)
    boxes = {}

    def add(name, box):
        name = name.strip()
        if not name or name in boxes:
            raise ValueError("Every part needs a unique name")
        if any(s.stop-s.start < 3 for s in box):
            raise ValueError(f"{name} is too thin at this resolution. Increase --grid.")
        boxes[name] = box

    def split(node, box):
        if isinstance(node, str):
            add(node, box)
            return
        if not isinstance(node, dict) or set(node) != {"axis","at","first","second"}:
            raise ValueError("Use a part name or a split with axis, at, first and second")
        if node["axis"] not in ("x","y","z"):
            raise ValueError("Use x (left to right), y (top to bottom), or z (back to front)")
        axis = "yxz".index(node["axis"])
        start, end = box[axis].start, box[axis].stop
        fraction = node["at"]
        if not isinstance(fraction, (int,float)) or not 0 < fraction < 1:
            raise ValueError("Each cut fraction must be between 0 and 1")
        mid = start + round(fraction*(end-start))
        for key, section in (("first",slice(start,mid)), ("second",slice(mid,end))):
            child = list(box)
            child[axis] = section
            split(node[key], tuple(child))

    if layout is not None:
        split(layout, root)
    else:
        for name, start, end in bands(spec or "Body:1"):
            add(name, (slice(round(start*shape[0]),round(end*shape[0])), *root[1:]))
    return boxes


def allocate(counts, limits):
    # Reserve a minimum before proportional allocation so small fittings survive.
    weights = np.sqrt(np.asarray(counts, dtype=float))
    remaining = np.asarray(limits) - 24*len(counts)
    if remaining.min() < 0:
        raise ValueError("Allow at least 24 triangles per part or reduce the number of parts")
    return 24 + np.floor(np.outer(weights/weights.sum(), remaining/2)).astype(int)*2


def load_part(path, views, character, height):
    with np.load(path) as data:
        v, n, f = data["v"], data["n"], data["f"]
        # A disconnected sliver can collapse to two opposite triangles sharing
        # the same vertices. Remove both sides before splitting the UV seams.
        _, inverse, counts = np.unique(np.sort(f,axis=1),axis=0,return_inverse=True,return_counts=True)
        valid = counts[inverse.ravel()]==1
        f = f[valid]
        if not len(f):
            raise ValueError(f"All faces collapsed for {path.stem}. Check part boundaries.")
        if "uv" in data:
            # Split only UV seams. Two different source vertices can occupy the same point.
            uv = data["uv"].reshape(-1,3,2)[valid].reshape(-1,2)
            keys = np.column_stack([f.ravel(), uv])
            unique, indices = np.unique(keys, axis=0, return_inverse=True)
            vi = unique[:,0].astype(int)
            points = np.column_stack([v[vi], n[vi], unique[:,1:]])
            faces = indices.reshape(-1,3)
        else:
            points, faces = views.project(v, n, f, character)
    a,b,c = (points[:,:3]*height).astype("<f4")[faces].transpose(1,0,2)
    keep = np.linalg.norm(np.cross(b-a,c-a),axis=1)>0
    if not keep.any():
        raise ValueError(f"All triangles collapsed for {path.stem}")
    used, indices = np.unique(faces[keep],return_inverse=True)
    if not np.allclose(np.linalg.norm(points[used,3:6],axis=1),1,atol=.001):
        raise ValueError(f"Invalid normals for {path.stem}. Adjust cuts or increase triangle budgets.")
    return points[used], indices.reshape(-1,3)


def build(args):
    views = Views(args.source)
    layout = json.loads(args.layout.read_text(encoding="utf8")) if args.layout else None
    if args.layout and layout is None:
        raise ValueError("Empty layout")
    field = views.field(args.grid,args.rounding,args.character)
    boxes = regions(field.shape, args.parts, layout)
    print("Opposite mask IoU",views.quality)
    if min(views.quality.values()) < .8:
        print("Warning: opposing outlines disagree. Check view order, pose and perspective.")
    if args.check:
        print("Grid (Y, X, Z)",field.shape)
        for name,box in boxes.items():
            if not np.any(field[box]>0):
                raise ValueError(f"No shared volume in {name}")
            print(name, field[box].shape)
        return
    if args.split and len(boxes) == 1:
        print("Only one part. Standalone files will contain the entire model.")
    if args.out is None:
        raise ValueError("Specify --out for a build")
    if args.out.exists() and not args.out.is_dir():
        raise ValueError("Expected a directory for --out")
    blender = find_blender(args.blender)
    fusion = args.projection == "fused"
    levels = []
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        staged = tmp/"output"
        staged.mkdir()
        raw = []
        for name, region in boxes.items():
            try:
                raw.append(hull(field,region))
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        del field
        budgets = allocate([len(f) for v,f in raw], args.budgets)
        for i, ((v,f),targets) in enumerate(zip(raw,budgets)):
            np.savez(tmp/f"input{i}.npz",v=v,f=f,targets=targets)
        del raw
        subprocess.run([blender,"-b","--factory-startup","--python-exit-code","1",
                        "-P",str(Path(__file__).with_name("views_blender.py")),"--",
                        str(args.size if fusion else 0),work],check=True)
        for level in range(3):
            models = {name:load_part(tmp/f"input{i}-{level}.npz",views,args.character,args.height)
                      for i,name in enumerate(boxes)}
            size = max(128, args.size >> level)
            depths = depth_maps(models, views)
            fit = scores(depths, views)
            print(f"LOD{level} silhouette IoU",fit)
            if min(fit.values()) < args.min_iou:
                raise ValueError(f"LOD{level} silhouette below --min-iou. Previous export kept.")
            if fusion:
                atlas, coverage = bake(models,views,depths,size,args.character)
            else:
                atlas, coverage = views.atlas(size), None
            surface = material(atlas) if args.metal else None
            for points,faces in models.values():
                points[:,:3] *= args.height
            record = export(staged/f"lod{level}.glb",models,atlas,surface)
            maps = [size, size//2] if args.metal else [size]
            record.update(silhouetteIoU=fit, atlasCoverage=coverage,
                          triangleLimit=args.budgets[level],
                          estimatedAstc6x6Bytes=sum(mip_bytes(s,s,6) for s in maps),
                          geometryBytes=record["vertices"]*32+record["triangles"]*6)
            levels.append(record)
            if args.split:
                for i,(name,mesh) in enumerate(models.items()):
                    slug = re.sub(r"[^A-Za-z0-9_-]+","-",name)[:64]
                    export(staged/f"{i+1:02}-{slug}-lod{level}.glb",{name:mesh},atlas,surface)
        summary = dict(method="Four-view silhouette loft",projection=args.projection,
                       profile=args.profile, device=args.device, height=args.height, oppositeIoU=views.quality,
                       levels=levels)
        (staged/"model.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
        if args.preview:
            from scripts.view_preview import write_preview
            write_preview(staged,views,summary)
        # All levels must pass before replacing any existing assets.
        args.out.mkdir(parents=True,exist_ok=True)
        for path in staged.iterdir():
            shutil.copyfile(path,args.out/path.name)
    print(args.out,[l["triangles"] for l in levels])


def main(argv=None):
    config = json.loads((ROOT/"config/budgets.json").read_text(encoding="utf8"))
    profiles = config["profiles"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="2x2 sheet or folder with front/right/back/left.png")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true",help="Check masks and part layout without Blender")
    parser.add_argument("--profile",choices=sorted(profiles),help="Use repository triangle and texture targets")
    parser.add_argument("--device",choices=("default","low"),default="default")
    parser.add_argument("--height",type=float,help="Height in meters")
    parser.add_argument("--grid",type=int,default=192)
    parser.add_argument("--rounding",type=float,default=.8)
    parser.add_argument("--size",type=int,choices=(512,1024,2048))
    cuts = parser.add_mutually_exclusive_group()
    cuts.add_argument("--parts",help="Names and end fractions from the top, e.g. Lid:0.25,Body:1")
    cuts.add_argument("--layout",type=Path,help="JSON tree of cuts across X, Y or Z")
    parser.add_argument("--budgets",type=int,nargs=3)
    parser.add_argument("--min-iou",type=float,default=0,help="Reject any silhouette score below this value")
    parser.add_argument("--projection",choices=("direct","fused"),help="Use direct UVs or bake visible views")
    parser.add_argument("--character",action="store_true",help="Apply A-pose arm and torso occlusion rules")
    parser.add_argument("--metal",action="store_true",help="Estimate a mask for gold and silver artwork")
    parser.add_argument("--split",action="store_true",help="Also save standalone GLBs for each part")
    parser.add_argument("--preview",action="store_true",help="Create a standalone interactive preview.html")
    parser.add_argument("--blender",default="")
    args = parser.parse_args(argv)
    profile = profiles.get(args.profile,{})
    if args.device == "low":
        target = config["devices"]["low"][args.profile or "prop"]
        if args.budgets is None:
            args.budgets = [target["tris"] >> i for i in range(3)]
        args.size = args.size or target["tex_size"]
    if args.height is None:
        args.height = profile.get("default_height_m") or 1.
    if args.budgets is None:
        args.budgets = [profile.get(f"lod{i}_max_tris",n) for i,n in enumerate((3200,1600,800))]
    args.size = args.size or profile.get("texture_size",1024)
    args.projection = args.projection or "fused"
    a,b,c = args.budgets
    if not (32<=c<b<a<=16000 and 0<args.height<=100 and 64<=args.grid<=320
            and 0<=args.rounding<=1.8 and 0<=args.min_iou<=1):
        parser.error("Check descending budgets (32..16000), height (0..100), grid (64..320), rounding (0..1.8) and IoU (0..1)")
    try:
        build(args)
    except ModuleNotFoundError as exc:
        if exc.name != "skimage":
            raise
        parser.error("Install the optional dependency with python -m pip install scikit-image")
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
