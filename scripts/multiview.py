"""Convert aligned orthographic RGBA turnarounds into modular, textured game meshes."""
import argparse
from io import BytesIO
import json
from pathlib import Path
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

NAMES = ("front", "right", "back", "left")


class Views:
    """Normalize each subject by height. Looking from +X, front is on the left."""

    def __init__(self, path):
        if path.is_dir():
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
            result.append(ndi.distance_transform_edt(sample)-ndi.distance_transform_edt(~sample))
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


def hull(field, top, bottom):
    from skimage.measure import marching_cubes
    h,w,d = field.shape
    start, end = round(top*h), round(bottom*h)
    if end-start < 3:
        raise ValueError("Part too thin at this resolution")
    segment = field[start:end].copy()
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
    verts = np.column_stack([x-w/2,h-start-row,z-d/2])/h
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
        if not name.strip() or name in [p[0] for p in parts] or not start < end <= 1:
            raise ValueError("Use unique part names and increasing fractions from the top")
        parts.append((name,start,end))
        start = end
    if start!=1:
        raise ValueError("Last part must end at 1")
    return parts


def build(args):
    views = Views(args.source)
    parts = bands(args.parts)
    field = views.field(args.grid,args.rounding,args.character)
    args.out.mkdir(parents=True,exist_ok=True)
    levels = []
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        raw = [hull(field,start,end) for _,start,end in parts]
        weights = np.sqrt([len(f) for v,f in raw])
        budgets = np.floor(np.outer(weights/weights.sum(),np.array(args.budgets)/2)).astype(int)*2
        if budgets.min() < 24:
            raise ValueError("Increase triangle budget or reduce part count")
        for i, ((v,f),targets) in enumerate(zip(raw,budgets)):
            np.savez(tmp/f"input{i}.npz",v=v,f=f,targets=targets)
        subprocess.run([find_blender(args.blender),"-b","--factory-startup","--python-exit-code","1",
                        "-P",str(Path(__file__).with_name("views_blender.py")),"--",work],check=True)
        for level in range(3):
            models = {}
            for i,(name,_,_) in enumerate(parts):
                with np.load(tmp/f"input{i}-{level}.npz") as data:
                    points,faces = views.project(data["v"],data["n"],data["f"],args.character)
                points[:,:3] *= args.height
                # Distinct double precision corners can coincide after GLB float32 packing.
                a,b,c = points[:,:3].astype("<f4")[faces].transpose(1,0,2)
                keep = np.linalg.norm(np.cross(b-a,c-a),axis=1)>0
                if not keep.any():
                    raise ValueError(f"Part {name} collapsed at LOD{level}")
                used, indices = np.unique(faces[keep],return_inverse=True)
                models[name] = (points[used],indices.reshape(-1,3))
            atlas = views.atlas(args.size>>level)
            surface = material(atlas) if args.metal else None
            levels.append(export(args.out/f"lod{level}.glb",models,atlas,surface))
            if args.split:
                for i,(name,mesh) in enumerate(models.items()):
                    slug = re.sub(r"[^A-Za-z0-9_-]+","-",name)[:64]
                    export(args.out/f"{i+1:02}-{slug}-lod{level}.glb",{name:mesh},atlas,surface)
    summary = dict(method="Four-view silhouette loft",levels=levels)
    (args.out/"model.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(args.out,[l["triangles"] for l in levels])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="2x2 sheet or folder with front/right/back/left.png")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--height",type=float,default=1.,help="Height in meters")
    parser.add_argument("--grid",type=int,default=192)
    parser.add_argument("--rounding",type=float,default=.8)
    parser.add_argument("--size",type=int,choices=(512,1024,2048),default=1024)
    parser.add_argument("--parts",default="Body:1",help="Names and end fractions, e.g. Lid:0.25,Body:1")
    parser.add_argument("--budgets",type=int,nargs=3,default=[3200,1600,800])
    parser.add_argument("--character",action="store_true",help="Apply A-pose arm and torso occlusion rules")
    parser.add_argument("--metal",action="store_true",help="Estimate a mask for gold and silver artwork")
    parser.add_argument("--split",action="store_true",help="Also save standalone GLBs for each part")
    parser.add_argument("--blender",default="")
    args = parser.parse_args()
    a,b,c = args.budgets
    if not (32<=c<b<a<=16000 and 0<args.height<=100 and 64<=args.grid<=320 and 0<=args.rounding<=1.8):
        parser.error("Check descending budgets (32..16000), height (0..100), grid (64..320), rounding (0..1.8)")
    build(args)
