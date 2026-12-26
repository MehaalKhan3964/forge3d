"""Host Python entry point used by the Blender UI. Runs a single local conversion."""
import json
import os
from pathlib import Path
import sys

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forge3d


def is_sheet(source):
    """A centered subject spanning the tile boundary is not a turnaround."""
    with Image.open(source) as image:
        if image.width % 2 or image.height % 2:
            return False
        image.thumbnail((640,640))
        mask = np.asarray(image.convert("RGBA"))[:,:,3] >= 128
    h,w = mask.shape
    y,x = h//2,w//2
    if min(x,y)<6 or mask[y].mean()>.03 or mask[:,x].mean()>.03:
        return False
    return all(tile.sum()>=30 for half in np.array_split(mask,2) for tile in np.array_split(half,2,axis=1))


def plan(job, out):
    source = Path(job["source"]).absolute()
    route = job["route"]
    profile = job["profile"]
    if not source.exists():
        raise ValueError(f"Missing input {source.name}")
    if route=="auto":
        if source.is_dir():
            route = "views"
        elif source.suffix.lower() in (".glb",".gltf",".fbx",".obj"):
            route = "mesh"
        elif is_sheet(source):
            route = "views"
        elif os.getenv("FORGE3D_SPAR3D_DIR") and os.getenv("FORGE3D_SPAR3D_WEIGHTS"):
            route = "spar3d"
        elif os.getenv("FORGE3D_TRIPOSR_DIR"):
            route = "triposr"
        else:
            raise ValueError("Single image detected. Configure a neural backend or choose Turned prop for a round object.")
    args = [str(source),"--out",str(out),"--blender",job["blender"],
            "--profile",profile,"--device",job["device"]]
    if job.get("height"):
        args += ["--height",str(job["height"])]
    if route=="views":
        args = ["multiview",*args,"--preview","--split","--grid",str(job["grid"])]
        if job.get("layout"):
            args += ["--layout",job["layout"]]
        elif job.get("parts"):
            args += ["--parts",job["parts"]]
        if job.get("character"):
            args.append("--character")
        if job.get("metal"):
            args.append("--metal")
    else:
        args += ["--glb-lods","--rig",job["rig"]]
        if route!="mesh":
            args += ["--backend",route]
            if job.get("mask"):
                args += ["--image-mask",job["mask"]]
            if route=="lathe":
                if profile!="prop":
                    raise ValueError("Turned prop uses the prop profile")
                args += ["--finish",job["finish"]]
            if route=="spar3d":
                args.append("--low-vram")
        if job.get("fingers") and profile in ("hero","npc") and job["rig"]!="off":
            args += ["--with-fingers"]
    return args


def convert(job, path):
    args = plan(job,path.parent)
    print("Running",args,flush=True)
    if job.get("tatami"):
        if args[0]=="multiview" or "--backend" in args:
            raise ValueError("Apply Tatami maps to a UV-matched mesh only.")
        from comfyui_forge3d.packing import pack_material
        target = path.parent/"tatami"
        pack_material(Path(job["tatami"]),target,256 if job["device"]=="low" else 1024,job["normal"])
        args += ["--trim-dir",str(target)]
    result = forge3d.main(args)
    if result:
        return result
    if args[0]=="multiview":
        files = [path.parent/f"lod{i}.glb" for i in range(3)]
    else:
        folder = path.parent/"export"
        manifest = json.loads((folder/"asset_manifest.json").read_text(encoding="utf8"))
        glbs = manifest["exports"]["glb_by_lod"]
        files = [folder/glbs[name] for name in sorted(glbs)]
    if not files or not all(f.is_file() for f in files):
        raise RuntimeError("Conversion completed without an importable GLB")
    (path.parent/"result.json").write_text(json.dumps([f.name if args[0]=="multiview"
                                                     else "export/"+f.name for f in files]),encoding="utf8")
    return 0


def batch_inputs(folder):
    """One file or four-view subfolder per asset. Never scan nested exports."""
    if not folder.is_dir():
        raise ValueError("Pick a batch folder")
    inputs = []
    for item in sorted(folder.iterdir()):
        if item.is_dir() and (item/"front.png").is_file():
            inputs.append(item)
        elif item.is_file() and item.suffix.lower() in (".png",".webp",".jpg",".jpeg",".obj",".glb",".gltf",".fbx"):
            inputs.append(item)
    if not inputs:
        raise ValueError("No input files or view folders found")
    return inputs


def run(path):
    job = json.loads(path.read_text(encoding="utf8"))
    if not job.get("batch"):
        return convert(job,path)
    if job.get("mask") or job.get("tatami"):
        raise ValueError("Use single builds for an external mask or matching Tatami maps")
    inputs = batch_inputs(Path(job["source"]))
    records = []
    for i,source in enumerate(inputs,1):
        dest = path.parent/f"asset-{i:03}"
        dest.mkdir()
        item = dict(job,source=str(source),batch=False)
        spec = dest/"job.json"
        spec.write_text(json.dumps(item,indent=2),encoding="utf8")
        entry = dict(source=source.name,folder=dest.name)
        print(f"[{i}/{len(inputs)}] {source.name}",flush=True)
        try:
            code = convert(item,spec)
            if code:
                raise RuntimeError(f"Conversion exited with code {code}")
            entry["files"] = json.loads((dest/"result.json").read_text(encoding="utf8"))
        except (ValueError,OSError,RuntimeError,SystemExit) as exc:
            entry["error"] = str(exc)
            print(f"Skipped {source.name}: {exc}",flush=True)
        records.append(entry)
        (path.parent/"batch.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    if not any("files" in r for r in records):
        raise ValueError("No successful conversions. See batch.json and build.log")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(run(Path(sys.argv[1])))
    except (OSError,RuntimeError,ValueError) as error:
        print(error,file=sys.stderr)
        raise SystemExit(1)
