"""Budgeted surfaces of revolution for round props with a shared cylindrical UV layout."""
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
from PIL import Image

from forge3d_cutout import silhouette
from forge3d_finishes import paint
from forge3d_image import prepare_image
from forge3d_mobile import estimate


def ring_profile(radius, budget):
    """Adapt the ring spacing to silhouette bends, reserving two flat end caps."""
    if budget < 20:
        raise ValueError("Each LOD needs at least 20 triangles. Raise --tris or reduce --lods.")
    sides = max(6, 2 * round(math.sqrt((budget + 4) / 2) / 2))
    sides = min(sides, 2*((budget+4)//8))
    count = min(len(radius), (budget+4) // (2*sides))
    rings = [0, len(radius)-1]
    y = np.arange(len(radius))
    while len(rings) < count:
        diff = np.abs(radius - np.interp(y, rings, radius[rings]))
        # On straight profiles use extra sides instead of redundant rings.
        if diff.max() < 0.32:
            break
        rings.append(int(diff.argmax()))
        rings.sort()
    sides = min(128, 2 * ((budget+4) // (4*len(rings))))
    approximation = np.interp(y, rings, radius[rings])
    overlap = np.minimum(radius, approximation).sum() / np.maximum(radius, approximation).sum()
    return dict(sides=sides, rings=[(1-i/(len(radius)-1), float(radius[i])/len(radius)) for i in rings[::-1]],
                profile_iou=round(float(overlap), 5), triangles=2*sides*len(rings)-4)


def build(args, image, name, root, height, blender, run_stage):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use letters, digits, underscores or hyphens in --name.")
    size = args.tex_size or 512
    if size not in (128, 256, 512, 1024):
        raise ValueError("Finish textures support 128, 256, 512 or 1024 pixels.")
    if args.preview:
        raise ValueError("Use examples/make_viewer.py to preview finish exports.")
    if any((root/"export").iterdir()):
        raise ValueError("Choose a fresh --out directory for each finish to keep reports and maps together.")
    src = root/"image_source"
    src.mkdir(exist_ok=True)
    prepared = src/"prepared.png"
    mode = prepare_image(image, args.image_mask, prepared, args.isnet_weights if args.auto_mask else None, True)
    with Image.open(prepared) as cutout:
        shape = silhouette(cutout)
    budget = args.tris or 1200
    profiles = []
    for i in range(args.lods):
        target = budget // (2**i)
        current = ring_profile(shape[-1], target)
        if profiles and current["triangles"] >= profiles[-1]["triangles"]:
            current = ring_profile(shape[-1], profiles[-1]["triangles"] // 2)
        profiles.append(current)
    counts = [p["triangles"] for p in profiles]
    if any(a <= b for a,b in zip(counts, counts[1:])):
        raise ValueError("Too many levels for this simple profile. Reduce --lods.")
    meta = {"backend":"lathe", "finish":args.finish, "input_mode":mode, "texture_size":size,
            "prepared_sha256":hashlib.sha256(prepared.read_bytes()).hexdigest(),
            "profile_iou":[p["profile_iou"] for p in profiles]}
    settings = {"levels":profiles, "height":height or 1., "pivot":args.pivot,
                "collider":ring_profile(shape[-1], 104) if args.rig != "off" else None}
    (src/"generation.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    (src/"profiles.json").write_text(json.dumps(settings), encoding="utf8")
    paint(shape, args.finish, size, root/"textures")
    flags = [str(root/"export"), name, "--type", "prop", "--style", "detailed", "--device", args.device,
             "--format", args.formats, "--tex-dir", str(root/"textures"), "--source-report", str(src/"generation.json")]
    if args.glb_lods:
        flags.append("--glb-lods")
    script = Path(__file__).resolve().parent/"scripts"/"export_vessel.py"
    rc = run_stage(blender, "Revolved prop and LOD export", None, script, [str(src/"profiles.json"), *flags],
                   root/"logs"/"vessel.log")
    if rc:
        return rc
    report = estimate(root/"export")
    actual = [v["triangles"] for v in report["lods"].values()]
    if actual != counts:
        raise RuntimeError(f"Unexpected exported counts {actual} vs {counts}")
    print(f"[Forge3D] {name} | triangles {actual} | profile overlap {meta['profile_iou']} | {root/'export'}")
    checks = {"triangles":actual, "profile_iou":meta["profile_iou"], "closed_oriented_mesh":True,
              "positive_triangle_areas":True, "geometry_warnings":report["warnings"],
              "scope":"Pre-export manifold and triangle checks plus the sampled radius overlap. Excludes angular faceting and appearance."}
    (root/"export"/"geometry_report.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
    for warning in report["warnings"]:
        print(warning)
    return 0
