# Material studio

[Open the viewer](https://mehaalkhan3964.github.io/forge3d/) or [compare the low preset](https://mehaalkhan3964.github.io/forge3d/#low).

Use this path for an upright, round prop such as a lidded jar. Start with an RGBA cutout, a matching white-on-black mask, or local IS-Net weights. The silhouette controls the radii. Each detail level gets its own rings at the strongest profile changes. Both halves use the same cylindrical UV rectangle, with the same height mapping at every level.

- `--finish source` reuses the image and estimates the metallic mask from warm highlights. Lighting in the photo can remain visible. It cannot predict the unseen side.
- `--finish celestial` draws sapphire glaze, gold compass motifs, inlays and engraved bands.
- `--finish antique` generates crackled glaze and patinated brass. Both decorative styles use a fixed vertical layout designed for this jar. Edit [forge3d_finishes.py](../forge3d_finishes.py) for different proportions.

Run from the checkout with Blender available and the Python packages from requirements.txt. Each export needs a fresh output folder. These commands reuse the included mask.

```powershell
foreach ($f in @("celestial","antique","source")) {
    python forge3d.py examples/vessel.png --image-mask examples/vessel-mask.png --backend lathe --finish $f --name "Vessel_$f" --device low --tris 1200 --tex-size 512 --glb-lods --out "out/$f"
}
python forge3d.py examples/vessel.png --image-mask examples/vessel-mask.png --backend lathe --finish celestial --name Vessel_low --device low --glb-lods --out out/mobile
python examples/make_viewer.py out/celestial/export out/antique/export out/source/export out/mobile/export --reference examples/vessel.png --out out/Studio.html
```

Open Studio.html in a WebGL 2 browser. The comparison uses the actual GLB base color, tangent normals, occlusion, roughness and metallic channels with an approximate studio lighting shader. To add a First bake button, insert the original [vessel export](README.md) path `out/vessel/export` before `out/mobile/export`. Each input should have one static mesh, tangents, embedded PBR maps and the same LOD count.

The direct ring path is opt-in and produces closed ends, including for a vessel that looks open in the photo. It is a poor fit for handles, nonround forms, angled views and characters. Use the standard pipeline for those meshes. The finish path uses the prop exporter, skips general retopology, baking, rigging and source-mesh visual QA, and records that QA as SKIPPED. General pipeline style and remeshing settings do not apply. `--rig off` omits the simple collider.

## Checks and budgets

The Blender bridge checks edge connectivity, orientation, positive volume, triangle counts and triangle areas. See `export/geometry_report.json` and `export/mobile_report.json`. Profile overlap is the sum of the smaller sampled radii divided by the sum of the larger radii, before and after ring simplification. It excludes angular faceting, texture appearance and hidden surfaces. The texture estimates include all three mipmapped maps assuming ASTC 4×4 normals and 6×6 color and masks. Profile real frame times and texture residency on your target phones.

| Sample | LOD triangles | LOD vertices | Maps | Estimated ASTC |
|---|---|---|---|---|
| Close-up | 1196 / 572 / 284 | 832 / 476 / 262 | 512 px | 0.64 MiB |
| Low preset | 236 / 124 / 56 | 234 / 136 / 68 | 256 px | 0.16 MiB |

The low preset is intended for small or distant props. Review transitions at actual game distances. Each stand-alone GLB embeds its maps, so avoid shipping three copies when your engine can share them. Unity users can import the canonical FBX plus the textures and manifest instead.

## Refresh GitHub Pages

The site uses `docs/index.html` for both hosted and standalone builds. After generating the four samples above and the [first bake](README.md), update the hosted files from the repository root.

```sh
python examples/make_viewer.py out/celestial/export out/antique/export out/source/export out/vessel/export out/mobile/export --reference examples/vessel.png --web
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Visit [the local preview](http://127.0.0.1:8000/). The hosted viewer loads the selected LOD0 GLB for its textures. Commit the matching scene.js and GLB files together because the material offsets depend on the exact binary export. For a local file that opens without a server, use `--out out/Studio.html` instead of `--web`.
