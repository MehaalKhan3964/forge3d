# Forge3D

Blender tools for building mobile game assets from meshes and images. Set a triangle budget, bake the surface detail, and export FBX or GLB with up to four levels of detail.

[**Multi-view gallery**](https://mehaalkhan3964.github.io/forge3d/bazaar/) &nbsp; · &nbsp; [Material studio](https://mehaalkhan3964.github.io/forge3d/) &nbsp; · &nbsp; [Low-end demo](https://mehaalkhan3964.github.io/forge3d/#low) &nbsp; · &nbsp; [Quick start](#quick-start) &nbsp; · &nbsp; [Unity importer](unity_package/)

## Forge3D Studio

[Open the Blender guide](examples/STUDIO_GUI.md) · [Example part layout](examples/standing-parts.json)

Run `python forge3d.py studio` or double-click **Forge3D-Studio.cmd** on Windows after [setup](#quick-start). In Blender’s Forge3D sidebar, pick **Load editable chai vendor** and change the nose, smile or stance. For your own assets, convert a file or folder first, then edit regions, add procedural parts and export the selection as GLB.

## Old Bazaar

[![Four exported 3D models. A chai vendor, a sun talwar, a two-storey chai shop and a lotus kettle.](docs/media/bazaar.png)](https://mehaalkhan3964.github.io/forge3d/bazaar/)

Pick a drawing to match its camera angle. Try **Explode** to see where pieces meet. Use **Part** to isolate and download the vendor’s head, the blade, the shop awning or the kettle lid. Each GLB keeps the part in its assembled position.

| Asset | Parts | LOD0 triangles | LOD1 | LOD2 |
|:--|--:|--:|--:|--:|
| [Chai vendor](https://mehaalkhan3964.github.io/forge3d/bazaar/#vendor) | 3 | 3,498 | 1,798 | 798 |
| [Vendor · Mobile](https://mehaalkhan3964.github.io/forge3d/bazaar/#mobile) | 6 | 1,194 | 594 | 292 |
| [Sun talwar](https://mehaalkhan3964.github.io/forge3d/bazaar/#talwar) | 4 | 1,992 | 992 | 440 |
| [Chai shop](https://mehaalkhan3964.github.io/forge3d/bazaar/#kiosk) | 7 | 2,400 | 1,590 | 634 |
| [Lotus kettle](https://mehaalkhan3964.github.io/forge3d/bazaar/#kettle) | 4 | 3,900 | 1,850 | 676 |

[Convert your own four views](examples/BAZAAR.md) locally with Blender and Python. The vendor and sword use silhouettes. The shop and kettle use custom templates fitted to their drawings. These are static models with three levels of detail. Mobile performance still needs device testing.

## Material studio

[![Three renders of the same vessel with gold inlay, aged brass and colors projected from the input image. Open the interactive viewer.](docs/media/forge3d.png)](https://mehaalkhan3964.github.io/forge3d/)

## What fits on a phone?

Start with how large the prop will appear on screen. The gold vessel above uses the same [silhouette](examples/vessel-mask.png) at two budgets. In the [viewer](https://mehaalkhan3964.github.io/forge3d/#low), turn on **Wireframe** and switch between levels. At 56 triangles, the shoulder and foot visibly change shape.

| Vessel | LOD0 | LOD1 | LOD2 | Maps | Estimated texture memory |
|:--|--:|--:|--:|--:|--:|
| [Close-up GLB](https://mehaalkhan3964.github.io/forge3d/studio/Vessel_celestial_tri.glb) | 1,196 | 572 | 284 | 512 px | 0.64 MiB |
| [Low preset GLB](https://mehaalkhan3964.github.io/forge3d/studio/Vessel_low_tri.glb) | 236 | 124 | 56 | 256 px | 0.16 MiB |

LOD columns count exported triangles. [Memory estimates](forge3d_mobile.py) include mipmaps for three textures at ASTC 4×4 for normals and 6×6 for color and masks. Frame time and memory on a phone still need testing.

## Quick start

Use Python 3.10+ and Blender 4.2+ locally. Put Blender on your PATH or set `FORGE3D_BLENDER` to the executable.

```sh
git clone https://github.com/MehaalKhan3964/forge3d.git
cd forge3d
python -m pip install -r requirements.txt
```

For four-view conversion, also run `python -m pip install "scikit-image>=0.21"`.

**Build the small vessel** from the included image and mask. This runs on CPU without model weights.

```sh
python forge3d.py examples/vessel.png --image-mask examples/vessel-mask.png --backend lathe --finish celestial --device low --glb-lods --out out/vessel
```

Open `out/vessel/export/vessel_tri.glb`. The lathe follows the outline, closes the ends and repeats the visible half around the back. It works best for upright, round objects. The other two [finishes](examples/STUDIO.md) use aged brass or the original image colors.

**Convert your own mesh** from GLB, glTF, FBX or OBJ.

```sh
python forge3d.py crate.glb --profile prop --tris 1200 --tex-size 512 --lods 3 --glb-lods --out out/crate
```

The mesh pipeline compares the reduced model with the original before export. If it rejects a build, check `out/crate/qa/qa_report.json` and the comparison images. The direct vessel path checks geometry separately because it has no source mesh.

## From Blender to the game

- **Choose a budget.** [Profiles](docs/PROFILES_AND_CLI.md) cover characters, clothing, creatures, props, vehicles and weapons. [Low-end defaults](config/budgets.json) can be overridden with `--tris` and `--tex-size`.
- **Check the export.** The FBX contains the full LOD chain. Each GLB contains one level. Compare vertices and buffer sizes in `mobile_report.json`. UV seams can increase vertex counts even when triangle counts fall.
- **Import into Unity.** Keep the main FBX, `textures/` and `asset_manifest.json` together. Copy [unity_package](unity_package/) into Assets once, select the asset folder and run **Tools → Forge3D → Build Mobile Prefab**.

## More examples

[Image reconstruction](docs/IMAGE_TO_3D.md) covers experimental local TripoSR and SPAR3D adapters. [ComfyUI and Tatami](docs/IMAGE_TO_3D.md#comfyui-material-workflow) covers packing existing material maps. [Shared atlases](examples/README.md#optional-shared-material) shows how to combine static props with compatible materials.

<details>
<summary>Six earlier mesh conversions, including a character, vehicle and weapon</summary>

![Before and after views from the six mesh conversions](docs/examples/forge3d_before_after.gif)

[Recorded measurements](docs/examples/phase3_benchmarks.json) · [Full comparison grid](docs/examples/phase3_5models_grid.png)

These runs predate the current mobile preset and UV checks. Thin details can disappear during simplification. Glass enclosures and dense interiors can require separate meshes.

</details>

[MIT license](LICENSE) · [Validation runs](https://github.com/MehaalKhan3964/forge3d/actions/workflows/ci.yml) · [Rebuild the viewer](examples/STUDIO.md)
