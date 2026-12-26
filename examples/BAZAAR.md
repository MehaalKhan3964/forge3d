# Old Bazaar · Four views to modular GLB

[Open the gallery](https://mehaalkhan3964.github.io/forge3d/bazaar/). Tap one of the drawings to align the camera, then drag the model to inspect transitions between views. The GLB link downloads the selected part and detail level. **All parts** restores the assembly. **Explode** separates the pieces for inspection without changing their exported positions.

## Prepare your own artwork

Supply a folder with four transparent PNGs or one even-sized 2 × 2 sheet. Use a single connected subject in each image, the same pose, a level camera, orthographic projection and clear margins. The four example sheets were AI-generated from original concepts. No model weights are required for conversion.

| Top left | Top right |
| --- | --- |
| `front.png` looking towards the front | `right.png` looking from +X, front points left |
| **Bottom left** | **Bottom right** |
| `back.png` rear view | `left.png` looking from −X, front points right |

Use the [vendor sheet](../docs/bazaar/vendor/views.png) to check orientation. Shadows, props disconnected from the subject, mismatched poses or perspective can make the silhouettes disagree.

## Run from the repository root

Python 3.10+, Blender on PATH or `FORGE3D_BLENDER`, and the optional scikit-image dependency are needed. The example builds used Blender 5.2.2 on Windows. Conversion runs locally on CPU. The public site serves prebuilt files.

```sh
python -m pip install -r requirements.txt
python -m pip install "scikit-image>=0.21"
python forge3d.py multiview my-views --check
python forge3d.py multiview my-views --out out/item --height 0.6 --parts "Lid:0.28,Body:1" --budgets 2000 950 420 --split --preview
```

Height is in meters. Part boundaries are fractions measured down from the top. Here the lid ends 28% of the way down. Omit both cut options to export one body. Each level contains named nodes that share an atlas. The optional `--split` flag also writes individual GLBs with the same origin. Each standalone file embeds the full atlas, so reuse the assembly material when combining several parts in an engine.

[The converter](../scripts/multiview.py) aligns the four masks by height and centers them. It combines opposite silhouettes, intersects the front and side constraints, extracts a surface and [reduces each part in Blender](../scripts/views_blender.py). It [checks visibility](../scripts/view_bake.py) against depth maps and blends the visible views in linear light on a shared UV atlas. Use `--projection direct` for the earlier per-face mapping. Increase `--grid` for thin objects, or lower `--rounding` for sharper corners. Use `--character` only for a standing A-pose with arms clear of the waist. Its projection adjustments are tuned to the vendor. The optional `--metal` flag estimates gold and cool metal regions from color.

## Layouts and checks

- For nested cuts, replace `--parts` with `--layout examples/parts-layout.json`. Each cut divides the current region at a fraction of its extent. The first child is on the left for X, at the top for Y or at the back for Z. Give each leaf a unique name. Reserve at least 24 triangles per part at the smallest level.
- `--check` checks the masks and nonempty regions without launching Blender. After conversion, `model.json` reports the intersection over union of each projected outline and its source mask. A score of 1 means identical silhouettes at the test resolution. Texture quality and hidden geometry need separate inspection. `--min-iou 0.94` keeps the previous files if any view falls below that score.
- `--profile` selects the repository budgets. `--device low` uses the low-end triangle and texture targets unless explicitly overridden. `--preview` writes a standalone `preview.html`. You can also use [Studio](STUDIO_GUI.md) to import and edit the result.

## Rebuild the examples

```sh
python forge3d.py multiview docs/bazaar/vendor/views.png --out out/vendor --grid 240 --profile npc --parts "Head:0.33,Torso:0.77,Legs:1" --character --rounding 1.35 --min-iou 0.94 --preview --split
python forge3d.py multiview docs/bazaar/talwar/views.png --out out/talwar --height .85 --grid 300 --parts "Blade:0.558,Guard:0.69,Grip:0.853,Pommel:1" --profile weapon --metal --preview --min-iou .94 --split
```

To separate both arms and legs at the low-end budget, use the [six-part layout](standing-parts.json).

```sh
python forge3d.py multiview docs/bazaar/vendor/views.png --out out/standing --profile npc --layout examples/standing-parts.json --character --rounding 1.35 --grid 240 --device low --preview --split
```

The [shop and kettle recipes](../scripts/bazaar.py) are specific to those sheets. Run `python scripts/bazaar.py` to regenerate those two gallery folders in place. The four silhouettes set overall proportions. Authored panels, lathed profiles, curved tubes and local texture landmarks supply the parts. The shop has an inset counter and separate cups. The kettle has a removable spout, lid and handle.

## Limits

- Cuts use supplied proportions. Adjust the layout for each new silhouette. The template examples use manually defined components.
- Silhouettes cannot resolve hidden recesses. Seams, stretched side textures and simplified fingers remain visible at some angles. Caps and adjacent parts can overlap or leave small gaps after independent reduction. These assets are static and unrigged.
- Gallery color maps are 1024, 512 and 256 px. The sword and kettle also include half-size metallic/roughness maps. The files use standard PNG textures. Use engine compression and batch fixed parts where appropriate.
- [Tests](../tests/test_multiview.py) check exported geometry, UVs, images, names, budgets and the effect of changing a side silhouette. The building uses the prop budget as a comparison. Draw calls, memory and frame rate on low-end phones remain unmeasured.
