# Old Bazaar · Four views to modular GLB

[Open the gallery](https://mehaalkhan3964.github.io/forge3d/bazaar/). Tap one of the drawings to align the camera, then drag the model to inspect transitions between views. The GLB link downloads the selected part and detail level. **All parts** restores the assembly.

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
python scripts/multiview.py my-views --out out/item --height 0.6 --parts "Lid:0.28,Body:1" --budgets 2000 950 420 --split
```

Height is in meters. Part boundaries are fractions measured down from the top. Here the lid ends 28% of the way down. Omit `--parts` to export one body. Each level contains named nodes that share an atlas. The optional `--split` flag also writes individual GLBs with the same origin. Each standalone file embeds the full atlas, so reuse the assembly material when combining several parts in an engine.

[The converter](../scripts/multiview.py) aligns the four masks by height and centers them. It combines opposite silhouettes, intersects the front and side constraints, extracts a surface and [reduces each part in Blender](../scripts/views_blender.py). It projects the drawings onto the mesh using face direction. Increase `--grid` for thin objects, or lower `--rounding` for sharper corners. Use `--character` only for a standing A-pose with arms clear of the waist. Its projection adjustments are tuned to the vendor. The optional `--metal` flag estimates gold and cool metal regions from color.

## Rebuild the examples

```sh
python scripts/multiview.py docs/bazaar/vendor/views.png --out out/vendor --grid 240 --height 1.65 --parts "Head:0.33,Torso:0.77,Legs:1" --budgets 3500 1800 800 --rounding 1.35 --character --split
python scripts/multiview.py docs/bazaar/talwar/views.png --out out/talwar --height .85 --grid 300 --parts "Blade:0.558,Guard:0.69,Grip:0.853,Pommel:1" --budgets 2000 1000 450 --metal --split
```

The [shop and kettle recipes](../scripts/bazaar.py) are specific to those sheets. Run `python scripts/bazaar.py` to regenerate those two gallery folders in place. The four silhouettes set overall proportions. Authored panels, lathed profiles, curved tubes and local texture landmarks supply the parts. The shop has an inset counter and separate cups. The kettle has a removable spout, lid and handle.

## Limits

- The general converter supports horizontal cuts. It cannot identify arbitrary semantic parts automatically. The template examples use manually defined components.
- Silhouettes cannot resolve hidden recesses. Seams, stretched side textures and simplified fingers remain visible at some angles. Caps and adjacent parts can overlap or leave small gaps after independent reduction. These assets are static and unrigged.
- Color maps are 1024, 512 and 256 px. The sword and kettle also include half-size metallic/roughness maps. The files use standard PNG textures. Use engine compression and batch fixed parts where appropriate.
- [Tests](../tests/test_multiview.py) check exported geometry, UVs, images, names, budgets and the effect of changing a side silhouette. The building uses the prop budget as a comparison. Draw calls, memory and frame rate on low-end phones remain unmeasured.
