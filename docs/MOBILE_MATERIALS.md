# Mobile materials and export

Run these commands from the checkout with the Python dependencies in `requirements.txt` and Blender available. The Python CLI can run the SciPy operations in stages 1 and 3 through its own interpreter if Blender lacks SciPy. The fallback uses temporary NumPy files and adds process and disk overhead.

## Low-end preset

```bash
python forge3d.py crate.glb --profile prop --device low --lods 3 --out out/crate
python forge3d.py hero.glb --profile hero --device low --tris 2400 --tex-size 512 --out out/hero
python forge3d.py jacket.glb --profile clothes --device low --ref-rig out/hero/stage4_rigged.blend --slot top
```

The optional `low` preset sets LOD0 triangle and bake size defaults in [budgets.json](../config/budgets.json). Explicit positive overrides win. These are starting points for device testing.

| Profile | Triangle cap | Bake edge |
|---|---:|---:|
| Hero or humanoid | 3000 | 512 |
| NPC | 1200 | 512 |
| Creature or animal | 1500 | 512 |
| Clothes | 800 | 256 |
| Prop | 250 | 256 |
| Vehicle | 2500 | 512 |
| Weapon | 700 | 256 |

The low preset uses the explicit triangle budget path, so lower LOD targets scale with LOD0. A prop visible up close may need a higher cap. The QA report can reject low budgets that lose too much detail. Keep the same source model and camera when comparing settings.

Use a separate output directory for each variant. The runtime FBX carries all 1–4 levels. The default GLB contains LOD0 only. Add `--glb-lods` to write separate lower-level GLBs with their own embedded textures. Load them selectively using `exports.glb_by_lod` in the manifest. The last configured screen threshold controls culling even with a single level.

## Use a material from Comfy Tatami

For direct output from a local ComfyUI graph, see the [optional Forge3D node](IMAGE_TO_3D.md#comfyui-material-workflow).

[Comfy Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) estimates material maps from a flat texture. It runs separately from Forge3D. [Comfy's instructions](https://blog.comfy.org/p/comfy-tatami-open-weight-pbr-material) cover native workflows and seamless tiling.

1. Start with an evenly framed flat surface such as brick, stone or fabric. Keep a copy of the original maps.
2. Export matching square 8-bit PNGs named `basecolor.png`, `normal.png`, `roughness.png` and `ao.png`. Use sRGB base color and linear data maps. Supply an optional grayscale `metallic.png` for metal. Missing metallic defaults to zero. Height is omitted from the runtime material.
3. Choose the normal convention used by your workflow. Comfy describes its native maps as DirectX. Choose `opengl` if you already converted the green channel. Confirm with a grazing light on a raised feature.
4. Pack into an empty folder, then use a mesh whose UVs match this material. One material is applied to the whole mesh. Start with an opaque static prop.

```bash
python scripts/pack_tatami.py materials/brick/source materials/brick/mobile --normal-format directx --size 256
python forge3d.py wall.glb --profile prop --device low --style detailed --trim-dir materials/brick/mobile --out out/wall
```

The packer downsamples without enlarging, normalizes tangent normals and writes an OpenGL normal map, albedo and a Unity mask. Mask channels are metallic, AO, zero and smoothness (one minus roughness). The GLB exporter repacks AO, roughness and metallic into RGB. Use a fresh material directory for each run.

`--trim-dir` implies `--preserve-trim-uvs`. This bypasses standard texture baking and keeps the supplied map size. Set `--size` in the packer instead of using `--tex-size` on the mesh command. The retopology stage can still change a mesh and require UV projection. Inspect seams. Intentional tiling skips atlas coverage and overlap limits. Other checks including the comparison against the source appearance remain active, so a deliberate new finish can fail visual QA. Apply the intended material to the source first for meaningful comparisons.

## Verify in Unity

Use the updated importer and shader together. Copy the runtime FBX named in `fbx_file`, textures and manifest into a dedicated asset folder. Keep one copy of the shader in the project. Build the prefab through Tools → Forge3D → Build Mobile Prefab. Re-export old four-level bundles if their manifest has only three thresholds.

The simplified variant is selected for non-emissive, low-preset faceted or stylized quad materials without preserved maps. It keeps the main light and vertex shading, omitting normal mapping, extra lights, specular, rim and emission. Detailed and preserved materials keep the richer path. The preset does not change Android compression support. Check ASTC compatibility on target phones.

Verify each LOD in the prefab and check that only the intended renderer is visible. Profile a representative scene on a target phone. Record sustained frame time, texture memory, visible triangles and draw calls. GLB size and Blender QA scores cannot establish phone performance.

## Local checks

```bash
python tests/validate_repo.py
python -m unittest discover -s tests -p "test_*.py"
```

For a bundle generated with FBX, GLB and `--glb-lods`, run the structural check in a fresh Blender process. It compares the re-imported FBX and individual GLB triangle counts with the manifest and checks packed occlusion. Read the separate QA verdict for visual fidelity.

```bash
blender -b --factory-startup --python-exit-code 1 -P tests/check_mobile_bundle.py -- out/crate/export
```
