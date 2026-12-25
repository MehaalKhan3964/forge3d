# Gilded vessel demo

See [Material Studio](STUDIO.md) for the direct ring workflow and three alternate finishes.

Run these commands from the checkout with Forge3D's Python requirements and Blender on PATH. The supplied image is a front render of the procedural demo asset. The image branch reads only the PNG and mask. The mask was produced with locally available IS-Net general-use weights. No model is needed to reuse it.

```powershell
python forge3d.py examples/vessel.png --image-mask examples/vessel-mask.png --backend lathe --device low --style faceted --tris 1200 --tex-size 512 --source-tex-size 512 --lods 3 --glb-lods --remesher decimate --name Relic --out out/vessel
blender -b --factory-startup --python-exit-code 1 -P scripts/generate_demo_asset.py -- out/chalice.glb
python forge3d.py out/chalice.glb --profile prop --device low --style detailed --tris 1200 --tex-size 512 --lods 3 --glb-lods --out out/mesh
python examples/make_viewer.py out/vessel/export out/mesh/export --reference examples/vessel.png --out out/demo.html
```

Open `out/demo.html` locally in a WebGL 2 browser. The viewer embeds geometry, tangents, base color, normal maps and packed material maps from the GLBs. It uses its own lighting. The captions are specific to these two examples. Compare the bands at different distances and inspect the back and caps. The lathe has no information about the hidden side or interior.

The example overrides the low preset to demonstrate a 1,200 triangle ceiling and 512 px maps. Remove `--tris` and `--tex-size` to try your project's low prop defaults. QA evaluates the conversion from source mesh to LOD0. The mobile report separately checks geometry sizes at each exported level.

## Optional shared material

```powershell
python scripts/build_atlas.py out/vessel/export/Relic_tri.glb out/mesh/export/chalice_tri.glb --tile 256 --padding 4 --spacing 1.2 --out out/pair.glb
```

Each input needs one uncompressed, indexed, opaque static mesh with one primitive, compatible materials, embedded base color, normals, packed ORM and non-tiling UV0. Use the same LOD for all inputs. The output keeps separate nodes and assigns one shared material. Omit `--spacing` to retain original transforms. Padding duplicates edge pixels. Inspect distant mip levels for bleeding. A shared material alone does not guarantee batching.

## Validation

```powershell
python tests/validate_repo.py
python -m unittest discover -s tests -q
blender -b --factory-startup --python-exit-code 1 -P tests/check_mobile_bundle.py -- out/vessel/export
python forge3d_mobile.py out/vessel/export
```

Check `mobile_report.json` for vertices and geometry buffer bytes. UV seams and split normals can increase exported vertex counts. Texture estimates assume full mip chains with ASTC 4×4 normals and 6×6 other maps. Import settings, shader use and device support affect actual memory. Benchmark representative scenes on your target phone before shipping.
