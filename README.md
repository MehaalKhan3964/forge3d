# Forge3D — Any AI Mesh to Game-Ready Low-Poly Asset

[![CI Validation](https://github.com/MehaalKhan3964/forge3d/actions/workflows/ci.yml/badge.svg)](https://github.com/MehaalKhan3964/forge3d/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Blender 4.2+ / 5.2 LTS](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.2%20LTS-orange.svg)](https://www.blender.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)

**Forge3D** is an open-source CLI pipeline that turns raw, dense AI-generated 3D meshes (Tripo, Meshy, Hunyuan3D, `.glb`/`.fbx`/`.obj`) into **clean, game-ready low-poly assets** with baked PBR detail, hard-edge control, auto-rigging, LOD chains, and honest automated visual QA.

<p align="center">
  <img src="docs/examples/forge3d_before_after.gif" alt="Forge3D Animated Before/After Wipe Across 6 Model Categories" width="96%" />
  <br />
  <em>Same CLI, zero per-model edits across 6 categories: raw/high-poly source meshes vs. low-poly baked outputs.</em>
</p>

---

## Mobile image and mesh demo

[Try Material Studio](examples/STUDIO.md) to compare the original colors, engraved gold and aged brass on a clean revolved prop. Switch LODs, rotate the light and inspect the low preset with its 256 px maps.

[Build the interactive vessel demo](examples/README.md) from a supplied image and mask without model downloads. Compare it with a dense mesh converted into three levels of detail. The [image guide](docs/IMAGE_TO_3D.md) covers CPU reconstruction of round props, optional local TripoSR and SPAR3D, and ComfyUI material packing.

## 3-Command Quick Start

```bash
git clone https://github.com/MehaalKhan3964/forge3d.git && cd forge3d
pip install -r requirements.txt
python forge3d.py input.glb --tris 2000 --profile hero
```

### Local image to 3D

For a desktop with TripoSR already prepared, use the [setup and troubleshooting guide](docs/IMAGE_TO_3D.md).

```bash
python forge3d.py --check-triposr
python forge3d.py barrel.png --device low --lods 3 --glb-lods --out out/barrel
```

Use one isolated object per image. Images default to the prop profile. Provide a cutout or pass a white foreground mask with `--image-mask`. The image path is experimental and requires an external model environment. The existing mesh workflow runs independently.

### Low-end mobile and Comfy Tatami

```bash
python forge3d.py crate.glb --profile prop --device low --lods 3
```

Connect the [ComfyUI output node](docs/IMAGE_TO_3D.md#comfyui-material-workflow) to Tatami or pack saved maps with the CLI. See [mobile budgets, offline Tatami map packing and verification](docs/MOBILE_MATERIALS.md). The low preset is experimental. The benchmark below predates the stricter UV and triangle checks.

### One-Command Demo (No Input Mesh Needed)

Run an end-to-end demo that procedurally generates a high-poly `.glb` prop via Blender and processes it through all stages + Honest QA:

```bash
python demo.py
```

Outputs land in `out/demo/result/` including FBX/GLB exports (`_quad` and `_tri`), 1024px PBR maps, LOD0–LOD2, and the Honest QA side-by-side comparison PNG.

---

## Features

1. **Sanitize & Measure (`01_sanitize_ai_mesh.py`)**: Imports `.glb`/`.gltf`/`.fbx`/`.obj`, removes tiny loose debris, welds duplicate vertices, normalizes orientation/grounding/scale, and auto-detects bilateral symmetry and proportions from geometry—zero hardcoded asset names.
2. **Feature-Aware Retopology & LODs (`02_retopo_lods.py`)**: Hits your target triangle budget (`--tris`) with `AutoRemesher` / `QuadriFlow` / curvature- & feature-protected collapse decimation, enforces X-symmetry mirroring when detected, and generates `LOD0`–`LOD2` (configurable `1`–`4` LODs via `--lods`).
3. **Sharp Feature & Weighted Normals**: Preserves hard mechanical edges using `--sharp-angle` dihedral thresholds (default `38°`) and weighted face normals instead of blindly smoothing creases.
4. **Detail-Preserving Bake & Delighting (`03_uv_and_bake.py`)**: UV-packs without overlaps (boosting hero face/head texel allocation geometrically), bakes tangent-space **Normal**, **Albedo**, **AO**, **Curvature**, and **ORM MaskMap** textures from the high-poly source, and delights directional baked shadows (`--no-delight` to disable).
5. **Auto-Rigging & Colliders (`04*.py`)**:
   - `hero` / `humanoid` / `npc`: Mecanim-compatible humanoid skeleton (`<= 4` weights/vert, clean joint loops, optional `--with-fingers`).
   - `creature` / `animal`: `SkinTokens` (optional) or PCA spine fallback rig.
   - `prop` / `vehicle` / `weapon`: Static asset + convex `_COL` hull (`<= 128` tris).
6. **Honest Quality Checks (`05_strict_judge_qa.py`)**: Renders normal-map-lit `front`, `side`, `back`, and `close-up` turntable views of `Source` vs `LOD0`, measures Silhouette IoU, normal-lit SSIM, multi-scale Lab gradient perceptual distance (or `LPIPS` if installed), close-up feature recall, and 3D BVH cluster drift—**refusing export** (`exit 2`) if limbs, eyes, or accessories vanish.
7. **Dual Quad + Tri Export (`06_export_unity.py`)**: Writes `_quad.fbx`/`_quad.obj` (topology inspection/sculpting) alongside `_tri.fbx`/`_tri.glb` + `asset_manifest.json` + optional Unity 6 URP importer/shader scripts (`unity_package/`).

---

## Benchmark Comparison (Zero Edits Between Runs)

All 6 runs below executed the same `forge3d.py` pipeline with **zero per-asset code changes**:

| Category | Source Asset | Profile | Source -> LOD0 Tris | Quad % | Size (Src -> Out GLB*) | Time | IoU / Turntable SSIM | Honest Score | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **AI Hero** | `raw.glb` (AI mesh) | `hero` | `876,461` -> `1,742` (`-99.8%`) | `100.0%` | `30.65` -> `2.48 MB` | `126.5s` | `0.953` / `0.831` | `87.4/100` | `PASSED` |
| **Humanoid** | `Soldier.glb` (Three.js) | `hero` | `11,376` -> `1,840` (`-83.8%`) | `10.0%` | `2.06` -> `3.43 MB` | `67.4s` | `0.948` / `0.787` | `87.7/100` | `PASSED` |
| **Animal** | `horse_statue_01` (Poly Haven CC0) | `animal` | `22,388` -> `1,838` (`-91.8%`) | `5.9%` | `2.26` -> `4.26 MB` | `158.5s` | `0.984` / `0.940` | `96.3/100` | `PASSED` |
| **Vehicle** | `covered_car` (Poly Haven CC0) | `vehicle` | `12,592` -> `2,374` (`-81.1%`) | `82.5%` | `7.68` -> `3.82 MB` | `46.1s` | `0.973` / `0.911` | `89.7/100` | `PASSED` |
| **Prop** | `DamagedHelmet.glb` (Khronos) | `prop` | `15,452` -> `1,656` (`-89.3%`) | `10.2%` | `3.60` -> `4.18 MB` | `87.0s` | `0.969` / `0.619` | `85.2/100` | `PASSED` |
| **Weapon** | `ornate_medieval_mace` (Poly Haven CC0) | `weapon` | `14,762` -> `1,380` (`-90.7%`) | `1.9%` | `8.17` -> `4.99 MB` | `61.1s` | `0.918` / `0.834` | `88.9/100` | `PASSED` |

> The size column measures GLB files on disk. Runtime memory requires separate profiling. The default `*_tri.glb` contains LOD0 and embedded material maps. Use `--glb-lods` to write each lower LOD to a separate file. The runtime FBX includes the full chain.

Full side-by-side turntable sheets are stored in [`docs/examples/`](docs/examples/) and summarized in [`docs/examples/phase3_benchmarks.json`](docs/examples/phase3_benchmarks.json).

<details>
<summary><strong>View Full 6-Model Before/After Contact Grid</strong></summary>

![Forge3D 6-Model Phase 3 Benchmark Grid](docs/examples/phase3_5models_grid.png)

</details>

---

## Honest Limitations

- **Transparent multi-layer interiors:** Assets with transparent glass enclosures surrounding dozens of separate interior sub-meshes (e.g., full car cabins with 60 interior seats/dashboard parts) cannot be represented faithfully by a single-hull mobile shell; Honest QA intentionally detects the missing internal 3D clusters (`Lost3D`) and rejects export rather than silently shipping broken geometry.
- **Quad ratio vs. thin silhouette preservation:** Smooth, watertight models (`raw.glb`, `covered_car`) achieve `82%–100%` quads via `QuadriFlow`. Assets with narrow tubes, spikes, or thin armor straps (`DamagedHelmet`, `horse_statue_01`, `ornate_medieval_mace`) automatically fall back to feature-protected collapse decimation (`2%–10%` quads) when uniform quad remeshing shrinks or erases thin protruding parts.
- **Mirror-glossy curved low-poly surfaces:** Very low-roughness metallic domes (`DamagedHelmet`) can exhibit mild pixel specular shift at `< 2k` triangles (`Turntable SSIM ~0.62`, while silhouette IoU stays `0.969` and multi-scale perceptual Lab distance stays `0.149`).
- **Local Blender requirement:** Forge3D orchestrates **Blender `4.2+` / `5.x`** locally. `AutoRemesher` and `torch`/`lpips` are optional—when absent, Forge3D automatically uses Blender's built-in remeshers and its zero-dependency NumPy perceptual distance metric.

---

## Installation (Windows & Linux)

### 1. Prerequisites
- **Python `3.10+`**
- **Blender `4.2+` or `5.2 LTS`** (Cycles GPU recommended; works on CPU too)

#### Windows 10 / 11
```powershell
# Install Blender (if not already installed)
winget install BlenderFoundation.Blender.LTS

# Clone and install Python dependencies (or editable CLI entry point `forge3d`)
git clone https://github.com/MehaalKhan3964/forge3d.git
cd forge3d
pip install -r requirements.txt
pip install -e .   # optional: installs `forge3d` console command
```
If Blender is in a custom folder, pass `--blender "C:\Path\To\blender.exe"` or set `$env:FORGE3D_BLENDER`.

#### Linux (Ubuntu / Debian)
```bash
# Install Python dependencies
git clone https://github.com/MehaalKhan3964/forge3d.git && cd forge3d
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Download Blender LTS tarball (apt packages are often < 4.2) and add to PATH or set FORGE3D_BLENDER
export FORGE3D_BLENDER=/opt/blender/blender
```
Headless Linux servers do **not** need a display server for `forge3d.py` (`blender -b` runs Cycles CPU/CUDA/HIP/OptiX offscreen).

---

## Profiles, CLI Reference & Extras

- **Profiles & Full CLI Flags:** See **[`docs/PROFILES_AND_CLI.md`](docs/PROFILES_AND_CLI.md)** (covers `hero`, `humanoid`, `npc`, `clothes`, `creature`, `animal`, `prop`, `vehicle`, `weapon`, and every flag) or run `python forge3d.py --list-profiles`.
- **Example Procedural Kits:** Standalone trim-sheet baking and parametric prop kit demos live in [`examples/`](examples/).
- **Unity 6 Mobile URP Integration:** Optional C# auto-importer (`ASTC` textures, `LODGroup`, `_COL` convex colliders) and instanced `Forge3D/StylizedMobile` shader live in [`unity_package/`](unity_package/).

---

## License

Released under the **[MIT License](LICENSE)**.
