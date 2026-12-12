# Forge3D — Automated AI-to-Mobile 3D Asset & Rigging Pipeline

[![CI Validation](https://github.com/MehaalKhan3964/forge3d-mobile-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/MehaalKhan3964/forge3d-mobile-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Blender 5.2 LTS](https://img.shields.io/badge/Blender-5.2%20LTS-orange.svg)](https://www.blender.org/)
[![Unity 6 URP](https://img.shields.io/badge/Unity%206-Mobile%20URP-blue.svg)](https://unity.com/)
[![Cost: $0 Local](https://img.shields.io/badge/Cost-%240%20Open--Source-brightgreen.svg)](#open-source-stack--credits)

**Forge3D** is an automated, **$0 open-source** 3D Technical Art pipeline that transforms raw, unoptimized AI-generated 3D meshes (`~900K+` triangle soups) and parametric procedural quad props into **60 FPS Unity 6 Mobile URP** game assets — complete with 3-LOD ladders, GPU-baked textures, custom Vertex Color shader channels, Mecanim Humanoid rigs, swappable facial expressions, and an **18-Gate Strict Judge QA suite**.

<p align="center">
  <img src="docs/media/env_diorama_with_chotu.png" alt="Forge3D Golden-Hour Bazaar Diorama with Chotu v3" width="92%" />
  <br />
  <em>One-World Look-Dev Proof: 100%-quad procedural bazaar props + shared 1024px Master Trim Sheet + 2,326-tri rigged hero character (Cycles OptiX).</em>
</p>

---

## Verified Benchmark Results

| Asset / Run | Input Source | LOD0 / LOD1 / LOD2 Tris | Quad Ratio | Rig / Colliders | UV & Look-Dev | Strict Judge QA |
|---|---|---:|---:|---|---|---|
| **Chotu v3** (`hero`, `faceted`) | `927,291`-tri raw AI `.glb` | **`2,326` / `1,278` / `664`** (**`-99.7%`**) | **`99.3%`** | `22` Unity Mecanim bones, `<= 4` weights/vert, `0.00 mm` leg bleed, `1.91x` max stretch | `2.65x` linear head texel boost, hair delighting, `Col_Forge3D`, `7` swappable expressions (`0` extra bones) | **`PASSED 100/100`** (`17/17` gates, Gate 18 stretch `1.05x`, `IoU 0.957/0.952`) |
| **Chai Cart Stall** (`prop`, `stylized_quad`) | Parametric pure-quad `.obj` | **`2,316` / `1,272` / `736`** | **`100.0%`** | **`0` bones** (GPU-Instancing static) + `126`-tri convex `_COL` | Shared `1024px` Trim Sheet (`1` material), Weighted Face Normals (`>= 38 deg`), `Col_Forge3D` | **`PASSED 100/100`** (`12/12` gates, Gate 18 stretch `1.04x`) |
| **Jugaad Street Lantern** (`prop`, `stylized_quad`) | Parametric pure-quad `.obj` | **`768` / `422` / `342`** | **`100.0%`** | **`0` bones** (GPU-Instancing static) + `126`-tri convex `_COL` | Shared `1024px` Trim Sheet (`1` material), glowing emission map, Weighted Normals | **`PASSED 100/100`** (`12/12` gates, Gate 18 stretch `1.11x`) |
| **Modular Clothes & NPC/Prop Batch** | Multi-asset manifest (`4/4` batch pass) | Profile-budgeted (`400`–`1,898` LOD0) | Clean quads | Shared `22`-bone garment transfer (`1.14x` squat stretch) / convex props | Single mobile PBR / Stylized Mobile URP export | **`4/4 PASSED 100/100`** (`csc.dll /warnaserror`: `0` errors) |

---

## Architecture

```mermaid
flowchart LR
    A["Raw AI Mesh (.glb/.fbx/.obj)<br/>or Parametric Quad Kit"] --> S1["Stage 1: Sanitize<br/>Height normalize, -Y front,<br/>debris strip, Voxel Manifold"]
    S1 --> S2["Stage 2: Retopo & LODs<br/>AutoRemesher / QuadriFlow /<br/>Peak-Preserving Shrinkwrap + Weighted Normals"]
    S2 --> S3["Stage 3 & 3b: UV, Bake & Expressions<br/>Head Texel Priority / Trim Preservation,<br/>Cycles OptiX Bake, Col_Forge3D, 7 SDF Faces"]
    S3 --> S4["Stage 4: Universal Rigging<br/>Humanoid (10x Voxel Proxy) | Clothes |<br/>Creature (SkinTokens MIT) | Prop (_COL)"]
    S4 --> S5["Stage 5: 18-Gate Strict Judge QA<br/>Manifold, Quads >= 90%, 6-Pose Stretch,<br/>Gate 18 UV Aspect Stretch, PNG Scorecard"]
    S5 -->|1x auto-recovery on fixable bake/skin| S3
    S5 -->|PASSED 100/100| S6["Stage 6: Unity 6 Mobile URP Export<br/>FBX + asset_manifest.json + ASTC Importer +<br/>Forge3D_StylizedMobile.shader"]
```

### Core Engineering Highlights

1. **Pure-Quad Environment Craft & Mobile GPU Efficiency:**
   - [trim_sheet_baker.py](scripts/trim_sheet_baker.py) sculpts 3D geometry across 6 seamless horizontal bands and bakes a single **1024×1024 Master Trim Sheet** (`trim_albedo.png`, `trim_normal.png`, Unity URP RGBA MaskMap `trim_orm.png`, `trim_emission.png`).
   - [prop_kit_generator.py](scripts/prop_kit_generator.py) parametrically builds **100%-quad** modular props (`chai_cart_stall`, `jugaad_street_lantern`, `bazaar_arch_pillar`, `jugaad_workbench_prop`) using 1:1 world-aspect UVs, Weighted Face Normals (`WEIGHTED_NORMAL`, sharp edges `>= 38 deg`), and `Col_Forge3D` vertex channels (`R=AO`, `G=Curvature`, `B=HeightGradient`, `A=Wind/Glow`) — **1 shared material across the entire bazaar**.
2. **Vertex-Color Driven Unity 6 URP Shader (`SRP Batcher` + `GPU Instancing`):**
   - [Forge3D_StylizedMobile.shader](unity_package/Shaders/Forge3D_StylizedMobile.shader) puts all per-material properties in `CBUFFER_START(UnityPerMaterial)` and enables `#pragma multi_compile_instancing` across `ForwardLit`, `ShadowCaster`, and `DepthOnly`, delivering stylized crevice AO, edge highlights, cool-plum shadow tinting, Fresnel rim light, and wind sway with **zero extra texture samples** on tile-based mobile GPUs (Mali-G52 / Adreno 610).
3. **Peak-Preserving Retopology & Expression Atlas (`0` Extra Bones):**
   - [02_retopo_lods.py](scripts/02_retopo_lods.py) pairs `AutoRemesher` / `QuadriFlow` with peak-preserving silhouette shrinkwrap and multi-part closed-box LOD protection so low-poly hair spikes and cart panels survive `LOD0 -> LOD1 -> LOD2` reduction intact.
   - [03b_bake_expressions.py](scripts/03b_bake_expressions.py) synthesizes 7 vector-crisp SDF facial expression maps (`happy`, `skeptical`, `shocked`, `angry`, `laughing`, `thinking`, `winking`) calibrated directly to 3D facial landmarks and swapped at runtime via zero-allocation `MaterialPropertyBlock` in [FaceExpressionSwapper.cs](unity_package/Runtime/FaceExpressionSwapper.cs).
4. **18-Gate Automated "Strict Judge" QA (`05_strict_judge_qa.py`):**
   - Beyond watertightness (`nm == 0`, outward normals `>= 99.5%`), the judge runs a **6-pose deformation stress test** (`T-pose`, `Idle`, `Overhead`, `90 deg Squat`, `Run Stride`, `Spine Twist`), checks cross-leg weight bleed (`< 5 mm`) and joint volume retention (`>= 55%`), verifies silhouette IoU & albedo delta, enforces `quad_ratio >= 90%` on `stylized_quad` assets, and fails distorted UVs via **Gate 18 (`uv_aspect_stretch`)**.

---

## Visual Showcase

<details open>
<summary><strong>1. Character Pipeline: Raw 927K AI Mesh -> 2,326-Tri 99.3%-Quad Unity Humanoid + 7 Expressions</strong></summary>

![Before vs After LODs](docs/media/chotu_before_after_lods.png)
![Chotu v3 Expressions & Poses](docs/media/chotu_showcase_sheet.png)
![Chotu v2 vs v3 Refinement](docs/media/chotu_v3_vs_v2_comparison.png)

</details>

<details open>
<summary><strong>2. Environment Pipeline: 100%-Quad Prop Kit, Wireframe Proof & Shared 1024px Trim Sheet</strong></summary>

![Environment Showcase Sheet](docs/media/env_showcase_sheet.png)

</details>

<details>
<summary><strong>3. Automated 18-Gate Strict Judge Scorecards (100/100 PASS)</strong></summary>

![Chotu v3 Strict Judge](docs/media/chotu_v3_strict_judge.png)
![Chai Cart Stall Strict Judge](docs/media/prop_chai_cart_stall_strict_judge.png)

</details>

---

## Universal Asset Profiles

| `-Type` | Style Support | LOD0 Max Tris | Rigging Strategy | Key Outputs |
|---|---|---:|---|---|
| `hero` / `humanoid` | `detailed`, `faceted`, `stylized_quad` | `5,000` (`2,600` faceted) | 22-bone Mecanim + 10x Voxel Proxy + Surgical Limb Isolation | `.fbx`, `LOD0–2`, `URP` maps, optional 7 expression textures |
| `npc` | `detailed`, `faceted`, `stylized_quad` | `3,500` (`1,900` faceted) | 22-bone Mecanim Humanoid (`<= 4` weights/vert) | `.fbx`, `LOD0–2`, `asset_manifest.json` |
| `clothes` | `detailed`, `faceted`, `stylized_quad` | `2,000` (`1,200` faceted) | Shared skeleton weight transfer (`04e_rig_clothes.py`) + limb-bleed strip | `.fbx` + `ModularEquipmentAttacher.cs` |
| `prop` | `stylized_quad`, `faceted`, `detailed` | `4,500` (`1,800` faceted) | Static `0`-bone GPU-Instancing (`-StaticProp`) or articulated pivot + `_COL` hull (`<= 128` tris) | `.fbx`, `_COL` convex collider, shared Trim Sheet support |
| `creature` | `detailed`, `faceted`, `stylized_quad` | `4,000` (`2,200` faceted) | `SkinTokens` (MIT) AI rigger + Blender PCA spine fallback (`04b_rig_creature.py`) | Generic Rig `.fbx`, normalized tails, `LOD0–2` |

---

## Quickstart

### Prerequisites
- **Blender 5.2 LTS** (or `>= 4.2`, Cycles GPU recommended)
- **PowerShell 5.1 / 7+** & **Python 3.10+** (with `Pillow` & `numpy` for showcase/scorecard compositing)
- Optional: **AutoRemesher 1.2.0** CLI (`FORGE3D_AUTOREMESHER`), **Unity 6** (`URP 17+`)

Set optional environment overrides if tools are not on `PATH` or default Windows locations:
```powershell
$env:FORGE3D_BLENDER      = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
$env:FORGE3D_AUTOREMESHER = "C:\path\to\autoremesher.exe"
$env:FORGE3D_PYTHON       = "python"
```

### Run End-to-End Pipeline (`forge3d.ps1`)
```powershell
# 1. Stylized Low-Poly Hero Character (with 7 swappable expression maps)
.\forge3d.ps1 -InputModel ".\samples\hero_raw.glb" -Name chotu_v3 -Type hero -Style faceted -Height 1.60 -ExprSheet ".\samples\expr_sheet.jpg"

# 2. Modular Trim-Sheeted All-Quad Static Prop (preserves Trim UVs & 100% Quads)
.\forge3d.ps1 -InputModel ".\out\env_quad_showcase\props\chai_cart_stall.obj" -Name prop_chai_cart_stall -Type prop -Style stylized_quad -PreserveTrimUVs -StaticProp

# 3. Modular Wearable Clothes Aligned to a Rigged Character
.\forge3d.ps1 -InputModel ".\samples\vest.glb" -Name hero_vest -Type clothes -Style faceted -ReferenceRig ".\out\chotu_v3\stage4_rigged.blend"

# 4. Batch Process Multiple Assets
.\batch_forge3d.ps1 -Folder ".\raw_props" -Type prop -Style stylized_quad -Pivot bottom
```

### Generate Master Trim Sheet & All-Quad Environment Kit
```powershell
blender -b -P .\scripts\trim_sheet_baker.py -- --size 1024
blender -b -P .\scripts\prop_kit_generator.py
blender -b -P .\scripts\showcase_environment.py
```

### Unity 6 Mobile URP Setup
1. Copy `unity_package/Editor/`, `unity_package/Runtime/`, and `unity_package/Shaders/` into your Unity 6 URP project's `Assets/` folder.
2. Drop any generated `out/<name>/unity_ready/` bundle into `Assets/Models/<name>/` — [Forge3DMobileImporter.cs](unity_package/Editor/Forge3DMobileImporter.cs) automatically configures `ASTC 6x6` / `ASTC 4x4`, `ModelImporterNormals.Import` (Weighted Normals) or `0 deg` flat normals, `<= 4` bone skinning, Humanoid/Static setup, and GPU Instancing.
3. Click **`Tools -> Forge3D -> Build Mobile Prefab`** to assemble the 3-level `LODGroup`, convex `_COL` `MeshCollider`, and `Forge3D/StylizedMobile` material automatically.

---

## Repository Structure

```text
forge3d-mobile-pipeline/
├── forge3d.ps1                     # 6-stage orchestrator (+ auto-recovery QA loop)
├── batch_forge3d.ps1               # Multi-asset folder / JSON manifest batch runner
├── setup_ai_rigger.ps1             # Optional isolated uv venv setup for SkinTokens (MIT)
├── config/
│   └── budgets.json                # Per-type triangle budgets & 18-gate QA thresholds
├── scripts/
│   ├── 01_sanitize_ai_mesh.py      # Orientation (-Y front), grounding, debris removal, Voxel clean
│   ├── 02_retopo_lods.py           # AutoRemesher/QuadriFlow + Peak-Preserving Shrinkwrap + Weighted Normals
│   ├── 03_uv_and_bake.py           # Head texel priority / Trim preservation, Cycles OPTIX bake, Col_Forge3D
│   ├── 03b_bake_expressions.py     # Landmarks-calibrated 7 SDF facial expression atlas generator
│   ├── 04_rig_humanoid.py          # 22-bone Mecanim rig + 10x voxel proxy + surgical limb isolation
│   ├── 04b_rig_creature.py         # SkinTokens (MIT) AI creature rigger + Blender PCA spine fallback
│   ├── 04c_rig_prop.py             # Static (0-bone) / articulated prop setup + <=128-tri convex _COL hull
│   ├── 04d_normalize_accurig.py    # External AccuRIG FBX skeleton & LOD normalization
│   ├── 04e_rig_clothes.py          # Modular garment weight transfer + anatomical limb-bleed stripper
│   ├── 05_strict_judge_qa.py       # 18-Gate automated QA + 6-pose stress test + scorecard PNG
│   ├── 06_export_unity.py          # Unity 6 FBX + asset_manifest.json + C#/Shader bundle exporter
│   ├── trim_sheet_baker.py         # Cycles OptiX 3D-sculpted 6-band 1024px Master Trim Sheet baker
│   ├── prop_kit_generator.py       # Parametric 100%-quad bazaar prop kit (.obj + .glb)
│   ├── showcase_environment.py     # Golden-hour diorama, Freestyle quad proof & turntable compositor
│   └── showcase_chotu.py           # Character expression, action pose & before/after LOD gallery renderer
├── unity_package/
│   ├── Editor/Forge3DMobileImporter.cs
│   ├── Runtime/FaceExpressionSwapper.cs
│   ├── Runtime/ModularEquipmentAttacher.cs
│   └── Shaders/Forge3D_StylizedMobile.shader
├── docs/
│   ├── QUAD_PROPS_AND_STYLIZED_MOBILE_GUIDE.md
│   ├── SOTA_RESEARCH.md
│   ├── WORKFLOW_AND_INPUT_RULES.md
│   ├── INTERVIEW_PREP.md
│   └── media/
└── tests/
    └── validate_repo.py            # Offline CI validator (syntax, budgets, shader, credential scan)
```

---

## Documentation & Deep Dives

- [Quad Retopology, Code-Generated Props & Mobile GPU Engineering Guide](docs/QUAD_PROPS_AND_STYLIZED_MOBILE_GUIDE.md)
- [SOTA Auto-Rigging & Retopology Benchmarks](docs/SOTA_RESEARCH.md)
- [Input Conventions & Workflow Contract](docs/WORKFLOW_AND_INPUT_RULES.md)
- [Technical Art / Game Tools Interview Cheat Sheet & CV Highlights](docs/INTERVIEW_PREP.md)

---

## Open-Source Stack & Credits

Forge3D is licensed under the [MIT License](LICENSE) and orchestrates `$0` commercial-safe open-source tools without bundling proprietary binaries:
- **Blender 5.2 LTS** (`bpy`, `bmesh`, Cycles GPU, QuadriFlow, Weighted Normal, Freestyle)
- **AutoRemesher** (`huxingyi/autoremesher`, MIT)
- **SkinTokens / TokenRig** (`VAST-AI-Research/SkinTokens`, MIT — optional creature auto-rigging)
- **Unity 6 Universal Render Pipeline** (`URP 17+` C# & HLSL)
