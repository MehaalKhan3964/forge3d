# Quad Retopology, Code-Generated Props & Stylized Mobile GPU Engineering Guide

> **Scope & Verification Basis:** Written for the **Forge3D Mobile 3D Pipeline** (`C:\AI\mobile_3d_pipeline\`) on **Windows + Blender 5.2.1 LTS + RTX 5060 Ti 16 GB + Unity 6 (`6000.6.5f1`) URP**. All repositories, licenses, CLI binaries, and Chotu v1 artifacts cited below were verified directly via `gh api`, web search, and inspection of `scripts/` and `out\chotu_final\`.

---

## Executive Summary (TL;DR)

1. **Quad Retopology:** Use **AutoRemesher 1.2.0 (MIT)** (`C:\AI\tools\autoremesher\autoremesher.exe`) and **Blender QuadriFlow** (with `ReQuad v0.11.3` / `CurioMesh v1.0.1` as drop-in Blender extensions) for deterministic, game-ready quad flow. **Skip** `Instant Meshes` (unmaintained, T-junctions) and **skip** neural autoregressive mesh generators (`MeshAnythingV2`, `BPT`) for production game topology, UVs, and LODs.
2. **Code-Generated `.obj` / `.glb` / `.fbx` Props:** **YES — 100% viable and often superior to AI meshes for stylized props & environments.** Use **Blender Python (`bpy` + `bmesh` + Geometry Nodes)** when you need clean quads (`>= 95%`), Trim Sheet UVs, Vertex Colors (`Col_Forge3D`), Weighted Face Normals, and `.obj`/`.glb`/`.fbx` export at birth. Use `build123d` for CAD-exact mechanical source parts, `trimesh` + `manifold3d` for watertight CSG/validation, and `princeton-vl/infinigen` only for offline synthetic scenes.
3. **Mobile GPU Reality (Mali-G52 / Adreno 610):** Mobile GPUs are **Tile-Based Deferred / Binning Renderers (TBDR / GMEM)** starved by **LPDDR4x memory bandwidth** and **2x2 pixel quad overshading**, not vertex count alone. Ultra-quality stylized props easily hit **60 FPS** using **300–2,000 tris**, **Weighted Face Normals**, **1 shared 1024px Master Trim Sheet** (`< 80` static draw calls via SRP Batcher / GPU Instancing), **Vertex Color AO/Curvature/Gradient** (0 extra texture fetches), **ASTC 6x6/4x4**, and **opaque shaders**.
4. **Why Chotu v1 Looked "Cheap" & How v2 Fixes It:** Chotu v1 (`out\chotu_final\`) hit `adaptive_faceted_lowpoly` (`quad_ratio = 0.0`, `2,592` QEM diagonal triangles = crumpled foil shading), baked raw AI white hair streaks straight into `albedo.png`, lacked `Col_Forge3D` vertex-color depth, pasted flat 2D sticker expressions without eye/brow socket AO, and lacked strong cool-cyan rim separation. `@char-refiner` and `@prop-architect` fix every one of these systematically.

---

## 1. Open-Source Quad Retopology Libraries & Tools (2025–2026)

Every repository below was verified via GitHub API and release metadata:

| Tool / Library | Repo / Source | License | Blender 5.2 / Windows CLI | Core Algorithm & Strengths | Weaknesses / Traps | Forge3D Verdict |
|---|---|---|---|---|---|---|
| **AutoRemesher 1.2.0** *(Already installed)* | `huxingyi/autoremesher` (`3,762★`)<br>`C:\AI\tools\autoremesher\autoremesher.exe` | **MIT** | **YES** (Native Windows headless CLI) | Curvature-adaptive quad-dominant/all-quad remeshing (`--adaptivity 1.0`, `--sharp-edge 60–90`, `--target-quads`). Fast and commercial-safe. | `.obj` I/O only (no UVs/materials preserved across CLI); `--target-quads` specifies quads (`tris / 2`); can leave minor non-manifold holes requiring `bmesh` repair (`repair_manifold_mesh`). | **PRIMARY CLI QUAD ENGINE** for `stylized_quad` & dense `faceted` chars/props |
| **ReQuad v0.11.3** | `mlstr0m/requad` (`9★`, Aug 2026)<br>Prebuilt `requad-0.11.3-windows_x64.zip` | **GPL-3.0** | **YES** (Blender 4.2+ extension, works in `blender -b`) | Built on **QuadWild bi-MDF** (SIGGRAPH 2021/2023). Supports **Paint Density** via vertex colors, Symmetry X/Y/Z, Flow Guides (Sharp edges, UV seams, materials), and iterative re-quantization (**3.2% mean count error** vs Quad Remesher 1.4.1's 7.8%). | Requires one-time extension install (`Edit > Preferences > Get Extensions > Install from Disk`); slower cold start than decimation; prefers watertight manifold inputs >1k tris. | **#1 RECOMMENDED EXTENSION UPGRADE** for organic/character flow control |
| **CurioMesh v1.0.1** | `CurioCrafter/CurioMesh` (`106★`, Dec 2026)<br>`curiomesh-1.0.1-blender-5.2-extension.zip` | **GPL-3.0** | **YES** (Explicitly ships Blender 5.2 extension + Rust core) | Multi-core **Rust** engine; processes dense sculpts/scans **part-by-part** and runs a **6-sided camera check** comparing silhouette fidelity against the original so single failed parts can be redone without losing good parts. | Slower/overkill on single-shell organic characters compared to QuadriFlow/ReQuad. | **BEST EXTENSION FOR HARD-SURFACE PROPS, VEHICLES & MULTI-PART SCANS** |
| **Blender Built-in QuadriFlow + Voxel Remesh** | Built into Blender 5.2.1 LTS | **GPL-2.0+** | **YES** (`bpy.ops.object.quadriflow_remesh`, `VOXEL` remesh) | Zero external dependencies. Voxel Remesh (`voxel_size = height * 0.004`) guarantees a 100% watertight manifold `Clean_Manifold` shell; QuadriFlow generates clean organic all-quad loops. | QuadriFlow ignores Blender vertex groups (cannot bias density toward face/joints), pinches thin AI fingers/straps, and can undershoot thin-limbed targets (mitigated by 1x calibration retry in `02_retopo_lods.py`). | **BUILT-IN TIER-1** (`Clean_Manifold` foundation + QuadriFlow fallback) |
| **Instant Meshes** | `wjakob/instant-meshes` | Custom BSD-like | YES (old binary) | Fast field-aligned preview. | **Unmaintained since 2022.** Frequently produces **T-junctions**, non-manifold seams, and open holes on noisy AI meshes and thin straps. | **SKIP** (Superseded by AutoRemesher & ReQuad) |
| **Neural Mesh Generators** (`MeshAnythingV2`, `BPT`) | `buaacyw/MeshAnythingV2` (ICCV 2025)<br>`whaohan/bpt` (CVPR 2025) | Research / `NOASSERTION` | Linux/CUDA-heavy (`flash-attn`, PyTorch) | Generate artist-style triangle topology via autoregressive tokenization: **AMT** (~50% compression, caps ~1,600 faces) and **BPT** (~75% compression, scales >8,000 faces). | **See engineering breakdown below** — unsuitable for production game UVs, quads, sharp edges, or LOD chains. | **SKIP FOR RETOPOLOGY** |

### Why Algorithmic / Parametric Quads Beat Neural Mesh Tools (`MeshAnythingV2` / `BPT`) for Games

1. **Triangles vs. Editable Quad Loops:** Both `MeshAnythingV2` (Adjacent Mesh Tokenization) and `BPT` (Blocked and Patchified Tokenization) emit **triangle meshes**, not clean quad edge loops. Without quad rings, you cannot cleanly slide joint loops, apply `bmesh.ops.planar_faces`, or compute predictable bevel/weighted-normal shading.
2. **Error Cascade Holes (`BPT`):** Grouping unvisited faces into compressed patch tokens allows >8k-face sequences, but a single hallucinated patch token during autoregressive decoding produces local non-manifold cracks or micro-holes.
3. **Zero UV Seams, Zero Material Slots, Zero LOD Consistency:** Autoregressive tokenizers emit geometry only—no UV unwrapping, no head texel priority, no preserved multi-material boundaries, and no topology-matched LOD0 -> LOD1 -> LOD2 chains.
4. **Silhouette & Scale Drift + Licensing:** Neural re-tokenization subtly rounds sharp mechanical edges, straps, and facial landmarks, while weights often carry ambiguous `NOASSERTION` / research-only terms and Linux-first CUDA extensions.
5. **Bottom Line:** Use **AutoRemesher / ReQuad / CurioMesh / QuadriFlow** to retopologize existing AI sculpts, and use **parametric `bpy`/`bmesh` code** to generate clean hard-surface props from scratch.

---

## 2. Code-Generated 3D `.obj` / `.glb` / `.fbx` Props & Environments

### Direct Answer: *"Can I use code to generate 3D `.obj` props?"*

**YES — unequivocally.** In fact, for stylized architectural kits, market stalls, lanterns, pillars, crates, tools, and modular environment props, **code-generated geometry is cleaner, faster, and cheaper for mobile GPUs than AI 3D generators.** Writing a parametric Python generator gives you **95–100% pure quads**, **0 non-manifold edges**, **UVs pre-aligned to a shared Trim Sheet**, **baked Vertex Colors**, and **Weighted Face Normals** *at birth*, and exports cleanly to `.obj`, `.glb`, and `.fbx`.

### Engineering Comparison of Code-to-3D Ecosystems

| Stack | Underlying Paradigm | Native Output Formats | Quad Topology & UVs at Birth? | Vertex Colors & Weighted Normals? | Ideal Use Case |
|---|---|---|---|---|---|
| **Blender Python (`bpy` + `bmesh` + Geometry Nodes)** | Polygonal BMesh + procedural modifier stack | `.obj`, `.glb`/`.gltf`, `.fbx`, `.blend` | **YES (Best-in-Class)** — exact `>= 95%` quad control, edge loops, seam marking, Trim Sheet UVs | **YES** — `BYTE_COLOR` `Col_Forge3D` + `edge.use_edge_sharp` + `WEIGHTED_NORMAL` modifier | **Production mobile game props, modular kits, trim-sheeted environments, Cycles OptiX baking** |
| **`build123d` / `CadQuery`** | Exact B-Rep CAD kernel (**Open Cascade / OCCT**) | `STEP`, `BREP`, `STL`, `3MF` (mesh via tessellation) | **NO** — OCCT tessellator emits uneven CAD triangle fans without clean UVs | **NO** — requires downstream CurioMesh/ReQuad + Blender UV/normal pass | Precision engineering, CNC/3D printing, complex filleted mechanical CAD assemblies |
| **`princeton-vl/infinigen`** (`7,558★`, BSD-3-Clause) | Procedural world & indoor generator built on Blender + Python + SDFs | `.blend`, `.obj`/`.glb`, Cycles renders + ground-truth labels | Partial — built for Cycles realism, often dense/subdivided unless heavily customized | Blender-native, but tuned for CV/robotics synthetic data, not 1-draw-call mobile budgets | Synthetic computer vision / robotics training datasets, offline high-poly source worlds |
| **`trimesh` + `manifold3d`** | Discrete triangle mesh processing + guaranteed-watertight C++ CSG booleans | `.obj`, `.glb`, `.stl`, `.ply` | **NO** — `manifold3d` booleans guarantee 0-non-manifold *triangles*, not quad edge loops | Partial (NumPy vertex colors, no modifier-based Weighted Normals or Cycles baking) | Fast watertight boolean CSG, SDF mesh ops, automated geometry/inertia/volume validation |

### Blender 5.2.1 LTS `bpy` / `bmesh` API Traps (Verified Against Local Binary)

When writing procedural prop generators for Blender 5.2.1 LTS:
- **Auto Smooth Removed (`Blender 4.1+`):** `Mesh.use_auto_smooth` and `Mesh.auto_smooth_angle` **do not exist** in Blender 5.2.1. To achieve crisp hard edges + smooth beveled planes:
  1. Smooth all polygons: `me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))`
  2. Mark edges with dihedral angle `>= 38°` (props) or `>= 42°` (characters) as sharp: `edge.use_edge_sharp = True` (via `bmesh` `e.smooth = False`).
  3. Add and apply the **`WEIGHTED_NORMAL`** modifier (`mod.weight = 50`, `mod.keep_sharp = True`, `mod.mode = 'FACE_AREA'`).
- **Vertex Color Attribute (`Col_Forge3D`):** Use `me.color_attributes.new(name="Col_Forge3D", type="BYTE_COLOR", domain="CORNER")` (replaces deprecated `vertex_colors`). Writing to `CORNER` (loop) domain preserves clean per-face-corner values across `.glb` and `.fbx` exports.
- **No `PIL` in Blender 5.2 Python 3.13:** Blender's embedded Python 3.13 has `numpy` and `scipy`, **not** `Pillow`. Use `scipy.ndimage.distance_transform_edt` + `bpy.data.images` inside Blender, or shell out to system `python` (`3.11.9`, which has `PIL 12.3.0`) for image compositing.
- **Headless Export:**
  - `.obj`: `bpy.ops.wm.obj_export(filepath=..., export_selected_objects=True, forward_axis='NEGATIVE_Z', up_axis='Y', export_normals=True, export_uv=True, export_colors=True)`
  - `.glb`: `bpy.ops.export_scene.gltf(filepath=..., export_format='GLB', use_selection=True, export_normals=True, export_attributes=True)`
  - `.fbx`: `bpy.ops.export_scene.fbx(filepath=..., use_selection=True, apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y', mesh_smooth_type='FACE', add_leaf_bones=False)`

### Free CC0 Commercial-Safe Asset Ecosystems ($0)

| Platform | Specialty | License | Best Role in Forge3D |
|---|---|---|---|
| **Poly Haven** | Hand-crafted photoreal 3D props, 8K PBR textures, studio HDRIs | **CC0** | High-poly bake sources & realistic reference HDRIs/PBR materials |
| **ambientCG** | Massive organized library of seamless PBR maps (Albedo, Normal, Roughness, AO) | **CC0** | Base tileable material layers when authoring Master Trim Sheets |
| **Kenney** | Thousands of unified chunky low-poly environment kits, props, UI, audio | **CC0** | Rapid blockout/kitbashing; re-UV onto Trim Sheet to avoid "asset-flip" look |
| **Quaternius** | Stylized low-poly characters, animals, modular kits + **Universal Animation Library 1 & 2** | **CC0** | **Primary free animation source** for Unity Humanoid retargeting & stylized kitbashing |

---

## 3. Do Ultra-Quality Props Hog Low-End Mobiles? (Mobile GPU Engineering Truth)

**Short Answer:** **NO — visual quality does NOT hog low-end mobile GPUs; wasteful *micro-triangles, unique textures, draw calls, and overdraw* do.** A 1,500-tri prop with Weighted Normals, Vertex Color AO/Curvature, and a shared 1024px ASTC Trim Sheet renders faster on a budget smartphone than a poorly optimized 400-tri prop with its own 2K texture and alpha-clipped leaves.

### How Low-End Mobile GPUs Work (ARM Mali-G52 & Qualcomm Adreno 610)

Budget mobile GPUs (e.g., **Mali-G52 MP1/MP2** on Helio G85/G88, **Adreno 610** on Snapdragon 665/680/685) use **Tile-Based Deferred / Binning Rendering (TBDR / GMEM)**:
1. **Binning Pass:** Every vertex is transformed and sorted into small screen tiles (`16x16` or `32x32` px), writing primitive tile lists to shared system **LPDDR4x RAM** (`~14–34 GB/s` shared with CPU/OS — no dedicated VRAM!).
2. **Fragment Pass:** Each tile renders into ultra-fast on-chip SRAM (**Tile Buffer** on Mali, **GMEM** on Adreno), using hardware **Hidden Surface Removal** (`Forward Pixel Kill` on Mali, `LRZ` Low-Resolution Z on Adreno) to skip hidden opaque pixels before flushing the finished tile once to DRAM.
3. **Practical Hardware Limits (60 FPS Target):**
   - **Pixel Fillrate:** ~2.0–3.8 GPix/s; **Texel Fillrate:** ~4.0–7.6 GTex/s.
   - **Total Frame Draw Calls:** Keep **< 500–800 total** for 60 FPS; keeping **static environment props < 80 draw calls** preserves budget for characters, shadows, VFX, and UI.

### When "Ultra-Quality" Props Run at Locked 60 FPS

| Engineering Lever | How It Looks "Ultra-Quality" | Why Mali-G52 / Adreno 610 Loves It |
|---|---|---|
| **Clean Quad-to-Tri Silhouettes (`300–2,000` tris)** | Smooth curves at silhouette edges; clean quad flow prevents shading pinch | Large well-shaped triangles maximize **2x2 pixel quad utilization** and keep tile-binning lists tiny |
| **Weighted Face Normals** | Crisp planar sides + soft, light-catching beveled corners (looks like a high-poly sculpt) | **0 extra texture fetches & 0 extra VRAM** — shading is stored directly in vertex normals (`ModelImporterNormals.Import`) |
| **1 Shared `1024px` Master Trim Sheet + 1 Material** | Consistent handcrafted sandstone, teak, terracotta, brass, iron, and fabric bands across an entire bazaar | Unlocks Unity 6 **SRP Batcher** (`CBUFFER_START(UnityPerMaterial)`) + **GPU Instancing** -> **< 80 draw calls** for dozens of props |
| **Vertex Colors (`Col_Forge3D`: R=AO, G=Curvature, B=HeightGradient, A=Wind/Glow)** | Deep crevice occlusion, warm edge highlights, grounded bottom-to-top tonal gradient | **0 extra texture lookups, 0 extra VRAM** — streamed alongside vertex positions already fetched in Pass 1 |
| **ASTC `6x6` (Albedo/ORM) & `4x4` (Normal)** | Crisp color + clean normal gradients without blocky compression artifacts | Reduces LPDDR4x texture bandwidth by **4–6x** vs RGBA32, preventing thermal throttling |
| **Opaque Shaders Only** | Solid stylized materials (`ForwardLit`, `ShadowCaster`, `DepthOnly`) | Hardware **HSR / LRZ** culls occluded background pixels before fragment shaders ever run |
| **Baked Lightmaps / Probes + 1-Cascade Short Shadows** | Rich golden-hour bounce light & grounded hero shadows | Disable `Cast Shadows` on small clutter props so the shadow pass only transforms hero geometry |

### When Props Destroy FPS on Mobile

1. **Sub-Pixel Micro-Triangles (Raw AI Meshes / Untessellated CAD):** GPUs execute fragment shaders in **2x2 pixel quads** to compute `ddx`/`ddy` mipmap derivatives. When a triangle covers only 1 pixel (or `< 1` pixel), the GPU still shades **all 4 pixels** (**quad overshading** = up to 4x wasted ALU/texture bandwidth) while flooding the tile binner buffer in slow LPDDR4x RAM.
2. **Per-Prop Unique 2K/4K Textures:** 20 props × 3 unique 2K maps = hundreds of megabytes thrashing texture caches, breaking SRP Batcher / GPU Instancing, and spiking draw calls.
3. **Multiple Real-Time Shadow Lights:** Every additional shadow-casting light re-submits scene geometry and fills another shadow map.
4. **Stacked Alpha-Blended Transparency / Heavy Alpha Clipping:** Transparent/cutout foliage stacked over geometry defeats Mali Forward Pixel Kill and Adreno LRZ, forcing full fragment overdraw across every layer.

---

## 4. Stylized Workflows Research & Concrete Audit of Forge3D Chotu v1

### Open-Source Community Benchmarks Audited

1. **`arjun988/blender-skills` (`6,876★`, MIT)** — audited `.claude/skills/` directly via `gh api`:
   - **Shape Language (`cartoon-shape-language.md`):** Circles = friendly/approachable (hero silhouettes like Chotu), Squares = stable/reliable (bazaar stalls, sandstone pillars), Triangles = dynamic/dangerous; overlap big primary forms and forbid noisy micro-subdivision.
   - **Proportion Exaggeration (`stylized-style/SKILL.md`, `chibi-proportions.md`, `character-artist/SKILL.md`):** Stylized `4–6` heads (Chibi `2–4` heads); enlarged head (`25–40%` of height), expressive enlarged eyes, chunky hands, tapered limbs, oversized props for distance readability.
   - **Color Harmony (`stylized-style/SKILL.md`):** Strict **3–5 core colors + neutrals** with complementary/triadic accent contrast (e.g., deep maroon kurta + dark charcoal hair/pants + warm sandstone + bright cyan/saffron accents).
   - **Low-Poly, Retopo & Lookdev (`lowpoly-style/SKILL.md`, `lookdev-rig.md`, `npr-shaders.md`, `trim-sheets.md`):** Every face earns its place; single-segment bevels or auto-smooth `60°+`; `256–512px` props / `1024px` hero max; 3-point `COL_Lookdev_Lights` (Key / Fill / Rim); Fresnel rim (`warm` or `cool`) to separate silhouettes; Trim Sheets with `2–4px` gutters and Vertex Color tinting.
2. **Blender Studio Stylized Look-Dev:**
   - **Albedo Delighting:** Strip directional highlights and baked specular streaks out of albedo maps so scene lights and shaders own the shading.
   - **Pointiness / Curvature + Cavity AO:** Extract convex edge highlights (`Pointiness` / curvature) and color-tinted cavity AO (warm/cool crevice shadows rather than muddy black/gray) directly into vertex or shader data.
   - **3-Point + Cool Rim Lighting:** Warm key + soft fill + crisp cool rim light separating dark hair/shoulders from warm backdrops.
3. **Polycount Trim-Sheet & Face-Weighted Normals (FWN) Guides:**
   - Single-segment bevels + area-weighted vertex normals (`WEIGHTED_NORMAL`, `keep_sharp=True`) create high-poly-grade edge specular roll-off on low-poly meshes; hide UV seams in sharp interior crevices; **import normals in Unity (`ModelImporterNormals.Import`)** instead of recalculating them so custom weighted normals are preserved.

### Concrete Audit: Why Chotu v1 (`out\chotu_final\`) Felt "Cheap"

Inspecting `scripts/02_retopo_lods.py`, `scripts/03_uv_and_bake.py`, `scripts/03b_bake_expressions.py`, `scripts/showcase_chotu.py`, and the actual Chotu v1 outputs (`out\chotu_final\stage2.json`, `textures\albedo.png`, `showcase\chotu_showcase_sheet.png`, `showcase\chotu_before_after_lods.png`) exposed **5 concrete root causes**:

| # | Defect Observed in Chotu v1 | Exact Code / Artifact Cause | Visual Symptom in `chotu_showcase_sheet.png` |
|---|---|---|---|
| **1** | **QEM Diagonal Triangle Soup (`quad_ratio = 0.0`)** | `02_retopo_lods.py` lines 700–720: because `raw.glb` has `927,291 > 5,500` tris, `faceted` mode skipped `QuadriFlow` and `AutoRemesher`, running raw Collapse Decimate + `triangulate_mesh()`. `stage2.json` confirms `LOD0 = 2,592 tris`, **`quad_ratio = 0.0`**. | Stretched diagonal triangles across the kurta chest, cheeks, and pants (`ba_3_lod1_wire.png`) create **crumpled aluminum-foil facets** under flat shading. |
| **2** | **Baked White AI Specular Hair Streaks** | `03_uv_and_bake.py` lines 1317–1322 baked `Source_High`'s `Base Color` directly via `EMIT` with zero specular delighting. | Bright white/ice-blue triangles baked into the raw AI mesh stay permanently stamped across Chotu's dark charcoal hair in every pose and all 6 face close-ups. |
| **3** | **Missing `Col_Forge3D` Vertex Colors & Stylized Look-Dev Bake** | `03_uv_and_bake.py` wrote no `BYTE_COLOR` vertex attributes; `ao_mul` only multiplied flat gray `ao.png` inside Blender's Principled BSDF (unused by Unity `SimpleLit`). | Flat, chalky shading across the kurta, skin, and satchel—missing warm crevice depth, convex ridge highlights, and vertical grounded gradient. |
| **4** | **Flat 2D Sticker Expression Edges** | `03b_bake_expressions.py` lines 312–436 composited crisp SDF shapes directly onto uniform `base_skin` with no surrounding socket/lid AO or cheek warmth. | Eyes, brows, and open mouths look like sharp flat vector decals pasted onto faceted cheeks rather than seated in sculpted sockets. |
| **5** | **Weak Rim Separation & Blocky Handheld Props** | `showcase_chotu.py` lines 664–672 (`Showcase_CyanRim` `energy=165.0` against bright `#F6F2E9` cream backdrop + flat shading with no Fresnel rim) + primitive un-beveled duct-tape/gadget props in Pose 4. | Dark charcoal hair blends softly into the backdrop without crisp cyan rim carving; Pose 4 handheld props look blocky compared to the 2D reference sheet. |

### Exact Fixes Being Applied by `@char-refiner` and `@prop-architect`

| Owner | Target Files | Exact Fix Implemented |
|---|---|---|
| **`@char-refiner`** | `02_retopo_lods.py`, `budgets.json`, `forge3d.ps1` | Add `--style stylized_quad`; run **AutoRemesher 1.2.0** (`--adaptivity 1.0`, `--sharp-edge 60/75`) -> **QuadriFlow** fallback for BOTH `stylized_quad` and dense `faceted` inputs; preserve clean quads (no blind `triangulate_mesh`); use `planar_faces` + clamped shrinkwrap for clean `faceted` planes; apply `WEIGHTED_NORMAL` (`weight=50`, `keep_sharp=True`, sharp `>=38°/42°`) for `stylized_quad`. |
| **`@char-refiner`** | `03_uv_and_bake.py` | Bake `Col_Forge3D` (`BYTE_COLOR`, `CORNER`: `R=AO`, `G=Curvature`, `B=HeightGradient`, `A=1.0`); run **AI hair specular streak delighting** (isolating bright outliers inside dark charcoal regions while preserving eyes, shoe soles, and cyan glow); apply soft **Stylized Look-Dev Bake** (warm crevice AO + convex ridge lift + vertical gradient within Gate 17 `<= 18/255`). |
| **`@char-refiner`** | `03b_bake_expressions.py` | Add 2–3px warm skin-shadow socket/lid AO around eyes & under brows, subtle cheek/nose-tip blush, and sculpted teeth/tongue/lip shading matching the reference sheet. |
| **`@char-refiner`** | `05_strict_judge_qa.py`, `06_export_unity.py`, `Forge3DMobileImporter.cs`, `showcase_chotu.py` | Log `quad_ratio` & `has_vertex_colors`; export `Forge3D/StylizedMobile` shader manifest + set `ModelImporterNormals.Import` for weighted normals + `enableInstancing = true` on props; upgrade cool cyan/teal rim lighting, Pose 2/4 wrist rotations, beveled quad handheld props, and generate `chotu_v2_vs_v1_comparison.png`. |
| **`@prop-architect`** | `Forge3D_StylizedMobile.shader`, `trim_sheet_baker.py`, `prop_kit_generator.py`, `showcase_environment.py` | Author Unity 6 URP `Forge3D/StylizedMobile` shader (**SRP Batcher** + **GPU Instancing** + Vertex Color AO/Curvature/Gradient + cool-plum shadow tint + Fresnel rim + wind sway); Cycles-bake a **1024px 6-band Master Stylized Trim Sheet**; procedurally generate 4 cohesive Golden-Hour Bazaar props (`chai_cart_stall`, `jugaad_street_lantern`, `bazaar_arch_pillar`, `jugaad_workbench_prop`) in pure Blender `bpy`+`bmesh` with **`>= 95%` quads**, Weighted Normals, `Col_Forge3D`, Trim Sheet UVs, **1 shared material**, and `.obj`/`.glb` exports; assemble diorama + validate `chai_cart_stall` & `jugaad_street_lantern` through `forge3d.ps1 -Type prop -Style stylized_quad`. |
