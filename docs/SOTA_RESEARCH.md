# SOTA 2025–2026 Research & Engineering Verdict: 100% Free Local Windows 3D Mobile Pipeline

> **Target Machine (Empirically Verified):**
> - **GPU:** NVIDIA GeForce RTX 5060 Ti **16 GB VRAM** (`16311 MiB`, Blackwell **`sm_120`**, Driver `621.47`)
> - **System Python:** `3.11.9` with `torch 2.11.0+cu128` (`sm_120` active), `torchvision 0.26.0+cu128`, `PIL 12.3.0`, `numpy 2.4.6`, `uv`, `git`, `gh`
> - **CRITICAL BUILD CONSTRAINT:** **`nvcc`, `cl.exe` (MSVC), and `cmake` are NOT installed on this machine.** Any tool requiring C++/CUDA compilation from source will fail unless prebuilt `win_amd64` wheels exist or pure-PyTorch SDPA fallbacks are used.
> - **Blender:** `Blender 5.2.1 LTS` (embedded Python **`3.13.13`** — has `numpy` + `scipy`, **NO `PIL`/Pillow**; OptiX & CUDA both active on RTX 5060 Ti)
> - **AutoRemesher:** `1.2.0` preinstalled at `C:\AI\tools\autoremesher\autoremesher.exe` (full native headless CLI verified)
> - **Unity:** `Unity 6 (6000.6.5f1)` at `C:\AI\tools\Unity\Editor\6000.6.5f1\Editor\Unity.exe`

---

## Executive Verdict (Brutal Honesty)

Our initial plan is **architecturally strong**, but has **6 concrete blind spots / traps** that would cause silent failures or suboptimal rigs on this exact RTX 5060 Ti + Blender 5.2.1 + Unity 6 machine:

1. **Creature AI Rigging Breakthrough (2026):** Do **NOT** default blindly to `UniRig` (which requires `spconv`, `torch_scatter`, `torch_cluster`, and `flash_attn` — broken out-of-the-box on Windows + Blackwell `sm_120` without `nvcc`). **Use `VAST-AI-Research/SkinTokens` (TokenRig, May 2026, MIT)** as the primary creature AI rigger — it is the official successor to UniRig from the same team, has **ZERO `spconv` / `torch_scatter` / `torch_cluster` / `pytorch3d` dependencies**, delivers **98–133% better skinning accuracy** (eliminates cross-limb bleeding via GRPO RL), fits in **14 GB VRAM** (safe on our 16 GB RTX 5060 Ti), and needs only a tiny 6-line PyTorch SDPA shim to eliminate `flash-attn` compilation. Keep **`UniRig` + PR #70 Blackwell Recipe** (`spconv-cu124==2.3.8` wheel + SDPA shim) as the 8 GB VRAM backup.
2. **Humanoid Rigging Verdict:** Keep **Blender Anatomical Landmark Auto-Fit + 10x Voxel-Proxy Weight Transfer + Surgical Limb Isolation (`04_rig_humanoid.py`)** as our **Tier-1 Primary Humanoid Rigger** (3s runtime, 0 GB VRAM, 100% deterministic Unity Mecanim Humanoid T-pose skeleton, zero dependency fragility). Treat **`Make-It-Animatable` (v2, MIT)** as an optional Tier-2 AI fallback for extreme proportions/non-T-pose characters, and **Reallusion AccuRIG** (`04d_normalize_accurig.py`) as the human-in-the-loop escape hatch. **Hard-disqualify `RigAnything`** (non-commercial Adobe license) and **skip `Puppeteer`/`MagicArticulate`** (broken on Windows without MSVC due to `mesh2sdf` + CUDA 11.8 + `pytorch3d`).
3. **Retopology Upgrade:** Blender's built-in `QuadriFlow` frequently pinches thin AI fingers/ankles and cannot use painted density maps. Wire our already-installed **`AutoRemesher 1.2.0`** CLI (`--target-quads <tris/2> --adaptivity 1.0`) as a verified all-quad option alongside Collapse Decimate fallback, and note **`ReQuad` v0.11.3 (`mlstr0m/requad`, QuadWild bi-MDF, GPL-3.0)** as the #1 drop-in free Blender upgrade (prebuilt Windows binary, vertex-color Paint Density, 3.2% count accuracy, headless `blender -b` support). Skip neural retopo (`MeshAnythingV2`/`BPT`/`FastMesh`) and `Instant Meshes`.
4. **Blender 5.2.1 LTS Breaking Traps (Verified Locally):**
   - `BLENDER_EEVEE_NEXT` **does not exist** in Blender 5.2.1 (`TypeError`). Valid engines are `'BLENDER_EEVEE'`, `'BLENDER_WORKBENCH'`, `'CYCLES'`.
   - **`PIL` (Pillow) is NOT installed** in Blender 5.2.1's embedded Python 3.13 (`numpy` and `scipy` ARE). Use `scipy.ndimage.distance_transform_edt` + `numpy` inside Blender for 16px bake dilation & ray-miss inpainting; shell out to system `python` (which has `PIL 12.3.0`) for QA contact sheet text/banner composition.
   - `bpy.ops.uv.pack_islands(..., scale=False)` is **mandatory** after boosting head UV islands by 2.5x — leaving `scale=True` silently wipes out the head texel boost!
5. **Unity 6 URP Channel Packing & FBX vs glTF Trap:**
   - **Keep `.fbx` for Humanoid/Rigged characters** (Unity `glTFast` imports `.glb` rigs as Generic only, never auto-building Humanoid Avatars). Use `gltfpack` (MIT, prebuilt Windows binary v1.3) only if streaming static GLBs at runtime.
   - In **Unity 6 `URP/Lit`**, packing `mask_orm.png` as **`R=Metallic, G=AO, B=0, A=Smoothness (1-Roughness)`** allows binding that ONE linear texture (`sRGB=false`) to **both** `_MetallicGlossMap` and `_OcclusionMap`. In **`URP/SimpleLit`** (`faceted` style), those slots do NOT exist — bind `_BaseMap` + low `_Smoothness` (`0.15–0.25`) instead.
6. **Coordinate Convention Trap (`-Y` Forward):** In Blender, when a character faces **`-Y`** (which exports to Unity **`+Z`** forward via `axis_forward='-Z', axis_up='Y'`), **character LEFT = `+X`** and **character RIGHT = `-X`**. Inverting this breaks Unity Humanoid mapping and mirrors animations.

---

## 1. Auto-Rigging & Skinning Comparison (2025–2026)

Every repository below was audited directly via `gh api`, PyPI wheel metadata, and HuggingFace model cards on `2026-12-06`.

| Solution | Repo / Source | Stars | License (Code / Weights) | Commercial Safe for Games? | Key Dependencies / Windows RTX 5060 Ti (`sm_120`, no `nvcc`/`cl`) Status | VRAM | Unity Humanoid? | Verdict |
|---|---|---:|---|---|---|---|---|---|
| **Blender Landmark + 10x Voxel-Proxy (`04_rig_humanoid.py`)** | Local (`bpy` 5.2.1) | — | Built-in | **YES** ($0) | **Zero external deps**, 100% deterministic, ~3s runtime. | 0 GB | **100% Native** (22-bone exact Mecanim) | **WINNER: Primary Humanoid Rigger** |
| **SkinTokens / TokenRig** *(2026 successor to UniRig)* | `VAST-AI-Research/SkinTokens` | 753 | MIT (Michelangelo subdir GPL-3.0) / HF `MIT` | **YES** (tool outputs not GPL-encumbered) | **NO `spconv`, NO `torch_scatter`, NO `torch_cluster`, NO `pytorch3d`!** Needs only 3 tiny patches (see below: SDPA shim for `flash_attn`, bind `127.0.0.1`, tail fix in Blender). Native CLI `demo.py --input --output --use_transfer`. | ~14 GB (fits 16 GB) | Outputs 52-joint Mixamo/VRoid template for humanoids + arbitrary skeletons for creatures | **WINNER: Primary Creature AI Rigger** |
| **UniRig** *(SIGGRAPH 2025)* | `VAST-AI-Research/UniRig` | 2,507 | MIT / HF `MIT` | **YES** | **Broken out-of-the-box on Blackwell** (Issues #69/#70), **BUT proven working on Windows RTX 5060/5090 via PR #70**: `torch cu128` + `spconv-cu124==2.3.8` (`cp311-win_amd64` wheel EXISTS!) + `nvidia-cuda-runtime-cu12` + SDPA shim + CPU fallback for `torch_scatter`/`fps()` + `bpy==4.2`. | ~8 GB | Needs bone-rename map for Humanoid; great for creatures | **WINNER: Backup Creature AI Rigger (8 GB)** |
| **Make-It-Animatable v2** *(CVPR 2025 Highlight)* | `jasongzy/Make-It-Animatable` (`v2` branch, Nov 2026) | 506 | MIT / HF `Apache-2.0` (Mixamo ref FBX follows Adobe ToS) | **YES** (for rigged game assets) | **Medium-Hard on Windows `sm_120`**: requires `torch-cluster`, `pytorch3d==0.7.8+pt2.8.0cu129` (miropsota index), `xformers`, `bpy==4.3.0`. `<1s` inference once installed. Also wrapped by `PozzettiAndrea/ComfyUI-UniRig` (440★). | ~6–8 GB | **Native Mixamo** (maps 1:1 to Unity Humanoid) | **Optional Tier-2 AI Humanoid Fallback** (non-T-pose / stylized edge cases) |
| **Puppeteer** *(NeurIPS 2025 Spotlight)* | `Seed3D/Puppeteer` | 467 | Apache-2.0 / HF `Apache-2.0` | **YES** | **BROKEN on this PC**: pins PyTorch 2.1.1 + CUDA 11.8 (no `sm_120`!), `mesh2sdf==1.1.0` (**0 Windows `cp311` wheels**), `flash-attn==2.6.3`, `torch-scatter`, `pytorch3d`, `xformers==0.0.23`. | ~12–16 GB | Generic skeleton | **SKIP** (compilation nightmare without MSVC/nvcc) |
| **MagicArticulate** *(CVPR 2025)* | `Seed3D/MagicArticulate` | 418 | Apache-2.0 / HF `Apache-2.0` | **YES** | **Skeleton only (NO skinning weights!)** + requires `mesh2sdf==1.1.0` (no Windows `cp311` wheel). Superseded by Puppeteer & SkinTokens. | ~10 GB | Generic skeleton only | **SKIP** |
| **RigAnything** *(SIGGRAPH TOG 2025)* | `Isabella98Liu/RigAnything` | 179 | **Adobe Research License** | **NO (NON-COMMERCIAL ONLY)** | Disqualified by license. | ~12 GB | Generic | **HARD DISQUALIFIED** |
| **Reallusion AccuRIG** | Standalone Windows GUI | — | Free EULA | **YES** (game assets safe) | **No free CLI** (GUI-only 5-step wizard). Very accurate finger/body detection. | Minimal | **Native Unity Humanoid** | **Keep `04d_normalize_accurig.py`** as manual hero escape hatch |
| **Adobe Mixamo** | Web App | — | Free Adobe ToS | **YES** (game assets safe) | **Cloud-only, manual web upload, no API/CLI**, fails on detached props/bags, humanoids only. | Cloud | **Native Unity Humanoid** | **Use for FREE animations**, not automated rigging |

### Mandatory Engineering Patches for `setup_ai_rigger.ps1` & `04b_rig_creature.py`

#### Option A (Recommended Primary): `VAST-AI-Research/SkinTokens` in isolated `uv` Python 3.11 venv
1. **Environment:** `uv venv C:\AI\mobile_3d_pipeline\.venv_rigger --python 3.11` -> install `torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128` (native Blackwell `sm_120`, avoids `torch 2.11` `weights_only` surprises, or reuse `2.11.0+cu128` with `weights_only=False`), then `requirements.txt` (`bpy==4.2.0` from `https://download.blender.org/pypi/` — **do NOT let pip pull `bpy==5.3.0` which is `cp313`-only!**).
2. **Patch 1 — Eliminate `flash-attn` compilation (CRITICAL, no `nvcc`!):**
   - In `src/model/tokenrig.py`: replace `attn_implementation="flash_attention_2"` with `attn_implementation="sdpa"`.
   - Inject a pure-PyTorch `flash_attn` shim module (or replace `flash_attn_func` in `src/model/tokenrig.py` and `src/model/skin_vae/attention_processor.py`) backed by `torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)` — runs on RTX 5060 Ti Tensor Cores with zero compilation!
3. **Patch 2 — Security Fix (GitHub Issue #7 & #16):**
   - `src/server/bpy_server.py` listens on `0.0.0.0:59876` and runs `torch.load(weights_only=False)` on HTTP bodies (unauthenticated LAN RCE!). Patch host to **`127.0.0.1`**!
4. **Patch 3 — Bone-Tail Export Bug (GitHub Issue #8):**
   - `SkinTokens` has a known bug in `src/rig_package/parser/bpy.py::make_asset()` that places exported bone tails inconsistently (joint heads and hierarchy are accurate). In `04b_rig_creature.py`, import the SkinTokens `.glb` into Blender 5.2 and normalize bone tails (point each parent tail to its single child's head, or average children's heads for branching bones; leaf bone tail = `head + 0.1 * parent_dir`), strip `glTF_not_exported` nodes, enforce `<= 4` weights/vert, normalize to `1.0`, and transfer weights to `Mesh_LOD1`/`Mesh_LOD2`.
5. **Known Constraint (GitHub Issue #12):** Do **NOT** pass `--use_skeleton` on arbitrary non-Mixamo creature rigs (it scrambles bone-order skin mapping). Use full unified generation (`python demo.py --input <in.glb> --output <out.glb> --use_transfer --use_postprocess`).

#### Option B (Verified Backup, 8 GB VRAM): `VAST-AI-Research/UniRig` with PR #70 Blackwell Recipe
If SkinTokens ever hits a VRAM ceiling or user requests a lighter 8 GB model:
- Install `spconv-cu124==2.3.8` (**verified `cp311-win_amd64` wheel on PyPI!** — NEVER `spconv-cu120`, which crashes on Blackwell!) + `nvidia-cuda-runtime-cu12` + `nvidia-cublas-cu12`, and register their `bin/` paths via `os.add_dll_directory()`.
- Apply UniRig PR #70: `flash_attn` SDPA shim, `enable_flash: False` in `unirig_skin.yaml`, `eager` attention in `unirig_ar_350m_*.yaml`, CPU fallback for `torch_scatter.segment_csr` and `fps()`, and `weights_only=False` for `torch.load`.

---

## 2. AI Mesh Fixing, Retopology & UV Unwrapping Comparison

| Tool | Repo / Binary | License | Windows Headless CLI? | Strengths | Weaknesses / Traps | Verdict |
|---|---|---|---|---|---|---|
| **Blender Voxel Remesh + QuadriFlow** | Built-in Blender 5.2.1 | GPL-2.0+ | **YES** (`blender -b`) | Zero deps, instant watertight manifold via Voxel Remesh (`voxel_size = height * 0.004`). | QuadriFlow ignores vertex groups (starves faces/joints) and pinches thin fingers/straps/ears. | **Keep** as fast built-in Tier-1 + Collapse Decimate fallback |
| **AutoRemesher 1.2.0** *(Already installed!)* | `C:\AI\tools\autoremesher\autoremesher.exe` (`huxingyi/autoremesher`, 3,750★) | **MIT** | **YES** (`-i`, `-o`, `--target-quads`, `--adaptivity 1.0`, `--sharp-edge`, `--report`) | **Already on disk!** Curvature-adaptive (`--adaptivity 1.0`) puts denser quads on faces & joints automatically. | Takes `.obj` only; `--target-quads` is QUADS (`target_tris // 2`); occasionally leaves minor non-manifold holes requiring Blender cleanup. | **USE NOW** as `--remesher autoremesher` option in `02_retopo_lods.py` |
| **ReQuad v0.11.3** *(QuadWild bi-MDF)* | `mlstr0m/requad` (Aug 2026) | GPL-3.0 | **YES** (`blender -b`, prebuilt `requad-0.11.3-windows_x64.zip`) | **Best free quad topology in 2026**: Paint Density via vertex colors (exact head/joint control!), Symmetry X, flow guides, 3.2% count error (beats Quad Remesher 1.4.1 on angles/aspect!). | Requires one-time Blender extension install (`requad-0.11.3-windows_x64.zip`). | **#1 Recommended Optional Retopo Upgrade** |
| **CurioMesh v1.0.0** | `CurioCrafter/CurioMesh` (Dec 2026, 86★) | GPL-3.0 | **YES** (prebuilt `curiomesh-1.0.0-blender-5.2-extension.zip` + `curiomesh_run.py`) | Built specifically for **Blender 5.2**; part-by-part camera-verified all-quad retopo — shines on hard-surface props/vehicles/multi-part scans. | Overkill/slower for simple organic characters. | **Recommended Upgrade for Hard-Surface Props/Vehicles** |
| **Instant Meshes** | `wjakob/instant-meshes` (2022, 6,333★) | Custom BSD-like | YES | Fast field-aligned preview. | Unmaintained since 2022; produces frequent T-junctions/holes on noisy AI scans. | **SKIP** (superseded by AutoRemesher & ReQuad) |
| **MeshAnythingV2 / BPT / FastMesh** | ICCV 25 / CVPR 25 / 3DV 26 | `NOASSERTION` (research) | Linux/CUDA heavy | Good for ultra-low-poly (<1.6k) stylized toy generation. | Non-commercial/unclear license, FlashAttn/Linux deps, silhouette drift, caps at ~1.6k–8k noisy tris without UV/animation loops. | **SKIP** |
| **xAtlas (`xatlas==0.0.11`)** | `jpcy/xatlas` (2,646★) | **MIT** | **YES** (`cp311-win_amd64` wheel on PyPI) | Guaranteed zero-overlap UV parameterization; great for props/lightmaps. | Over-fragments organic characters into tiny charts (hurts mipmap seams & makes contiguous head UV boost harder). Not in Blender's Python 3.13. | **Optional for Props**; Blender seam-cut + pack is better for Characters |
| **Ministry of Flat** | Quel Solaar | Free GUI / **PAID CLI** | **NO ($0 tier)** — `UnwrapConsole3.exe` requires paid license | Artist-like automatic unwraps. | **CLI is NOT free.** | **SKIP** (violates $0 automated requirement) |

### Critical UV & Baking Fixes for `@mesh-pipeline` (`03_uv_and_bake.py`)
1. **Verified AutoRemesher 1.2.0 CLI flags** (probed directly on `C:\AI\tools\autoremesher\autoremesher.exe`):
   ```powershell
   autoremesher.exe -i in.obj -o out.obj --target-quads <target_tris/2> --adaptivity 1.0 --sharp-edge 90.0 --edge-scaling 1.0 --report stats.txt
   ```
   Always run a quick Blender `bmesh` manifold check + `fill_holes` / `recalc_face_normals` after importing AutoRemesher output.
2. **Head UV Texel Boost Trap (`pack_islands`):** After cutting the neck seam and scaling head UV islands linearly by `2.5x`, you **MUST** call:
   ```python
   bpy.ops.uv.pack_islands(margin=0.02, rotate=True, scale=False)
   ```
   Leaving `scale=True` (the default!) silently re-normalizes island scale and destroys your `>= 1.8x` head texel density ratio!
3. **No Pillow in Blender 5.2.1:** Blender 5.2's embedded Python 3.13 has **`numpy` + `scipy`**, **NOT `PIL`**. Implement 16px margin dilation + ray-miss inpainting directly via **`scipy.ndimage.distance_transform_edt`** on the `bpy.data.images[...].pixels[:]` NumPy buffer (~50 ms, zero external deps, handles both outside-island padding and inside-island black ray-miss holes cleanly!).
4. **Cycles OptiX Baking Settings (Blender 5.2.1 Verified):**
   - `scene.render.engine = 'CYCLES'`, `scene.cycles.device = 'GPU'`, `prefs.compute_device_type = 'OPTIX'` (fallback `'CUDA'`).
   - Normal map: `type='NORMAL'`, `normal_space='TANGENT'`, `normal_r='POS_X'`, `normal_g='POS_Y'`, `normal_b='POS_Z'` (**OpenGL `+Y` for Unity!**), bake to a `float_buffer=True` (16/32-bit) image first, dilate/inpaint in float32, then save 8-bit/16-bit PNG (`color_mode='RGB'`, non-color space) to eliminate 8-bit quantization stair-stepping on smooth faces!
   - Albedo: `type='DIFFUSE'`, `use_pass_direct=False`, `use_pass_indirect=False`, `use_pass_color=True` (100% unlit base color).
   - AO: `type='AO'` (`samples=32–64`, `use_denoising=False` on bake or mild denoiser; watch for dark armpits/bag contact shadows — limit AO distance to ~`0.25 * height` so bags don't turn the back pitch black!).
   - **Cage Extrusion:** Always build an explicit smooth displaced `Bake_Cage` copy of the target LOD mesh (smooth normals + displace `~0.015 * height`, clamp self-intersections around fingers/armpits) and pass `use_cage=True, cage_object=cage_obj`.

---

## 3. Blender 5.2.1 LTS & Unity 6 (`6000.6.5f1`) Mobile URP Best Practices

### Blender 5.2.1 LTS Pitfalls (Verified Against Installed Binary)
- **Render Engine Enum:** `BLENDER_EEVEE_NEXT` was **removed** in Blender 5.x (renamed back to **`BLENDER_EEVEE`**). Valid enum values: `('BLENDER_EEVEE', 'BLENDER_WORKBENCH', 'CYCLES')`. For fast 10-panel Strict Judge QA contact sheets (`05_strict_judge_qa.py`), use **`BLENDER_WORKBENCH`** or **`BLENDER_EEVEE`** (~2s for 10 frames) + shell out to system `python` (which has `PIL 12.3.0`) to stitch the PNG grid and draw the GREEN `PASSED` / RED `REJECTED` scorecard banner!
- **Python 3.13 ABI:** Do not try to `sys.path.append` system Python 3.11 C-extensions (like `PIL` or `torch`) into Blender 5.2's Python 3.13 — they will crash on ABI mismatch. Use Blender's built-in `numpy` + `scipy` inside Blender, or invoke system `python` via `subprocess`.
- **Enum Strictness:** Always pass UPPERCASE enum strings (`'CYCLES'`, `'OPTIX'`, `'FBX_SCALE_ALL'`, `'TANGENT'`).
- **FBX Export Verified Properties:** `bpy.ops.export_scene.fbx` in Blender 5.2.1 supports all required flags: `use_selection=True`, `apply_scale_options='FBX_SCALE_ALL'`, `axis_forward='-Z'`, `axis_up='Y'`, `add_leaf_bones=False`, `use_armature_deform_only=True`, `bake_anim=False`, `mesh_smooth_type='FACE'` (or `'EDGE'`).

### Unity 6 (`6000.6.5f1`) Mobile URP Best Practices
1. **FBX vs glTF (`gltfpack`):**
   - **Humanoid & Creature Rigged Assets -> `.fbx`:** Unity's native FBX importer automatically creates a valid Mecanim `Avatar` (`Avatar.isValid && Avatar.isHuman`) when `ModelImporterAnimationType.Human` is set and our 22 Mecanim bone names match. Unity's `glTFast` imports `.glb` skeletons as **Generic only** (breaks drag-and-drop Humanoid animation retargeting!).
   - **Static Runtime-Streamed Props -> Optional `gltfpack` (`zeux/meshoptimizer` v1.3, MIT, prebuilt `gltfpack-windows.zip`):** Use `gltfpack -i prop.glb -o prop_opt.glb -cc` only if loading GLBs dynamically at runtime. For standard Editor-imported mobile FBXs, Unity's built-in `ModelImporterMeshCompression.Medium` + `optimizeMeshPolygons = true` + `optimizeMeshVertices = true` + `isReadable = false` already handles mesh optimization cleanly.
2. **URP Texture Channel Packing (CRITICAL — Avoid Inverted Roughness/Metallic!):**
   - **`Universal Render Pipeline/Lit` (`detailed` mode):**
     - Pack `mask_orm.png` as **`R = Metallic, G = AO, B = 0, A = Smoothness (1.0 - Roughness)`**.
     - Import `mask_orm.png` with `sRGBTexture = false`, `alphaIsTransparency = false`.
     - Assign `mask_orm.png` to **BOTH** `_MetallicGlossMap` AND `_OcclusionMap`! Set `_Smoothness = 1.0f`, `_OcclusionStrength = 1.0f`, and call `mat.EnableKeyword("_METALLICSPECGLOSSMAP")` + `mat.EnableKeyword("_NORMALMAP")`.
   - **`Universal Render Pipeline/SimpleLit` (`faceted` stylized mode):**
     - `SimpleLit` does **NOT** read `_MetallicGlossMap` or `_OcclusionMap`. Bind `_BaseMap` (albedo), optional `_BumpMap`, and set `_Smoothness = 0.2f` (matte stylized finish).
3. **Android Mobile ASTC Compression Matrix (`Forge3DMobileImporter.cs`):**
   - `albedo.png`: `sRGBTexture = true`, `mipmapEnabled = true`, `isReadable = false`, Android override **`TextureImporterFormat.ASTC_6x6`**.
   - `normal.png`: `TextureImporterType.NormalMap`, `sRGBTexture = false`, `isReadable = false`, Android override **`TextureImporterFormat.ASTC_4x4`** (4x4 prevents blocky face shading artifacts!).
   - `mask_orm.png`: `sRGBTexture = false`, `isReadable = false`, Android override **`TextureImporterFormat.ASTC_6x6`**.
   - **Mesh Import:** `isReadable = false`, `meshCompression = ModelImporterMeshCompression.Medium`, `skinWeights = ModelImporterSkinWeights.FourBones`, `importBlendShapes = false` (unless needed), `importCameras = false`, `importLights = false`.
4. **Coordinate & Bone Convention Check (`@rigger` + `@qa-unity`):**
   - Blender facing **`-Y`** -> Unity facing **`+Z`** (`axis_forward='-Z', axis_up='Y'`).
   - Character **LEFT** = **`+X`** in Blender; Character **RIGHT** = **`-X`** in Blender.
   - Armature root at `(0,0,0)` with scale `(1,1,1)` and zero rotation; all 15 mandatory Mecanim bones (`Hips, Spine, Chest, Neck, Head, Left/RightUpperArm, LowerArm, Hand, UpperLeg, LowerLeg, Foot`) present with clean T-pose arms (`±5°` horizontal).
5. **100% Free Commercial-Safe Animation Libraries for Unity Humanoid:**
   - **Quaternius Universal Animation Library 1 & 2 (CC0 1.0 Public Domain):** Hundreds of game-ready locomotion, combat, jump, crouch, and emote clips. Zero attribution required, 100% commercial-safe, instant Unity Humanoid retargeting.
   - **Adobe Mixamo (Free):** Thousands of mocap clips. Download as **FBX for Unity (Without Skin)**, set Rig -> **Humanoid**, and drop directly onto any Animator Controller driving characters from our pipeline.
