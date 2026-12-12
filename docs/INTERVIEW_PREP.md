# Forge3D Technical Interview Prep & CV Reference

Use this cheat sheet when explaining **Forge3D** to Technical Artist, Game Tools Engineer, Pipeline TD, or Unity Developer interviewers.

---

## Ready-to-Use CV Bullet Points

> **Forge3D — Automated AI-to-Mobile 3D Asset & Rigging Pipeline** *(Python, Blender API/BMesh, Unity 6 C#/URP HLSL, PowerShell)*
> - Built a 6-stage headless Blender 5.2 + Cycles GPU pipeline reducing raw AI meshes by **99.7%** (`927K -> 2,326` tris, `99.3%` quads) with 3-LOD ladders, GPU texture baking, vertex-color AO/curvature/height channels (`Col_Forge3D`), and 22-bone Unity Mecanim rigging (`<= 4` weights/vert, `0.00 mm` cross-limb bleed).
> - Engineered a parametric **100%-quad** environment prop generator and 3D-sculpted `1024px` Master Trim Sheet baker paired with a custom SRP-Batcher + GPU-Instanced **Unity 6 Mobile URP HLSL shader** and automated `AssetPostprocessor` (`ASTC 6x6/4x4`, `LODGroup`, convex `_COL` colliders).
> - Designed an **18-Gate "Strict Judge" QA harness** validating manifold geometry, quad ratio (`>= 90%`), 6-pose deformation stretch, UV aspect-ratio distortion, and silhouette/color fidelity (`100/100 PASS`).

---

## Deep Technical Questions & Sharp Answers

### 1. Why did `927K` AI meshes wreck low-end mobile GPUs even before rigging?
- Budget mobile GPUs (**ARM Mali-G52**, **Qualcomm Adreno 610**) are **Tile-Based Deferred / Binning Renderers (TBDR)** sharing slow **LPDDR4x** system RAM with the CPU.
- Dense AI meshes produce **sub-pixel micro-triangles**. Because GPUs rasterize fragments in **2×2 pixel quads** (to compute `ddx`/`ddy` mip derivatives), a sub-pixel triangle forces shading across all 4 pixels (**quad overshading** = up to **4× wasted fragment ALU & texture bandwidth**) while overflowing tile-binner primitive lists.
- Clean `300–2,300`-tri quad meshes keep triangles well above 2×2 pixel size and slash binning memory traffic.

### 2. How do 100%-quad procedural props look rich without heavy textures or high polycounts?
Three zero-cost mobile tricks baked directly at mesh creation time:
1. **Weighted Face Normals (`WEIGHTED_NORMAL` + sharp edges `>= 38 deg`):** Stores studio-clean bevel highlights and crisp flat planes in vertex normals (`ModelImporterNormals.Import`), delivering a sculpted look with **0 extra texture fetches**.
2. **Vertex Color Channels (`Col_Forge3D`):** Packs hemisphere **AO (`R`)**, signed **curvature (`G`)**, normalized **height gradient (`B`)**, and **wind mask (`A`)** per loop — already streamed with vertex attributes (`0` extra VRAM textures).
3. **Single Shared `1024px` Master Trim Sheet (`Mat_Forge3D_BazaarTrim`):** Every prop maps at 1:1 world aspect ratio onto 6 shared bands so hundreds of `0`-bone static props render via **GPU Instancing** / **SRP Batcher** in `< 15` draw calls.

### 3. Why is UV Aspect-Ratio Distortion a real bug (and how does Gate 18 catch it)?
- A naive rectangular UV projection compresses an arbitrary `du_3d × dv_3d` wall face into `[0, 1] × band_height`, causing **5×–15× horizontal squishing** (stone bricks turn into vertical barcode lines).
- **Fix:** Scale `span_u = (du_3d / dv_3d) * (v_max - v_min)` for 1:1 texel density, and clamp narrow bevels (`< 2.5 cm`) into solid trim interiors.
- **Gate 18 (`uv_aspect_stretch`):** Measures median `|log2((du_uv / dv_uv) / (du_3d / dv_3d))|` across triangles and rejects any asset exceeding `0.85`.

### 4. Why did multi-part props lose walls during LOD1/LOD2 decimation, and how did you fix it?
- `repair_manifold_mesh` originally purged any disconnected island with `< max(8, 0.5% * largest)` faces — inadvertently deleting valid **closed 6-face (`8`-vert) box components** once QEM decimated a box wall down to its minimal 6 faces!
- Fix: Keep any closed 2-manifold shell (`>= 4` faces), skip unnecessary manifold sweeps when `nm == 0 && zero_area == 0 && loose == 0`, and weight-protect low-vertex structural box corners & beam endpoints in `build_protection_vertex_group`.

### 5. Why `.fbx` for characters vs `.obj`/`.glb` + `MaterialPropertyBlock` for expressions?
- Unity's `glTFast` imports rigged skeletons as **Generic** only; `.fbx` (`-Z` forward, `+Y` up) reliably constructs a valid **Mecanim Humanoid `Avatar`** for zero-effort retargeting with free Quaternius/Mixamo clips.
- Swapping 7 SDF-calibrated expression maps (`expr_happy` through `expr_winking`) via **`MaterialPropertyBlock`** (`FaceExpressionSwapper.cs`) costs **0 extra blendshape vertices, 0 extra facial bones, and 0 per-frame GC allocations**.

### 6. Why SRP Batcher + GPU Instancing + Baked Lightmaps let you fill a scene with 200+ props?
- Disable real-time `Cast Shadows` and real-time `Point Lights` on small clutter (bake lantern light pools into Lightmaps + Light Probes); keep `0` bones on static props so `Forge3D_StylizedMobile.shader` renders repeated lanterns/pillars/stalls in single instanced batches while `LODGroup` + Unity **Occlusion Culling** cull off-screen/distant geometry.
