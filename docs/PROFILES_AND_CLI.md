# Forge3D Profiles & CLI Reference

All asset profiles live in [`config/budgets.json`](../config/budgets.json) and can be inspected at any time with:

```bash
python forge3d.py --list-profiles
```

---

For `--device low`, `--glb-lods`, `--trim-dir`, `--ref-rig` and `--slot`, see [Mobile materials](MOBILE_MATERIALS.md).

For image input and local reconstruction, see [Image to mobile asset](IMAGE_TO_3D.md).

## Asset Profiles

Pass `--profile <name>` to set target triangle budgets, texture resolution, height normalization, and the appropriate auto-rigging / collider strategy.

| `--profile` | Mapped Budget Profile | Default LOD0 / LOD1 / LOD2 Tris | Texture Size | Max Bones | Head Texel Boost | Default Height | Rigging / Collider Strategy |
|---|---|---:|---:|---:|---:|---:|---|
| `hero` | `hero` | `5,000` / `2,500` / `1,200` | `1024px` | `55` (`28` stylized) | `2.5x` | `1.65 m` | Unity Mecanim Humanoid + <= 4 weights/vert + joint edge loops |
| `humanoid` | `hero` | `5,000` / `2,500` / `1,200` | `1024px` | `55` (`28` stylized) | `2.5x` | `1.65 m` | Alias of `hero` |
| `npc` | `npc` | `3,500` / `1,800` / `800` | `1024px` | `55` (`28` stylized) | `2.2x` | `1.65 m` | Unity Mecanim Humanoid + <= 4 weights/vert |
| `clothes` | `clothes` | `2,000` / `1,000` / `500` | `1024px` | `28` | `1.0x` | native | Shared skeleton weight transfer & limb-bleed removal |
| `creature` | `creature` | `4,000` / `2,000` / `800` | `1024px` | `55` (`35` stylized) | `1.5x` | native | `SkinTokens` (optional) or Blender PCA spine auto-rig |
| `animal` | `creature` | `4,000` / `2,000` / `800` | `1024px` | `55` (`35` stylized) | `1.5x` | native | Alias of `creature` |
| `prop` | `prop` | `4,500` / `2,000` / `800` | `1024px` | `0` (cap `16`) | `1.0x` | native | Static prop + <= 128-tri convex `_COL` collider |
| `vehicle` | `vehicle` | `4,500` / `2,200` / `900` | `1024px` | `0` (cap `16`) | `1.0x` | native | Static vehicle + <= 128-tri convex `_COL` collider |
| `weapon` | `weapon` | `2,000` / `1,000` / `450` | `1024px` | `0` (cap `4`) | `1.0x` | native | Static weapon + <= 64-tri convex `_COL` collider |

### Modular `clothes` Slot Budgets

Configured under `profiles.clothes.slot_budgets` in [`config/budgets.json`](../config/budgets.json):

| Slot | LOD0 Max Tris | LOD1 Max Tris | LOD2 Max Tris |
|---|---:|---:|---:|
| `hair` | `900` | `500` | `260` |
| `hands` | `900` | `520` | `280` |
| `top` | `1,800` | `950` | `480` |
| `bottom` | `1,400` | `750` | `380` |
| `shoes` | `1,200` | `650` | `340` |
| `accessory` | `1,000` | `520` | `280` |

---

## CLI Flags (`forge3d.py`)

```text
python forge3d.py [input_model] [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `input_model` | *(required unless `--list-profiles`)* | Input mesh path (`.glb`, `.gltf`, `.fbx`, `.obj`). |
| `--list-profiles` | `false` | Print all configured profiles and budget defaults from `config/budgets.json`, then exit. |
| `--tris INT` | `0` | Target `LOD0` triangle count (`0` uses the profile default; `LOD1` and `LOD2` scale automatically). |
| `--profile NAME` | `hero` | Asset profile: `hero`, `humanoid`, `npc`, `clothes`, `creature`, `animal`, `prop`, `vehicle`, `weapon`. |
| `--name STR` | input stem | Asset output name prefix used for files and `out/<name>/`. |
| `--out DIR` | `./out/<name>` | Destination directory for stage `.blend` files, logs, textures, QA renders, and exports. |
| `--format LIST` | `fbx,glb` | Comma-separated export formats (`fbx`, `glb`, `obj`). Produces both `_quad` and `_tri` variants plus `.fbx` bundle. |
| `--lods INT` | `3` | Number of LOD meshes to generate (`1`..`4`). |
| `--sharp-angle DEG` | `38.0` | Normal-angle threshold in degrees for sharp/hard edge preservation and weighted normals. |
| `--symmetry MODE` | `auto` | X-axis symmetry detection & mirroring mode: `auto`, `on`, `off`. |
| `--rig MODE` | `auto` | Auto-rigging mode: `auto` (driven by profile), `on`, or `off`. |
| `--remesher NAME` | `auto` | Retopology backend: `auto`, `autoremesher`, `quadriflow`, `decimate`. |
| `--style PRESET` | `auto` | Baking & shading preset: `auto`, `detailed`, `faceted`, `stylized_quad`. |
| `--height METERS` | `-1.0` | Target normalized height in meters (`-1` uses profile default, `0` keeps native source scale). |
| `--pivot MODE` | `bottom` | Origin grounding mode: `bottom` (`Z = 0` min bound) or `center`. |
| `--facing AXIS` | `auto` | Override detected forward axis: `auto`, `-Y`, `+Y`, `+X`, `-X`. |
| `--tex-size PX` | `0` | Override baked texture resolution in pixels (`0` uses profile default, typically `1024`). |
| `--no-delight` | `false` | Disable directional albedo delighting pass during texture baking. |
| `--stylize-bake` | `false` | Apply optional stylized crease / bilateral smoothing look-dev pass on albedo. |
| `--hard-flat` | `false` | Use flat shading instead of weighted face normals. |
| `--with-fingers` | `false` | Add 6 Mecanim finger/thumb bones on humanoid rigs (`28` total deform bones instead of `22`). |
| `--skip-qa` | `false` | Skip Stage 5 Honest Quality Checks before export. |
| `--force` | `false` | Export even if Honest Quality Checks return a `FAILED` verdict. |
| `--preview` | `false` | Render an additional `preview_phase1.png` side-by-side + texture sheet overview. |
| `--blender PATH` | `""` | Explicit path to the Blender `4.2+` / `5.x` executable (overrides `FORGE3D_BLENDER` and `PATH`). |

---

## Honest QA Verdict & Exit Codes

Stage 5 ([`scripts/05_strict_judge_qa.py`](../scripts/05_strict_judge_qa.py)) renders normal-lit turntable + close-up views of `Source` vs `LOD0` and evaluates silhouette IoU, normal-lit SSIM, multi-scale CIE Lab gradient perceptual distance (or neural LPIPS if `torch` + `lpips` are installed), close-up feature recall, 3D BVH outlier clusters, manifoldness, UV coverage/overlap, and skin weight limits.

| Exit Code | Meaning |
|---:|---|
| `0` | Pipeline succeeded; Honest QA `PASSED` (or `--skip-qa` / `--force` used) and dual quad+tri exports written. |
| `1` | Invalid CLI usage, missing input/Blender executable, or Blender stage runtime failure (last 20 log lines printed). |
| `2` | Honest QA **rejected** export because significant silhouette, close-up detail, or 3D feature loss occurred. Inspect `<out>/qa/<name>_qa_comparison.png`. |

---

## Common Recipes

```bash
# Dense AI-generated humanoid mesh -> ~2k tri Mecanim rig + PBR maps + LODs
python forge3d.py hero_raw.glb --tris 2000 --profile hero --preview

# Quadruped statue or creature mesh
python forge3d.py creature.gltf --tris 2000 --profile animal

# Vehicle with sharper mechanical edges
python forge3d.py car.gltf --tris 2500 --profile vehicle --sharp-angle 42

# Custom Blender install on Linux
python forge3d.py prop.obj --profile prop --tris 1500 --blender /opt/blender/blender
```
