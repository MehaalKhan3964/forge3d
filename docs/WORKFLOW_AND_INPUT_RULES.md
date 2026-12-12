# Forge3D Mobile 3D Pipeline — Workflow & Input Rules

A plain-language, 100% FREE ($0, commercial-use safe) workflow for turning AI-generated 3D models into **Unity 6 Mobile URP** game-ready assets — complete with 3 automatic LODs, GPU-baked detail maps, clean Mecanim rigging, and a **15-Gate Strict Judge** that blocks broken models before they ever touch your game.

---

## 1. Golden Input Rules (Start Clean, Finish Perfect)

The #1 cause of broken AI 3D characters is a bad input image. Follow these rules when generating your concept image with **Qwen-Image 2.1 Turbo** (`comfy_generate.bat`) before converting to 3D (e.g., Hunyuan3D / Tripo / Trellis):

### Qwen-Image 2.1 T-Pose Prompt Recipe
Copy and adapt this template:

```text
Full-body 3D character turnaround sheet front view of [CHARACTER DESCRIPTION],
standing strictly upright in a symmetrical T-pose with both arms stretched straight
out horizontally at shoulder height, palms facing down, fingers relaxed and slightly
separated, legs straight and shoulder-width apart with clear empty space between
the thighs, knees, and feet. Wearing fitted [OUTFIT] with clean silhouettes and
zero dangling loose ribbons or capes touching the legs. Even neutral studio lighting,
no cast shadows on the body, solid plain mid-gray background, sharp eyes and facial
features, centered full figure from head to boots with empty margin around feet and hands.
```

### Input Checklist (Do / Don't)
- **DO** use a **strict symmetrical T-pose** (arms horizontal within ±8°, legs apart with visible gap between inner thighs).
- **DO** keep clothing reasonably fitted around the armpits and crotch so limbs don't fuse into solid blocks.
- **DO** keep backpacks, belts, and accessories snug against the torso (not hanging down between the legs).
- **DON'T** generate characters in action poses, crossed arms, dramatic low-angle shots, or wearing floor-length skirts that fuse both legs into one cone.
- **DON'T** include ground pedestals, shadows, pets, or floating magic particles (Stage 1 strips small debris, but big pedestals distort height!).

---

## 2. One-Command Conversion (`forge3d.ps1`)

Open PowerShell in `C:\AI\mobile_3d_pipeline\` and run a single command.

> **Windows Execution Policy Note:** On default Windows PowerShell 5.1, running `.\forge3d.ps1` directly may show a `PSSecurityException` ("running scripts is disabled on this system"). Either prefix commands with `powershell -ExecutionPolicy Bypass -File .\forge3d.ps1 ...` (shown below), or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once to allow local scripts.

### A. Ultra-Detailed Mobile Humanoid (Baked Normal + ORM Maps)
Best for raw high-poly AI `.glb` exports (like Hunyuan3D / Tripo):
```powershell
powershell -ExecutionPolicy Bypass -File .\forge3d.ps1 -InputModel "C:\path\to\raw_character.glb" -Name hero_warrior -Type humanoid -Style detailed -Height 1.65
```

### B. Crisp Stylized Low-Poly Humanoid (Faceted Mode)
Best when your model is already stylized/low-poly and you want clean flat facets without heavy normal maps:
```powershell
powershell -ExecutionPolicy Bypass -File .\forge3d.ps1 -InputModel "C:\path\to\stylized_hero.glb" -Name hero_stylized -Type humanoid -Style faceted -Height 1.60
```

### C. Non-Humanoid Creature / Monster / Quadruped
Uses the free local MIT AI rigger (**SkinTokens / TokenRig** on your RTX 5060 Ti):
```powershell
powershell -ExecutionPolicy Bypass -File .\forge3d.ps1 -InputModel "C:\path\to\dragon.glb" -Name boss_dragon -Type creature -Style detailed -Height 2.20
```

### D. Rigid Prop or Vehicle (With Auto Convex Collider)
Generates 3 LODs + rigid sub-part rig + `<Name>_COL` convex collider (`<= 128 tris`):
```powershell
powershell -ExecutionPolicy Bypass -File .\forge3d.ps1 -InputModel "C:\path\to\rickshaw.glb" -Name auto_rickshaw -Type prop -Style detailed -Height 1.80
```

### Optional Flags
| Flag | Purpose |
| :--- | :--- |
| `-Profile hero\|npc\|creature\|prop` | Override triangle budget tier (`hero`: 5k, `npc`: 3.5k, `creature`: 4k, `prop`: 4.5k). |
| `-Remesher autoremesher` | Use AutoRemesher 1.2.0 instead of Blender QuadriFlow in Stage 2. |
| `-AccuRigFbx "C:\path\to\accurig.fbx"` | Optional free **Reallusion AccuRIG** escape hatch (normalizes bones & transfers weights to LOD1/LOD2). |
| `-NoRetry` | Disable the 1x automatic recovery retry on fixable bake/skinning QA failures. |
| `-ForceExport` | Debug only — export FBX even if Strict Judge returns `REJECTED`. |

---

## 3. Reading the Strict Judge Report

Every run produces:
- `out\<Name>\qa\qa_report.json` — full metrics for all **15 hard gates**.
- `out\<Name>\qa\<Name>_strict_judge.png` — visual contact sheet showing Front/Side/Back/Wireframe, all **6 Deformation Stress Poses** (with stretched faces highlighted in **bright red** if any fail!), Albedo/Normal/ORM texture thumbnails, and the **15-Gate Scorecard**.

If `verdict` is **`REJECTED`**, Stage 6 **refuses to export** to Unity! Look at the red `DIAGNOSTICS` box on the contact sheet:
- **Fused limbs (`limb_separation`)**: Regenerate the 3D mesh from a cleaner T-pose image with wider leg/arm spacing.
- **Bake ray-miss (`bake_artifact_scan`)**: `forge3d.ps1` automatically retries once with a wider bake cage (`--cage-extrude 0.04 --bake-margin 32`).
- **Cross-leg bleed / stretch (`cross_leg_bleed`, `six_pose_deformation`)**: `forge3d.ps1` automatically retries once with stronger leg isolation & smoothing (`--smooth-iters 5 --leg-margin 0.008`).

---

## 4. Unity 6 (`6000.6.5f1`) Drag-and-Drop Mobile URP Import

### One-Time Project Setup
1. Copy `C:\AI\mobile_3d_pipeline\unity_package\Editor\Forge3DMobileImporter.cs` into your Unity 6 project's `Assets/Editor/` folder.
2. Wait 2 seconds for Unity to compile. You'll now see **`Tools -> Forge3D -> Build Mobile Prefab`** in the top menu bar.

### Importing Any Passing Asset
1. Drag the entire `out\<Name>\unity_ready\` folder into your Unity project (for example, `Assets/Characters/<Name>/`).
2. `Forge3DMobileImporter.cs` automatically configures:
   - **Rig**: `Humanoid` (`CreateFromThisModel`, verified Mecanim Avatar) for humanoids, `Generic` for creatures/rigged props.
   - **Mobile Mesh**: `Mesh Compression = Medium`, `Read/Write = Off`, `Skin Weights = 4 Bones`.
   - **Mobile Textures**: `ASTC 6x6` (sRGB) for Albedo, `ASTC 4x4` (Normal Map, Linear) for Normal, `ASTC 6x6` (Linear) for `mask_orm.png` (`R=Metallic, G=AO, A=Smoothness`).
3. Select the imported folder or `.fbx` in the Project window and click **`Tools -> Forge3D -> Build Mobile Prefab`**.
4. Unity creates:
   - `<Name>_Mat.mat` (`URP/Lit` for detailed or `URP/Simple Lit` for faceted) with all maps wired automatically.
   - `<Name>_Mobile.prefab` with a 3-level **`LODGroup`** (`LOD0` >50%, `LOD1` >20%, `LOD2` >5% screen height, culled below 5%) and convex `MeshCollider` for props!

---

## 5. Free Commercial-Safe Humanoid Animations (Zero Retargeting Pain)

Because every Forge3D humanoid passes Gate 12 with an exact **Unity Mecanim Humanoid Avatar**, any Humanoid animation plays instantly — no bone renaming required!

### Option A: Quaternius Universal Animation Library 1 & 2 (CC0 — 100% Free, Zero Attribution)
1. Download **Universal Animation Library (UAL 1 & 2)** from [quaternius.com](https://quaternius.com/) (45+ locomotion, idle, jump, combat, crouch, and interaction clips in FBX/GLB, **CC0 Public Domain**).
2. Drop the UAL FBX into Unity (`Assets/Animations/UAL/`).
3. Select the UAL FBX -> Inspector -> **Rig** tab -> set **Animation Type = Humanoid**, **Avatar Definition = Create From This Model** -> click **Apply**.
4. Drop any clip (e.g. `Idle`, `Walk`, `Run`, `Jump`) into your `<Name>_Mobile` prefab's `AnimatorController` and press **Play**!

### Option B: Mixamo (Free with Adobe Account, Royalty-Free Commercial Use)
1. Go to [mixamo.com](https://www.mixamo.com/) -> pick **any** animation (no need to upload your character — use the default **Y Bot** / **X Bot** mannequin!).
2. Click **Download** with:
   - Format: **FBX for Unity (.fbx)**
   - Skin: **Without Skin** (tiny file size, animation curves only!)
   - Frames per Second: **30**
3. Drop the downloaded `.fbx` into Unity -> Inspector -> **Rig** tab -> **Animation Type = Humanoid**, **Avatar Definition = Copy From Other Avatar** -> assign your `<Name>.fbx` Avatar (or `Create From This Model` once on a skinned Y-Bot and share it across all Mixamo clips) -> click **Apply**.
4. Assign the clip to your `<Name>_Mobile` Animator — instant retargeting across every character you create!
