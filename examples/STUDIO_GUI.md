# Forge3D Studio

[Inspect the six-part vendor](https://mehaalkhan3964.github.io/forge3d/bazaar/#mobile) · [Prepare a four-view sheet](BAZAAR.md)

## Start here

Use a source checkout, Python 3.10+ and Blender 4.2+ on PATH or set `FORGE3D_BLENDER` to the executable. The integration tests used Blender 5.2.2 on Windows. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m pip install "scikit-image>=0.21"
python forge3d.py studio
```

On Windows you can then start Studio with **Forge3D-Studio.cmd**. A fresh Blender session opens with the panel registered for that session. In the 3D viewport, open the **Forge3D** sidebar tab. Press **N** if the sidebar is hidden.

Choose **Load editable chai vendor**. Select the head and expand **Shape edits**. Try **Nose depth**, **Smile**, **Eye spacing** and **Turban height**. Select the torso for **Arm spread** and **Hand length**, or the legs for **Stance**. Zero restores the original shape. These seven controls are calibrated to the bundled three-piece example.

## Convert first

1. Choose **Input**, **Asset** and **Budget**. **Automatic** detects the input format. You choose the asset profile, such as NPC or weapon.
2. For a first conversion, pick [vendor/views.png](../docs/bazaar/vendor/views.png), **npc**, **Low-end phone** and **Standing character · 6**. Choose **Convert and import**. The six pieces retain their relative positions. The cuts suit this character's proportions. The arm pieces start near the elbows. Inspect the cuts and hips before reusing them on other bodies.
3. Stay in Object Mode for automatic import. Use **Import LOD** for another level or if you were editing during conversion. For four views use **Preview** to rotate, explode and download individual pieces. **Folder** opens the build and its log.

| Input | Method and options |
| --- | --- |
| Transparent 2 × 2 sheet or four PNGs | Choose **Separate PNG folder** for separate files. Use **Four views** if automatic detection misses the sheet. Choose a preset, supply **Cuts** such as `Lid:.25,Body:1`, or use a [nested layout](parts-layout.json). Empty custom cuts give one mesh. |
| GLB, glTF, OBJ, FBX | Automatic runs the mesh pipeline. **Existing mesh** also accepts Tatami maps prepared for the mesh's UVs. Check the normal convention. Humanoid mesh rigging can include finger bones. Check weights by posing the result. |
| One upright, round object | Choose **Turned prop** and **prop**. Supply an optional silhouette mask. This uses rotational symmetry. |
| One general image | Requires a separately configured local SPAR3D or TripoSR environment and weights. Automatic prefers SPAR3D with `FORGE3D_SPAR3D_DIR` and `FORGE3D_SPAR3D_WEIGHTS`, then TripoSR with `FORGE3D_TRIPOSR_DIR`. Studio sets offline mode for Hugging Face. |

**Batch folder** processes top-level input files and four-view subfolders sequentially with shared settings. Keep masks and texture files outside this folder. Successful results appear side by side. Check `batch.json` for failures. Each run gets a fresh directory under **Builds**, by default `out/studio`.

## Edit and export

- **Shape edits** works on existing geometry. In Edit Mode select vertices, choose a region such as mouth, left eye or index finger and press **Bind selection**. Set a small local **Offset** or **Size** change and **Blend edge rings**, then press **Create shape key**. Adjust the new slider. Region names label your selection. They do not detect anatomy or generate missing fingers.
- For a separate object, select faces in Edit Mode and use **Detach selected faces**. This leaves open edges at the cut. Prefer the volume cuts during conversion when you need capped pieces.
- **Procedural parts** builds a crate, barrel, column, arch, box, ball, cylinder, ring, eye or finger at the 3D cursor. Set size, segments and color before building. Position the pieces in Object Mode.
- Save the working scene as a Blender file. Select the desired parts in Object Mode and choose **Export selected GLB** for a new `edit-…/selection.glb` with shape keys. This exports the selection as edited. Other LODs and QA reports stay unchanged.

The four-view route produces static meshes. Inspect silhouette overlap, seams, material use and draw calls before shipping. A low budget alone cannot establish phone performance.
