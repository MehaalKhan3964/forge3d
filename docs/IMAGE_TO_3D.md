# Image to mobile asset

Forge3D accepts a PNG, JPEG or WebP of a single object through a local [TripoSR checkout](https://github.com/VAST-AI-Research/TripoSR) by default. Start with an opaque prop such as a barrel. For a flat surface texture use the [ComfyUI material workflow](#comfyui-material-workflow) instead. Neither path runs AI on the phone.

## Choose a reconstruction method

For round, lidded vessels, [Material Studio](../examples/STUDIO.md) demonstrates a direct ring export with matching UVs at every LOD and three material choices.

- **Lathe** works on CPU for round, upright props like vessels, wheels viewed edge-on and bottles. Use an isolated, straight-on image with transparency or a mask. The largest solid silhouette is revolved and front colors are mirrored onto the back. Avoid handles, holes, perspective and asymmetric objects. [Run the example with its supplied mask](../examples/README.md).
- **TripoSR** is the default general image path. See setup below.
- **SPAR3D** is an experimental alternative. Supply a trusted [upstream checkout](https://github.com/Stability-AI/stable-point-aware-3d), a prepared Python environment and a local [model directory](https://huggingface.co/stabilityai/stable-point-aware-3d) containing `config.yaml` and `model.safetensors`. Review the [separate license](https://github.com/Stability-AI/stable-point-aware-3d/blob/main/LICENSE.md). Local dependent weights and compatible GPU extensions may also be needed. Inference and memory use on the RTX 5060 Ti remain unverified.

```powershell
python forge3d.py bottle.png --backend lathe --auto-mask --device low --glb-lods --out out/bottle
python forge3d.py cutout.png --backend spar3d --spar3d-dir D:\AI\SPAR3D --spar3d-weights D:\AI\weights\SPAR3D --spar3d-python D:\AI\SPAR3D\.venv\Scripts\python.exe --low-vram --device low --glb-lods --out out/item
```

For automatic segmentation use `--auto-mask` with ONNX Runtime and existing IS-Net general-use weights at `~/.u2net/isnet-general-use.onnx` or `--isnet-weights PATH`. Inspect `image_source/run-*/foreground.png`. Alternatively use an RGBA cutout or `--image-mask`. Both lathe and SPAR3D keep alpha. SPAR3D saves `0/mesh.glb`.

Low preset props with baked UVs project lower levels onto LOD0 once per vertex per UV island. Check transitions for stretched details. See [mobile reports and atlas packing](../examples/README.md#optional-shared-material).

## Prepare the desktop for TripoSR

- Run Forge3D from its checkout with Blender and the Python packages in `requirements.txt`.
- Use a separate Python environment for [TripoSR and its dependencies](https://github.com/VAST-AI-Research/TripoSR#installation). Use a CUDA-compatible PyTorch build for the target GPU. The upstream [baker](https://github.com/VAST-AI-Research/TripoSR/blob/main/tsr/bake_texture.py) also requires xatlas and a working ModernGL context. CPU selection still requires working texture baking.
- Use a trusted checkout and the [official TripoSR weights](https://huggingface.co/stabilityai/TripoSR). The model folder needs `config.yaml` and `model.ckpt`. Alternatively, omit the weights option to use a populated Hugging Face cache.
- The upstream [image tokenizer](https://github.com/VAST-AI-Research/TripoSR/blob/main/tsr/models/tokenizers/image.py) looks up [facebook/dino-vitb16/config.json](https://huggingface.co/facebook/dino-vitb16/blob/main/config.json) in the Hugging Face cache even with local TripoSR weights. Prepare that cache in the inference environment first. Forge3D sets Hugging Face Hub and Transformers offline mode for the subprocess. It does not install dependencies or fetch models.

Example PowerShell paths for a computer with the runtime already prepared. Replace these paths with your own.

```powershell
$env:FORGE3D_TRIPOSR_DIR = "D:\AI\TripoSR"
$env:FORGE3D_TRIPOSR_PYTHON = "D:\AI\TripoSR\.venv\Scripts\python.exe"
$env:FORGE3D_TRIPOSR_WEIGHTS = "D:\AI\weights\TripoSR"
python forge3d.py --check-triposr
```

The equivalent flags are `--triposr-dir`, `--triposr-python` and `--triposr-weights`. The check tests imports, local model paths, the DINO cache and requested CUDA availability. It does not load the checkpoint, render, or predict memory usage.

## Make a prop with TripoSR

```powershell
python forge3d.py barrel.png --device low --lods 3 --glb-lods --out out/barrel
python forge3d.py stool.jpg --image-mask stool-mask.png --device low --tris 600 --out out/stool
```

- Images default to the prop profile. Mesh inputs still default to hero. Use `--profile` to override. Start with one isolated object in a three-quarter view. Hidden sides are estimates. Inspect the back, thin details, scale and collider before shipping.
- A white-on-black foreground mask overrides alpha. Its dimensions must match the EXIF-oriented image. A transparent cutout is cropped, centered at 85% of a square frame and composited over gray. An opaque image uses the full frame. Background removal is disabled in the [upstream runner](https://github.com/VAST-AI-Research/TripoSR/blob/main/run.py).
- For the first trial on a 16 GB GPU, keep defaults. If memory is tight try `--chunk-size 4096 --mc-resolution 192 --source-tex-size 512`. A smaller source grid can lose detail. These are trial settings, not verified performance figures.
- `--inference-device cuda:0` or `cpu` controls reconstruction. `--device low` controls the final mobile asset. `--source-tex-size` controls the intermediate atlas, while `--tex-size` overrides the final bake.
- Each attempt gets an isolated `image_source/run-*/` directory inside the selected output directory. Inspect `prepared.png`, `generation.json` and `0/source.obj`. Keep `source.mtl` and `texture.png` beside that OBJ. If you need different budgets, rerun the OBJ with `--profile prop` and a new output directory to avoid repeating inference.
- Read `logs/stage00.log` for model errors. If QA fails, inspect `qa/qa_report.json` and the comparison sheet. QA compares the optimized asset to the generated source mesh. It cannot establish that the source faithfully represents the input photo.
- The export manifest records generation settings and a digest of the prepared input. It does not certify the model version, license chain or commercial rights to input images. Use a new output folder for each asset variant.

## ComfyUI material workflow

1. Copy the complete `comfyui_forge3d` folder into `ComfyUI/custom_nodes/` and restart ComfyUI. The node uses NumPy and Pillow.
2. For existing maps, open [pack_tatami_comfyui.json](../examples/pack_tatami_comfyui.json) in ComfyUI. Select four corresponding files in the Load Image nodes. This graph packs maps and does not generate them.
3. For live generation, open Comfy's [Tatami Image to Material template](https://blog.comfy.org/p/comfy-tatami-open-weight-pbr-material). Add **Forge3D · Pack Tatami Material** and connect its four required IMAGE inputs to the decoded base color, normal, roughness and ambient occlusion outputs. Use a single square image per socket. Metallic is optional and defaults to zero. Height is omitted.
4. Set the name, maximum map edge and input normal convention. Choose DirectX for native Tatami normals as described by Comfy. Choose OpenGL if you already converted them. Run the graph. The node writes a new `output/Forge3D/<name>-<id>/` folder for each execution and prints its path.
5. Use the folder with a mesh whose UVs match the material. Replace the sample path below with the actual output folder.

```powershell
python forge3d.py wall.glb --profile prop --device low --style detailed --trim-dir "D:\ComfyUI\output\Forge3D\stone-abc123" --out out/wall
```

The generated atlas of a reconstructed object has its own UV layout. Arbitrary flat material maps cannot be substituted on that input. Apply the new material to a matching UV-mapped mesh before using the trim workflow. See [mobile materials](MOBILE_MATERIALS.md) for channel packing and validation.
