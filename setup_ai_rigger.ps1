<#
.SYNOPSIS
    Installs VAST-AI-Research/SkinTokens (TokenRig, MIT) into an isolated Python 3.11 uv venv
    configured for Windows + NVIDIA RTX 5060 Ti (Blackwell sm_120, 16 GB VRAM) with ZERO
    nvcc / MSVC / flash-attn compilation required.

.DESCRIPTION
    Per docs/SOTA_RESEARCH.md:
    1. Clones https://github.com/VAST-AI-Research/SkinTokens into ./tools/SkinTokens
    2. Creates isolated Python 3.11 venv at ./.venv_rigger via uv
    3. Installs PyTorch cu128 (native Blackwell sm_120), bpy==4.2.0 (cp311 wheel), and requirements.txt
    4. Installs pure-PyTorch SDPA flash_attn shim (eliminates flash-attn C++/CUDA compilation!)
    5. Patches src\model\tokenrig.py: attn_implementation="flash_attention_2" -> "sdpa"
    6. Patches src\server\bpy_server.py: host='0.0.0.0' -> host='127.0.0.1' (Issue #7 security fix)
    7. Downloads MIT-licensed SkinTokens checkpoints (~5 GB) from HuggingFace VAST-AI/SkinTokens

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup_ai_rigger.ps1
    powershell -ExecutionPolicy Bypass -File .\setup_ai_rigger.ps1 -SkipWeights
#>

param(
    [string]$PipelineRoot = "",
    [switch]$SkipWeights,
    [switch]$ForceReinstall
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($PipelineRoot)) {
    $PipelineRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
}

$ToolsDir = Join-Path $PipelineRoot "tools"
$RepoDir  = Join-Path $ToolsDir "SkinTokens"
$VenvDir  = Join-Path $PipelineRoot ".venv_rigger"
$VenvPy   = Join-Path $VenvDir "Scripts\python.exe"
$SitePkgs = Join-Path $VenvDir "Lib\site-packages"

Write-Host "=== Forge3D AI Creature Rigger Setup (VAST-AI-Research/SkinTokens - MIT) ===" -ForegroundColor Cyan
Write-Host "PipelineRoot : $PipelineRoot"
Write-Host "RepoDir      : $RepoDir"
Write-Host "VenvDir      : $VenvDir"

New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null

# 1. Verify git and uv are available
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git not found on PATH. Please install Git for Windows."
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv not found on PATH. Please install uv (https://docs.astral.sh/uv/)."
}

# 2. Clone or update SkinTokens
if (-not (Test-Path (Join-Path $RepoDir ".git"))) {
    Write-Host "[1/6] Cloning VAST-AI-Research/SkinTokens..." -ForegroundColor Yellow
    & git clone --depth 1 https://github.com/VAST-AI-Research/SkinTokens.git $RepoDir
    if ($LASTEXITCODE -ne 0) { throw "git clone SkinTokens failed." }
} else {
    Write-Host "[1/6] SkinTokens repo already present at $RepoDir." -ForegroundColor Green
}

# 3. Create isolated Python 3.11 venv (reusing system CUDA torch if already present to save 3GB download!)
$HasSysCudaTorch = $false
try {
    $sysCheck = & python -c "import torch; print('OK' if torch.cuda.is_available() else 'NO')" 2>$null
    if ($sysCheck -match "OK") { $HasSysCudaTorch = $true }
} catch {}

if ($ForceReinstall -and (Test-Path $VenvDir)) {
    Write-Host "[2/6] Removing existing venv for clean reinstall..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}
if (-not (Test-Path $VenvPy)) {
    if ($HasSysCudaTorch) {
        Write-Host "[2/6] Creating Python 3.11 uv venv (--system-site-packages, reusing system CUDA PyTorch)..." -ForegroundColor Yellow
        & uv venv $VenvDir --python 3.11 --system-site-packages
    } else {
        Write-Host "[2/6] Creating isolated Python 3.11 uv venv at $VenvDir..." -ForegroundColor Yellow
        & uv venv $VenvDir --python 3.11
    }
    if ($LASTEXITCODE -ne 0) { throw "uv venv creation failed." }
} else {
    Write-Host "[2/6] Existing Python 3.11 venv found at $VenvDir." -ForegroundColor Green
}

# 4. Install PyTorch cu128 ONLY if not already available via CUDA in venv, plus bpy==4.2.0 and requirements
$VenvHasCuda = $false
try {
    $vCheck = & $VenvPy -c "import torch; print('OK' if torch.cuda.is_available() else 'NO')" 2>$null
    if ($vCheck -match "OK") { $VenvHasCuda = $true }
} catch {}

if (-not $VenvHasCuda) {
    Write-Host "[3/6] Installing PyTorch cu128 (Blackwell sm_120 native)..." -ForegroundColor Yellow
    & uv pip install --python $VenvPy torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw "PyTorch cu128 install failed." }
} else {
    Write-Host "[3/6] Reusing existing CUDA PyTorch in venv (skipping 3GB download)." -ForegroundColor Green
}

Write-Host "[3/6] Installing bpy==4.2.0 (cp311 wheel from Blender PyPI)..." -ForegroundColor Yellow
& uv pip install --python $VenvPy "bpy==4.2.0" --extra-index-url https://download.blender.org/pypi/
if ($LASTEXITCODE -ne 0) { throw "bpy==4.2.0 install failed." }

Write-Host "[3/6] Installing SkinTokens requirements (skipping redundant CPU torch & Jupyter/Dash bloat)..." -ForegroundColor Yellow
$ReqSrc = Join-Path $RepoDir "requirements.txt"
$ReqFiltered = Join-Path $RepoDir "requirements_win_cp311.txt"
# Filter out bpy (pinned to 4.2.0 above), torch (reusing cu128), and lightning/open3d/gradio (avoiding CPU torch & heavy UI bloat)
Get-Content $ReqSrc | Where-Object { $_ -notmatch "^\s*(bpy|torch|lightning|open3d)\b" } | Set-Content -Path $ReqFiltered -Encoding UTF8
& uv pip install --python $VenvPy -r $ReqFiltered requests tqdm PyYAML fsspec packaging lightning-utilities scipy scikit-learn plotly dash configargparse matplotlib werkzeug
if ($LASTEXITCODE -ne 0) { throw "SkinTokens core requirements install failed." }
& uv pip install --python $VenvPy --no-deps lightning pytorch-lightning torchmetrics open3d
if ($LASTEXITCODE -ne 0) { throw "SkinTokens lightning/open3d install failed." }

# If reusing system CUDA PyTorch (--system-site-packages), ensure nothing shadowed it with a CPU torch wheel!
if ($HasSysCudaTorch) {
    $shadowCheck = & $VenvPy -c "import torch; print('OK' if torch.cuda.is_available() else 'CPU')" 2>$null
    if ($shadowCheck -notmatch "OK") {
        Write-Host "[3/6] Removing shadowed CPU-only torch from venv so system CUDA sm_120 PyTorch is used..." -ForegroundColor Yellow
        & uv pip uninstall --python $VenvPy torch torchvision 2>$null
    }
}

# 5. Install pure-PyTorch SDPA flash_attn shim (zero nvcc / MSVC compilation!)
Write-Host "[4/6] Installing pure-PyTorch SDPA flash_attn shim into site-packages..." -ForegroundColor Yellow
$FlashDir = Join-Path $SitePkgs "flash_attn"
New-Item -ItemType Directory -Force -Path $FlashDir | Out-Null

$FlashInit = @'
"""Pure-PyTorch SDPA shim for flash_attn on Windows RTX 5060 Ti (zero CUDA compilation)."""
__version__ = "2.7.4"
from .flash_attn_interface import flash_attn_func, flash_attn_qkvpacked_func, flash_attn_varlen_func

__all__ = ["flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_varlen_func", "__version__"]
'@

$FlashInterface = @'
"""Pure-PyTorch SDPA implementation of flash_attn_func (supports Blackwell sm_120 Tensor Cores)."""
import math
import torch
import torch.nn.functional as F

# Compatibility attribute for xformers.ops.fmha.flash probe (system site-packages)
flash_attn_gpu = None


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    """
    Input layout: q, k, v of shape (B, S, H, D) — FlashAttention-2 convention.
    Returns: out of shape (B, S, H, D).
    """
    orig_dtype = q.dtype
    qt = q.transpose(1, 2).contiguous()  # (B, H, S, D)
    kt = k.transpose(1, 2).contiguous()
    vt = v.transpose(1, 2).contiguous()

    # Handle GQA if num_kv_heads < num_q_heads
    if kt.shape[1] != qt.shape[1]:
        rep = qt.shape[1] // kt.shape[1]
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)

    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(qt.shape[-1]))
    out = F.scaled_dot_product_attention(
        qt, kt, vt,
        attn_mask=None,
        dropout_p=float(dropout_p) if dropout_p else 0.0,
        is_causal=bool(causal),
        scale=scale,
    )
    out = out.transpose(1, 2).contiguous().to(orig_dtype)
    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    q, k, v = qkv.unbind(dim=2)
    return flash_attn_func(q, k, v, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal, **kwargs)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    # Simple per-sequence SDPA fallback for varlen batches
    outs = []
    bsz = cu_seqlens_q.shape[0] - 1
    for i in range(bsz):
        qs = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]].unsqueeze(0)
        ks = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].unsqueeze(0)
        vs = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].unsqueeze(0)
        outs.append(flash_attn_func(qs, ks, vs, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal).squeeze(0))
    return torch.cat(outs, dim=0)
'@

Set-Content -Path (Join-Path $FlashDir "__init__.py") -Value $FlashInit -Encoding UTF8
Set-Content -Path (Join-Path $FlashDir "flash_attn_interface.py") -Value $FlashInterface -Encoding UTF8

# 6. Apply required SkinTokens patches (SDPA attention + localhost security fix)
Write-Host "[5/6] Patching SkinTokens (SDPA attention + 127.0.0.1 bpy_server bind)..." -ForegroundColor Yellow
$TokenRigPy = Join-Path $RepoDir "src\model\tokenrig.py"
if (Test-Path $TokenRigPy) {
    $c = Get-Content $TokenRigPy -Raw -Encoding UTF8
    $c2 = $c -replace 'attn_implementation\s*=\s*"flash_attention_2"', 'attn_implementation="sdpa"'
    if ($c2 -ne $c) {
        Set-Content -Path $TokenRigPy -Value $c2 -Encoding UTF8
        Write-Host "  Patched attn_implementation='sdpa' in src/model/tokenrig.py" -ForegroundColor Green
    }
}

$BpyServerPy = Join-Path $RepoDir "src\server\bpy_server.py"
if (Test-Path $BpyServerPy) {
    $s = Get-Content $BpyServerPy -Raw -Encoding UTF8
    $s2 = $s -replace "host\s*=\s*'0\.0\.0\.0'", "host='127.0.0.1'" -replace 'host\s*=\s*"0\.0\.0\.0"', 'host="127.0.0.1"'
    if ($s2 -ne $s) {
        Set-Content -Path $BpyServerPy -Value $s2 -Encoding UTF8
        Write-Host "  Patched host='127.0.0.1' in src/server/bpy_server.py (Issue #7 fix)" -ForegroundColor Green
    }
}

$Tripo2Py = Join-Path $RepoDir "src\model\skin_vae\autoencoders\autoencoder_kl_tripo2.py"
if (Test-Path $Tripo2Py) {
    $t = Get-Content $Tripo2Py -Raw -Encoding UTF8
    $t2 = $t -replace 'from diffusers\.models\.normalization import LayerNorm', 'from torch.nn import LayerNorm'
    if ($t2 -ne $t) {
        Set-Content -Path $Tripo2Py -Value $t2 -Encoding UTF8
        Write-Host "  Patched LayerNorm import in autoencoder_kl_tripo2.py (diffusers>=0.40 compat)" -ForegroundColor Green
    }
}

$Tripo2TfPy = Join-Path $RepoDir "src\model\skin_vae\transformers\tripo2_transformer.py"
if (Test-Path $Tripo2TfPy) {
    $t = Get-Content $Tripo2TfPy -Raw -Encoding UTF8
    $t2 = $t -replace '(\s+)LayerNorm,\r?\n\)', "`r`n)`r`nfrom torch.nn import LayerNorm"
    if ($t2 -ne $t) {
        Set-Content -Path $Tripo2TfPy -Value $t2 -Encoding UTF8
        Write-Host "  Patched LayerNorm import in tripo2_transformer.py (diffusers>=0.40 compat)" -ForegroundColor Green
    }
}

# Verify Python + CUDA + bpy + flash_attn shim + SkinTokens demo import cleanly
Write-Host "[5/6] Verifying CUDA sm_120, bpy 4.2, flash_attn SDPA shim, and SkinTokens modules..." -ForegroundColor Yellow
Push-Location $RepoDir
try {
    & $VenvPy -c "
import sys; sys.path.insert(0, '.')
import torch, bpy, flash_attn
from flash_attn.flash_attn_interface import flash_attn_func
import demo
from src.model.tokenrig import TokenRigResult
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('bpy:', bpy.app.version_string)
q = torch.randn(1, 16, 4, 32, device='cuda', dtype=torch.bfloat16)
o = flash_attn_func(q, q, q)
print('SDPA flash_attn_func + SkinTokens import OK:', tuple(o.shape), o.dtype)
"
    if ($LASTEXITCODE -ne 0) { throw "Verification check failed!" }
} finally {
    Pop-Location
}

# 7. Download MIT-licensed model weights from HuggingFace
if (-not $SkipWeights) {
    Write-Host "[6/6] Downloading SkinTokens MIT checkpoints from HuggingFace (VAST-AI/SkinTokens)..." -ForegroundColor Yellow
    Push-Location $RepoDir
    try {
        & $VenvPy download.py --model
        if ($LASTEXITCODE -ne 0) { throw "SkinTokens weight download failed." }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[6/6] Skipping weight download (-SkipWeights passed)." -ForegroundColor DarkYellow
}

Write-Host "=== SkinTokens (TokenRig MIT) Setup Complete! ===" -ForegroundColor Green
Write-Host "Ready for Stage 4b: 04b_rig_creature.py will automatically use SkinTokens on RTX 5060 Ti." -ForegroundColor Green
