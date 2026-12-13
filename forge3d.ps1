<#
.SYNOPSIS
  Forge3D Mobile 3D Pipeline — One-Command Orchestrator (Stages 1 -> 6)
.DESCRIPTION
  Runs AI mesh sanitization, retopology + 3 LODs, UV + GPU Cycles baking,
  zero-failure mobile rigging, 15-gate Strict Judge QA (with 1x automatic recovery
  retry on fixable bake/skinning gates), and Unity 6 Mobile URP FBX export.
.EXAMPLE
  .\forge3d.ps1 -InputModel ".\samples\character_raw.glb" -Name hero_bag -Type humanoid -Style detailed -Height 1.60
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [Alias("Input", "Model")]
    [string]$InputModel,

    [Parameter(Mandatory = $false)]
    [string]$Name = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("humanoid", "hero", "npc", "clothes", "creature", "animal", "prop", "vehicle", "weapon")]
    [string]$Type = "humanoid",

    [Parameter(Mandatory = $false)]
    [ValidateSet("auto", "detailed", "faceted", "stylized_quad")]
    [string]$Style = "auto",

    [Parameter(Mandatory = $false)]
    [double]$Height = 0.0,

    [Parameter(Mandatory = $false)]
    [ValidateSet("", "hero", "npc", "clothes", "creature", "prop", "vehicle", "weapon")]
    [string]$Profile = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("", "quadriflow", "autoremesher", "decimate")]
    [string]$Remesher = "",

    [Parameter(Mandatory = $false)]
    [string]$AccuRigFbx = "",

    [Parameter(Mandatory = $false)]
    [string]$ReferenceRig = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("bottom", "center")]
    [string]$Pivot = "bottom",

    [Parameter(Mandatory = $false)]
    [int]$TargetTris = 0,

    [Parameter(Mandatory = $false)]
    [string]$ExprSheet = "",

    [Parameter(Mandatory = $false)]
    [string]$OutRoot = "",

    [Parameter(Mandatory = $false)]
    [string]$TrimDir = "",

    [Parameter(Mandatory = $false)]
    [string]$BlenderExe = "",

    [Parameter(Mandatory = $false)]
    [switch]$Showcase,

    [Parameter(Mandatory = $false)]
    [switch]$NoRetry,

    [Parameter(Mandatory = $false)]
    [switch]$ForceExport,

    [Parameter(Mandatory = $false)]
    [switch]$NoStylizeBake,

    [Parameter(Mandatory = $false)]
    [switch]$PreserveTrimUVs,

    [Parameter(Mandatory = $false)]
    [switch]$StaticProp,

    [Parameter(Mandatory = $false)]
    [switch]$Articulated,

    [Parameter(Mandatory = $false)]
    [switch]$WithFingers,

    [Parameter(Mandatory = $false)]
    [ValidateSet("auto", "top", "bottom", "shoes", "hands", "hair", "accessory")]
    [string]$Slot = "auto",

    [Parameter(Mandatory = $false)]
    [switch]$HardFlat,

    [Parameter(Mandatory = $false)]
    [double]$ArmSpan = 0.0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PipelineRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptsDir   = Join-Path $PipelineRoot "scripts"
$BudgetsPath  = Join-Path $PipelineRoot "config\budgets.json"

if ([string]::IsNullOrWhiteSpace($OutRoot)) {
    $OutRoot = Join-Path $PipelineRoot "out"
}

if ([string]::IsNullOrWhiteSpace($BlenderExe)) {
    if (-not [string]::IsNullOrWhiteSpace($env:FORGE3D_BLENDER) -and (Test-Path -LiteralPath $env:FORGE3D_BLENDER)) {
        $BlenderExe = $env:FORGE3D_BLENDER
    } else {
        $cmdB = Get-Command "blender" -ErrorAction SilentlyContinue
        if ($cmdB -and (Test-Path -LiteralPath $cmdB.Source)) {
            $BlenderExe = $cmdB.Source
        } else {
            foreach ($cand in @(
                "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
                "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
                "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
                "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
                "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
            )) {
                if (Test-Path -LiteralPath $cand) { $BlenderExe = $cand; break }
            }
        }
    }
}

if (-not (Test-Path -LiteralPath $InputModel)) {
    Write-Host "[Forge3D] ERROR: Input model not found: $InputModel" -ForegroundColor Red
    exit 1
}
$InputModelAbs = (Resolve-Path -LiteralPath $InputModel).Path

if ([string]::IsNullOrWhiteSpace($Name)) {
    $Name = [System.IO.Path]::GetFileNameWithoutExtension($InputModelAbs) -replace '[^A-Za-z0-9_\-]', '_'
}

if (-not (Test-Path -LiteralPath $BlenderExe)) {
    Write-Host "[Forge3D] ERROR: Blender executable not found: $BlenderExe" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath $BudgetsPath)) {
    Write-Host "[Forge3D] ERROR: budgets.json not found: $BudgetsPath" -ForegroundColor Red
    exit 1
}

# Resolve default height if omitted (0.0 for creature/prop means preserve native size)
if ($Height -le 0.0) {
    $resolvedHeight = 0.0
    try {
        $bCfg = Get-Content -LiteralPath $BudgetsPath -Raw | ConvertFrom-Json
        $profKey = $Profile
        if ([string]::IsNullOrWhiteSpace($profKey)) {
            $profKey = switch ($Type) {
                "humanoid" { "hero" }
                "hero"     { "hero" }
                "npc"      { "npc" }
                "clothes"  { "clothes" }
                "creature" { "creature" }
                "prop"     { "prop" }
                default    { "hero" }
            }
        }
        $pObj = $bCfg.profiles.$profKey
        if ($null -ne $pObj -and $null -ne $pObj.default_height_m) {
            $resolvedHeight = [double]$pObj.default_height_m
        }
    } catch { }
    if ($resolvedHeight -gt 0.0) {
        $Height = $resolvedHeight
    } elseif ($Type -in @("humanoid", "hero", "npc")) {
        $Height = 1.65
    } else {
        $Height = 0.0
    }
}

# Workspace layout for this asset
$AssetDir      = Join-Path $OutRoot $Name
$LogsDir       = Join-Path $AssetDir "logs"
$TexDir        = Join-Path $AssetDir "textures"
$QaDir         = Join-Path $AssetDir "qa"
$UnityReadyDir = Join-Path $AssetDir "unity_ready"

foreach ($d in @($AssetDir, $LogsDir, $TexDir, $QaDir, $UnityReadyDir)) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

$Stage1Blend  = Join-Path $AssetDir "stage1_sanitized.blend"
$Stage2Blend  = Join-Path $AssetDir "stage2_retopo_lods.blend"
$Stage3Blend  = Join-Path $AssetDir "stage3_uv_baked.blend"
$Stage4Blend  = Join-Path $AssetDir "stage4_rigged.blend"
$Stage1Report = Join-Path $AssetDir "stage1.json"
$Stage2Report = Join-Path $AssetDir "stage2.json"
$Stage3Report = Join-Path $AssetDir "stage3.json"
$Stage4Report = Join-Path $AssetDir "stage4.json"
$QaReportPath = Join-Path $QaDir "qa_report.json"

function Invoke-BlenderStage {
    param(
        [string]$Label,
        [string]$BlendFile,
        [string]$ScriptPath,
        [string[]]$ScriptArgs,
        [string]$LogFile,
        [switch]$AllowRejectExitCode
    )

    if (-not (Test-Path -LiteralPath $ScriptPath)) {
        Write-Host "[Forge3D] ERROR: Script missing for ${Label}: $ScriptPath" -ForegroundColor Red
        return 1
    }

    $bArgs = New-Object System.Collections.Generic.List[string]
    $bArgs.Add("-b")
    if (-not [string]::IsNullOrWhiteSpace($BlendFile)) {
        $bArgs.Add($BlendFile)
    }
    $bArgs.Add("--python-exit-code")
    $bArgs.Add("1")
    $bArgs.Add("-P")
    $bArgs.Add($ScriptPath)
    $bArgs.Add("--")
    foreach ($a in $ScriptArgs) {
        $bArgs.Add($a)
    }

    Write-Host ""
    Write-Host ("=" * 72) -ForegroundColor DarkGray
    Write-Host "[Forge3D] >>> $Label" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $BlenderExe @bArgs *> $LogFile
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    $sw.Stop()

    $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    if ($code -eq 0) {
        Write-Host "[Forge3D] OK  $Label (${secs}s)" -ForegroundColor Green
    } elseif ($AllowRejectExitCode -and $code -eq 2) {
        Write-Host "[Forge3D] REJECTED  $Label (${secs}s) — see $LogFile" -ForegroundColor Yellow
    } else {
        Write-Host "[Forge3D] FAIL  $Label (exit=$code, ${secs}s) — tail of ${LogFile}:" -ForegroundColor Red
        if (Test-Path -LiteralPath $LogFile) {
            Get-Content -LiteralPath $LogFile -Tail 25 | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkRed }
        }
    }
    return $code
}

$TotalTimer = [System.Diagnostics.Stopwatch]::StartNew()

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  FORGE3D MOBILE 3D PIPELINE  |  Asset: $Name" -ForegroundColor White
Write-Host "  Input:  $InputModelAbs" -ForegroundColor Gray
Write-Host "  Config: Type=$Type | Style=$Style | Height=${Height}m | Out=$AssetDir" -ForegroundColor Gray
Write-Host "========================================================================" -ForegroundColor Cyan

# --- STAGE 1: Sanitize AI Mesh ---
$s1Args = @($InputModelAbs, $Stage1Blend, "--type", $Type, "--height", $Height.ToString([System.Globalization.CultureInfo]::InvariantCulture), "--pivot", $Pivot, "--report", $Stage1Report)
if ($Type -eq "clothes" -and (-not [string]::IsNullOrWhiteSpace($ReferenceRig))) {
    $s1Args += "--preserve-origin"
}
$rc = Invoke-BlenderStage -Label "Stage 1: Sanitize AI Mesh" -BlendFile "" -ScriptPath (Join-Path $ScriptsDir "01_sanitize_ai_mesh.py") -ScriptArgs $s1Args -LogFile (Join-Path $LogsDir "stage01.log")
if ($rc -ne 0) { exit $rc }

# --- STAGE 2: Retopo + 3 Mobile LODs ---
$s2Args = @($Stage2Blend, "--type", $Type, "--style", $Style, "--budgets", $BudgetsPath, "--report", $Stage2Report)
if (-not [string]::IsNullOrWhiteSpace($Profile)) {
    $s2Args += @("--role", $Profile)
}
if ($TargetTris -gt 0) {
    $s2Args += @("--target-tris", $TargetTris.ToString())
}
if (-not [string]::IsNullOrWhiteSpace($Remesher)) {
    $s2Args += @("--remesher", $Remesher)
}
if ($HardFlat) {
    $s2Args += "--hard-flat"
}
$rc = Invoke-BlenderStage -Label "Stage 2: Retopology & Mobile LODs" -BlendFile $Stage1Blend -ScriptPath (Join-Path $ScriptsDir "02_retopo_lods.py") -ScriptArgs $s2Args -LogFile (Join-Path $LogsDir "stage02.log")
if ($rc -ne 0) { exit $rc }

# --- STAGE 3: UV Unwrap + Cycles GPU Baking ---
function Run-Stage3 {
    param([string[]]$ExtraArgs = @(), [string]$Suffix = "")
    $args3 = @($Stage3Blend, $TexDir, "--type", $Type, "--style", $Style, "--budgets", $BudgetsPath, "--report", $Stage3Report)
    if (-not [string]::IsNullOrWhiteSpace($Profile)) {
        $args3 += @("--role", $Profile)
    }
    if ($NoStylizeBake) {
        $args3 += "--no-stylize-bake"
    }
    if ($PreserveTrimUVs) {
        $args3 += "--preserve-trim-uvs"
    }
    if (-not [string]::IsNullOrWhiteSpace($TrimDir)) {
        $args3 += @("--trim-dir", $TrimDir)
    }
    $args3 += $ExtraArgs
    $log3 = Join-Path $LogsDir ("stage03" + $Suffix + ".log")
    return Invoke-BlenderStage -Label ("Stage 3: UV & Cycles GPU Bake" + $Suffix) -BlendFile $Stage2Blend -ScriptPath (Join-Path $ScriptsDir "03_uv_and_bake.py") -ScriptArgs $args3 -LogFile $log3
}
$rc = Run-Stage3
if ($rc -ne 0) { exit $rc }

# --- STAGE 3b (Optional): Bake 6 Swappable Expression Maps ---
$Stage3bReport = Join-Path $AssetDir "stage3b.json"
if (-not [string]::IsNullOrWhiteSpace($ExprSheet)) {
    if (-not (Test-Path -LiteralPath $ExprSheet)) {
        Write-Host "[Forge3D] ERROR: ExprSheet not found: $ExprSheet" -ForegroundColor Red
        exit 1
    }
    $ExprSheetAbs = (Resolve-Path -LiteralPath $ExprSheet).Path
    $s3bArgs = @($ExprSheetAbs, $TexDir, "--report", $Stage3bReport)
    $rc = Invoke-BlenderStage -Label "Stage 3b: Bake 7 Facial Expression Maps" -BlendFile $Stage3Blend -ScriptPath (Join-Path $ScriptsDir "03b_bake_expressions.py") -ScriptArgs $s3bArgs -LogFile (Join-Path $LogsDir "stage03b.log")
    if ($rc -ne 0) { exit $rc }
}

# --- STAGE 4: Rigging (Humanoid / Creature / Prop / Clothes / AccuRIG) ---
function Run-Stage4 {
    param([string[]]$ExtraArgs = @(), [string]$Suffix = "")
    $args4 = @($Stage4Blend, "--budgets", $BudgetsPath, "--report", $Stage4Report)
    if (-not [string]::IsNullOrWhiteSpace($AccuRigFbx)) {
        $script4 = Join-Path $ScriptsDir "04d_normalize_accurig.py"
        $args4 += @("--accurig-fbx", $AccuRigFbx)
        $lbl = "Stage 4d: Normalize AccuRIG FBX"
    } elseif ($Type -in @("humanoid", "hero", "npc")) {
        $script4 = Join-Path $ScriptsDir "04_rig_humanoid.py"
        if ($WithFingers) {
            $args4 += "--with-fingers"
        }
        if (-not [string]::IsNullOrWhiteSpace($ReferenceRig)) {
            $args4 += @("--ref-rig", (Resolve-Path -LiteralPath $ReferenceRig).Path)
        }
        if ($ArmSpan -gt 0.0) {
            $args4 += @("--arm-span", $ArmSpan.ToString([System.Globalization.CultureInfo]::InvariantCulture))
        }
        $lbl = "Stage 4a: Humanoid Mecanim Auto-Rig"
    } elseif ($Type -eq "clothes") {
        $script4 = Join-Path $ScriptsDir "04e_rig_clothes.py"
        if (-not [string]::IsNullOrWhiteSpace($ReferenceRig)) {
            $args4 += @("--ref-rig", (Resolve-Path -LiteralPath $ReferenceRig).Path)
        }
        if (-not [string]::IsNullOrWhiteSpace($Slot)) {
            $args4 += @("--slot", $Slot)
        }
        $lbl = "Stage 4e: Modular Clothes Weight Transfer & Rig"
    } elseif ($Type -eq "creature") {
        $script4 = Join-Path $ScriptsDir "04b_rig_creature.py"
        $lbl = "Stage 4b: Creature AI Auto-Rig"
    } else {
        $script4 = Join-Path $ScriptsDir "04c_rig_prop.py"
        $args4 += @("--name", $Name)
        $useStaticProp = $StaticProp -or ($Type -eq "prop" -and $Style -eq "stylized_quad" -and (-not $Articulated))
        if ($useStaticProp) {
            $args4 += "--static"
            $lbl = "Stage 4c: Static Prop (0 Bones) & Convex Collider"
        } else {
            $lbl = "Stage 4c: Prop Rigid Rig & Convex Collider"
        }
    }
    $args4 += $ExtraArgs
    $log4 = Join-Path $LogsDir ("stage04" + $Suffix + ".log")
    return Invoke-BlenderStage -Label ($lbl + $Suffix) -BlendFile $Stage3Blend -ScriptPath $script4 -ScriptArgs $args4 -LogFile $log4
}
$rc = Run-Stage4
if ($rc -ne 0) { exit $rc }

# --- STAGE 5: Strict Judge 18-Gate QA ---
function Run-Stage5 {
    param([string]$Suffix = "")
    $args5 = @($QaDir, $Name, "--type", $Type, "--style", $Style, "--budgets", $BudgetsPath, "--tex-dir", $TexDir, "--source-blend", $Stage1Blend)
    if (-not [string]::IsNullOrWhiteSpace($Profile)) {
        $args5 += @("--profile", $Profile)
    }
    if ($PreserveTrimUVs) {
        $args5 += "--preserve-trim-uvs"
    }
    if ($Type -eq "clothes" -and (-not [string]::IsNullOrWhiteSpace($Slot))) {
        $args5 += @("--slot", $Slot)
    }
    $log5 = Join-Path $LogsDir ("stage05" + $Suffix + ".log")
    return Invoke-BlenderStage -Label ("Stage 5: Strict Judge 18-Gate QA" + $Suffix) -BlendFile $Stage4Blend -ScriptPath (Join-Path $ScriptsDir "05_strict_judge_qa.py") -ScriptArgs $args5 -LogFile $log5 -AllowRejectExitCode
}

$qaRc = Run-Stage5

# --- 1x Automatic Recovery Retry on Fixable Gates ---
if ($qaRc -eq 2 -and (-not $NoRetry) -and (Test-Path -LiteralPath $QaReportPath)) {
    $qaObj = Get-Content -LiteralPath $QaReportPath -Raw | ConvertFrom-Json
    $failed = @($qaObj.failed_gates)
    $needRebake = ($failed -contains "bake_artifact_scan") -or ($failed -contains "normal_map_validity")
    $needRerig  = ($Type -in @("humanoid", "hero", "npc")) -and [string]::IsNullOrWhiteSpace($AccuRigFbx) -and (
        ($failed -contains "cross_leg_bleed") -or
        ($failed -contains "six_pose_deformation") -or
        ($failed -contains "joint_volume_retention")
    )

    if ($needRebake -or $needRerig) {
        Write-Host ""
        Write-Host "[Forge3D] Attempting 1x automatic recovery retry for failed gates: $($failed -join ', ')" -ForegroundColor Yellow

        if ($needRebake) {
            $rc = Run-Stage3 -ExtraArgs @("--cage-extrude", "0.04", "--bake-margin", "32") -Suffix "_retry"
            if ($rc -ne 0) { exit $rc }
            if (-not [string]::IsNullOrWhiteSpace($ExprSheet)) {
                $rc = Invoke-BlenderStage -Label "Stage 3b: Bake 6 Facial Expression Maps_retry" -BlendFile $Stage3Blend -ScriptPath (Join-Path $ScriptsDir "03b_bake_expressions.py") -ScriptArgs @((Resolve-Path -LiteralPath $ExprSheet).Path, $TexDir, "--report", $Stage3bReport) -LogFile (Join-Path $LogsDir "stage03b_retry.log")
                if ($rc -ne 0) { exit $rc }
            }
            # Must re-run Stage 4 after Stage 3 changes stage3.blend
            $needRerig = $true
        }

        if ($needRerig) {
            $rigRetryArgs = @()
            if ($Type -in @("humanoid", "hero", "npc") -and [string]::IsNullOrWhiteSpace($AccuRigFbx)) {
                $rigRetryArgs = @("--smooth-iters", "5", "--leg-margin", "0.008")
            }
            $rc = Run-Stage4 -ExtraArgs $rigRetryArgs -Suffix "_retry"
            if ($rc -ne 0) { exit $rc }
        }

        $qaRc = Run-Stage5 -Suffix "_retry"
    }
}

if ($qaRc -ne 0 -and (-not $ForceExport)) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Red
    Write-Host "  FORGE3D REJECTED BY STRICT JUDGE — UNITY EXPORT BLOCKED" -ForegroundColor Red
    if (Test-Path -LiteralPath $QaReportPath) {
        $qaFinal = Get-Content -LiteralPath $QaReportPath -Raw | ConvertFrom-Json
        Write-Host "  Score: $($qaFinal.score)/100 | Failed: $($qaFinal.failed_gates -join ', ')" -ForegroundColor Yellow
        Write-Host "  Sheet: $($qaFinal.contact_sheet)" -ForegroundColor Gray
    }
    Write-Host "  Report: $QaReportPath" -ForegroundColor Gray
    Write-Host "========================================================================" -ForegroundColor Red
    exit $qaRc
}

# --- STAGE 6: Unity 6 Mobile URP Export ---
$s6Args = @($UnityReadyDir, $Name, "--type", $Type, "--style", $Style, "--tex-dir", $TexDir, "--qa-report", $QaReportPath)
if ($Type -eq "clothes" -and (-not [string]::IsNullOrWhiteSpace($Slot))) {
    $s6Args += @("--slot", $Slot)
}
if ($ForceExport) {
    $s6Args += "--force"
}
$rc = Invoke-BlenderStage -Label "Stage 6: Export Unity 6 Mobile Bundle" -BlendFile $Stage4Blend -ScriptPath (Join-Path $ScriptsDir "06_export_unity.py") -ScriptArgs $s6Args -LogFile (Join-Path $LogsDir "stage06.log")
if ($rc -ne 0) { exit $rc }

# --- OPTIONAL SHOWCASE PREVIEW ---
if ($Showcase) {
    $prevPng = Join-Path $AssetDir "preview_phase1.png"
    $prevArgs = @("--source-blend", $Stage1Blend, "--output-blend", $Stage4Blend, "--tex-dir", $TexDir, "--out-png", $prevPng)
    $rc = Invoke-BlenderStage -Label "Preview: Source vs Low-Poly + Maps" -BlendFile "" -ScriptPath (Join-Path $ScriptsDir "render_preview.py") -ScriptArgs $prevArgs -LogFile (Join-Path $LogsDir "showcase.log")
    if ($rc -ne 0) { exit $rc }
}

$TotalTimer.Stop()
$totalSec = [math]::Round($TotalTimer.Elapsed.TotalSeconds, 1)

# Final Summary
$qaSummary = if (Test-Path -LiteralPath $QaReportPath) { Get-Content -LiteralPath $QaReportPath -Raw | ConvertFrom-Json } else { $null }
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  FORGE3D COMPLETE (${totalSec}s)  |  Verdict: $(if ($qaSummary) { $qaSummary.verdict + ' (' + $qaSummary.score + '/100)' } else { 'UNKNOWN' })" -ForegroundColor Green
Write-Host "  Unity Bundle:  $UnityReadyDir" -ForegroundColor White
Write-Host "  FBX Model:     $(Join-Path $UnityReadyDir ($Name + '.fbx'))" -ForegroundColor Gray
Write-Host "  QA Sheet PNG:  $(Join-Path $QaDir ($Name + '_strict_judge.png'))" -ForegroundColor Gray
Write-Host "  QA Report:     $QaReportPath" -ForegroundColor Gray
Write-Host "========================================================================" -ForegroundColor Green
exit 0
