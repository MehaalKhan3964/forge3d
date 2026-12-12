<#
.SYNOPSIS
  Forge3D Universal Batch Orchestrator — Process multiple characters, NPCs, modular clothes, props, or creatures in one command.
.EXAMPLE
  .\batch_forge3d.ps1 -Folder ".\raw_props" -Type prop -Style faceted -Pivot bottom
  .\batch_forge3d.ps1 -Manifest ".\assets_batch.json"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$Manifest = "",

    [Parameter(Mandatory = $false)]
    [string]$Folder = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("humanoid", "hero", "npc", "clothes", "creature", "prop")]
    [string]$Type = "prop",

    [Parameter(Mandatory = $false)]
    [ValidateSet("auto", "detailed", "faceted")]
    [string]$Style = "auto",

    [Parameter(Mandatory = $false)]
    [ValidateSet("bottom", "center")]
    [string]$Pivot = "bottom",

    [Parameter(Mandatory = $false)]
    [string]$OutRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PipelineRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ForgeScript  = Join-Path $PipelineRoot "forge3d.ps1"
if ([string]::IsNullOrWhiteSpace($OutRoot)) {
    $OutRoot = Join-Path $PipelineRoot "out"
}

$Jobs = New-Object System.Collections.Generic.List[object]

if (-not [string]::IsNullOrWhiteSpace($Manifest)) {
    if (-not (Test-Path -LiteralPath $Manifest)) {
        Write-Host "[Forge3DBatch] ERROR: Manifest not found: $Manifest" -ForegroundColor Red
        exit 1
    }
    $items = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
    foreach ($it in $items) {
        $Jobs.Add($it)
    }
} elseif (-not [string]::IsNullOrWhiteSpace($Folder)) {
    if (-not (Test-Path -LiteralPath $Folder)) {
        Write-Host "[Forge3DBatch] ERROR: Folder not found: $Folder" -ForegroundColor Red
        exit 1
    }
    $files = Get-ChildItem -LiteralPath $Folder -File | Where-Object { $_.Extension -in @(".glb", ".gltf", ".fbx", ".obj") }
    foreach ($f in $files) {
        $Jobs.Add([PSCustomObject]@{
            input = $f.FullName
            name  = ([System.IO.Path]::GetFileNameWithoutExtension($f.Name) -replace '[^A-Za-z0-9_\-]', '_')
            type  = $Type
            style = $Style
            pivot = $Pivot
        })
    }
} else {
    Write-Host "[Forge3DBatch] ERROR: Specify either -Manifest <json> or -Folder <dir>." -ForegroundColor Red
    exit 1
}

if ($Jobs.Count -eq 0) {
    Write-Host "[Forge3DBatch] No assets found to process." -ForegroundColor Yellow
    exit 0
}

$Results = New-Object System.Collections.Generic.List[object]
$FailedCount = 0

foreach ($job in $Jobs) {
    $inPath = [string]$job.input
    $name   = if ($job.PSObject.Properties['name'] -and $job.name) { [string]$job.name } else { [System.IO.Path]::GetFileNameWithoutExtension($inPath) }
    $jType  = if ($job.PSObject.Properties['type'] -and $job.type) { [string]$job.type } else { $Type }
    $jStyle = if ($job.PSObject.Properties['style'] -and $job.style) { [string]$job.style } else { $Style }
    $jPivot = if ($job.PSObject.Properties['pivot'] -and $job.pivot) { [string]$job.pivot } else { $Pivot }

    $fArgs = @(
        "-ExecutionPolicy", "Bypass", "-File", $ForgeScript,
        "-Input", $inPath,
        "-Name", $name,
        "-Type", $jType,
        "-Style", $jStyle,
        "-Pivot", $jPivot,
        "-OutRoot", $OutRoot
    )
    if ($job.PSObject.Properties['height'] -and [double]$job.height -gt 0.0) {
        $fArgs += @("-Height", [string]$job.height)
    }
    if ($job.PSObject.Properties['profile'] -and $job.profile) {
        $fArgs += @("-Profile", [string]$job.profile)
    }
    if ($job.PSObject.Properties['ref_rig'] -and $job.ref_rig) {
        $fArgs += @("-ReferenceRig", [string]$job.ref_rig)
    }
    if ($job.PSObject.Properties['expr_sheet'] -and $job.expr_sheet) {
        $fArgs += @("-ExprSheet", [string]$job.expr_sheet)
    }
    if ($job.PSObject.Properties['target_tris'] -and [int]$job.target_tris -gt 0) {
        $fArgs += @("-TargetTris", [string]$job.target_tris)
    }

    Write-Host ""
    Write-Host "[Forge3DBatch] Processing '$name' ($jType / $jStyle)..." -ForegroundColor Cyan
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & powershell @fArgs
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    $status = if ($rc -eq 0) { "PASSED" } else { "FAILED" }
    if ($rc -ne 0) { $FailedCount++ }

    $qaFile = Join-Path (Join-Path (Join-Path $OutRoot $name) "qa") "qa_report.json"
    $score = $null
    if (Test-Path -LiteralPath $qaFile) {
        try {
            $q = Get-Content -LiteralPath $qaFile -Raw | ConvertFrom-Json
            $score = $q.score
        } catch { }
    }

    $Results.Add([PSCustomObject]@{
        name   = $name
        type   = $jType
        style  = $jStyle
        status = $status
        score  = $score
        exit   = $rc
        bundle = Join-Path (Join-Path $OutRoot $name) "unity_ready"
    })
}

$SummaryPath = Join-Path $OutRoot "batch_summary.json"
$Results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $SummaryPath -Encoding UTF8

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  FORGE3D BATCH COMPLETE: $($Results.Count - $FailedCount)/$($Results.Count) PASSED" -ForegroundColor White
$Results | Format-Table name, type, style, status, score, exit -AutoSize
Write-Host "  Summary JSON: $SummaryPath" -ForegroundColor Gray
Write-Host "========================================================================" -ForegroundColor Cyan

if ($FailedCount -gt 0) { exit 1 }
exit 0
