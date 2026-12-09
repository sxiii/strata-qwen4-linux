<#
.SYNOPSIS
    Launch patched Strata with the recommended 1-env profile (75-row gfx1100 hipBLASLt
    tuning table + --prefill 8192 or 4096) on AMD Radeon RX 7900 XTX (24 GiB).

.EXAMPLE
    .\scripts\serve_lt75.ps1 -StrataExe C:\work\Strata\build-therock102\strata.exe -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin -ModelDir C:\models\qwen4 -DraftVocab C:\work\Strata\data\draft_vocab_latin.bin -Prefill 8192
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string]$StrataExe,
    [Parameter(Mandatory = $true)] [string]$RocmBin,
    [Parameter(Mandatory = $true)] [string]$ModelDir,
    [Parameter(Mandatory = $true)] [string]$DraftVocab,
    [ValidateSet(4096, 8192)] [int]$Prefill = 8192,
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$RecipeDir = Split-Path -Parent $PSScriptRoot
$TuningFile = Join-Path $RecipeDir "tuning\gfx1100-hipblaslt-100500-qwen4-2048-75row.txt"
if (-not (Test-Path $TuningFile)) {
    throw "Tuning table missing: $TuningFile"
}

# Start from a clean STRATA_* slate and set ONLY STRATA_HIPBLASLT_TUNING (1 env var).
Get-ChildItem Env:STRATA_* -ErrorAction SilentlyContinue | Remove-Item
$env:STRATA_HIPBLASLT_TUNING = $TuningFile
$env:PATH = "$RocmBin;$env:PATH"

$ArgsList = @(
    "serve",
    "--pack", (Join-Path $ModelDir "pack-iq3xxs-trunk40"),
    "--native", (Join-Path $ModelDir "qwen4-35b-a3b-iq3xxs-trunk40.gguf"),
    "--native-dense-gguf", (Join-Path $ModelDir "qwen4-35b-a3b-iq3xxs-trunk40.gguf"),
    "--ple-gguf", (Join-Path $ModelDir "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"),
    "--expert-profile", (Join-Path $ModelDir "expert-profile-40x256.bin"),
    "--expert-cache", "10240",
    "--max-context", "131072",
    "--kv", "int8",
    "--kv-resident", "20480",
    "--vram-reserve-mib", "1536",
    "--ple-io", "direct",
    "--prefill", "$Prefill",
    "--mtp", "q4_0-dvocab",
    "--mtp-draft-vocab", $DraftVocab,
    "--spec", "7",
    "--spec-min-p", "0.35",
    "--lookup-chain", "4",
    "--host", $ListenHost,
    "--port", "$Port"
)

Write-Host "Starting Strata (1-env LT75, --prefill $Prefill) on http://${ListenHost}:${Port}"
Write-Host "  STRATA_HIPBLASLT_TUNING=$TuningFile"
& $StrataExe @ArgsList
