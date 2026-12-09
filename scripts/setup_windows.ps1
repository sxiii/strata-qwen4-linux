<#
.SYNOPSIS
    Reproducibly clone Niko1221/Strata @ v0.2.27, apply all 20 verified HIP patches,
    verify the exact git tree SHA, build for AMD Radeon RX 7900 XTX (gfx1100) with
    AMD TheRock 10.2.0, run gfx11_extra_test, and audit zero register spills.

.EXAMPLE
    .\scripts\setup_windows.ps1 -StrataDir C:\work\Strata -RocmDevelRoot C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$StrataDir,

    [Parameter(Mandatory = $true)]
    [string]$RocmDevelRoot,

    [string]$BuildDir = "build-therock102",
    [string]$PythonExe = "python",
    [int]$Jobs = 0
)

$ErrorActionPreference = "Stop"
$RecipeDir = Split-Path -Parent $PSScriptRoot
$PinsPath = Join-Path $RecipeDir "pins.json"
$Pins = Get-Content -Raw $PinsPath | ConvertFrom-Json

Write-Host "==> 1. Verifying recipe patch & tuning SHA-256 pins..."
& $PythonExe (Join-Path $RecipeDir "scripts\verify_pins.py") --pins $PinsPath
if ($LASTEXITCODE -ne 0) { throw "verify_pins.py failed" }

Write-Host "==> 2. Cloning Niko1221/Strata at pinned tag $($Pins.engine.tag) ($($Pins.engine.rev))..."
if (-not (Test-Path $StrataDir)) {
    git clone --no-checkout $Pins.engine.repo $StrataDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
}
git -C $StrataDir config core.autocrlf false
git -C $StrataDir fetch --tags origin
git -C $StrataDir checkout --force $Pins.engine.rev
if ($LASTEXITCODE -ne 0) { throw "git checkout $($Pins.engine.rev) failed" }

$BaseTree = (git -C $StrataDir rev-parse "HEAD^{tree}").Trim()
if ($BaseTree -ne $Pins.engine.base_tree) {
    throw "Base tree SHA mismatch: got $BaseTree, expected $($Pins.engine.base_tree)"
}
Write-Host "    Base tree SHA verified: $BaseTree"

Write-Host "==> 3. Applying 20 HIP patches via git am..."
$PatchFiles = Get-ChildItem -Path (Join-Path $RecipeDir "patches\hip") -Filter "*.patch" | Sort-Object Name | ForEach-Object { $_.FullName }
git -C $StrataDir -c user.name="Strata Recipe" -c user.email="recipe@users.noreply.github.com" am @PatchFiles
if ($LASTEXITCODE -ne 0) { throw "git am failed" }

Write-Host "==> 4. Verifying exact patched tree SHA..."
& $PythonExe (Join-Path $RecipeDir "scripts\verify_pins.py") --pins $PinsPath --strata-dir $StrataDir
if ($LASTEXITCODE -ne 0) { throw "Patched tree SHA verification failed" }

$ClangPP = Join-Path $RocmDevelRoot "lib\llvm\bin\clang++.exe"
$LlvmReadobj = Join-Path $RocmDevelRoot "lib\llvm\bin\llvm-readobj.exe"
if (-not (Test-Path $ClangPP)) {
    throw "clang++.exe not found under RocmDevelRoot: $ClangPP"
}

$RocmBin = Join-Path $RocmDevelRoot "bin"
$env:PATH = "$RocmBin;$env:PATH"

$FullBuildDir = Join-Path $StrataDir $BuildDir
Write-Host "==> 5. Configuring CMake (Ninja, gfx1100, q4_lite, Release)..."
$CmakeArgs = @(
    "-G", "Ninja",
    "-S", (Join-Path $StrataDir "engine"),
    "-B", $FullBuildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CXX_COMPILER=$ClangPP",
    "-DCMAKE_HIP_COMPILER=$ClangPP",
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$RocmDevelRoot",
    "-DCMAKE_HIP_ARCHITECTURES=gfx1100",
    "-DSTRATA_ENABLE_HIP=ON",
    "-DSTRATA_ENABLE_CUDA=OFF",
    "-DSTRATA_ENABLE_SYCL=OFF",
    "-DSTRATA_GEOMETRY=q4_lite",
    "-DSTRATA_NATIVE_EXPERTS=ON",
    "-DSTRATA_Q6K_EXPERTS=ON",
    "-DSTRATA_AMD_COMMUNITY_TUNING=ON",
    "-DSTRATA_OWN_CPU_QUANT=ON",
    "-DSTRATA_PORTABLE=ON"
)
cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

Write-Host "==> 6. Building strata.exe..."
$BuildArgs = @("--build", $FullBuildDir, "--target", "strata")
if ($Jobs -gt 0) { $BuildArgs += @("-j", "$Jobs") }
cmake @BuildArgs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

Write-Host "==> 7. Compiling & running gfx11_extra_test..."
$TestExe = Join-Path $FullBuildDir "gfx11_extra_test.exe"
& $ClangPP -std=c++20 -I (Join-Path $StrataDir "engine\include") (Join-Path $StrataDir "engine\src\core\gfx11_extra_test.cpp") (Join-Path $StrataDir "engine\src\core\arch_defaults.cpp") -o $TestExe
if ($LASTEXITCODE -ne 0) { throw "gfx11_extra_test compile failed" }
& $TestExe
if ($LASTEXITCODE -ne 0) { throw "gfx11_extra_test failed" }

Write-Host "==> 8. Auditing embedded AMDGPU HSACO for zero register spills (rdna_mmvq.cu.obj)..."
$MmObj = Get-ChildItem -Path $FullBuildDir -Recurse -Filter "*rdna_mmvq*.obj" | Select-Object -First 1
if ($null -eq $MmObj) { throw "rdna_mmvq*.obj not found under $FullBuildDir" }
& $PythonExe (Join-Path $RecipeDir "scripts\verify_hsaco_spills.py") $MmObj.FullName --llvm-readobj $LlvmReadobj
if ($LASTEXITCODE -ne 0) { throw "HSACO zero-spill audit failed" }

Write-Host ""
Write-Host "BUILD & VERIFICATION COMPLETE:"
Write-Host "  Binary: $(Join-Path $FullBuildDir 'strata.exe')"
Write-Host "  Notice: Ship THIRD_PARTY_MIT_LLAMAMPERE.md alongside exported binaries."
