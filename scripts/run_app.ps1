<#
.SYNOPSIS
    One-command clean-environment setup, HF verification, and launch for RibMap-X (Windows PowerShell 5.1+).
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [ValidateSet("auto", "cu128", "cu124", "cu121", "cpu")]
    [string]$TorchCuda = "auto",
    [int]$Port = 8765,
    [string]$HostAddress = "127.0.0.1",
    [ValidateSet("SEG-S1", "SEG-S0", "none")]
    [string]$SegModel = "SEG-S1",
    [ValidateSet("F1-PROJECTED", "F0", "none")]
    [string]$DetModel = "F1-PROJECTED",
    [ValidateSet("default", "val_fp_0.5")]
    [string]$ScoreMode = "default",
    [string]$VenvDir = ".venv-runtime",
    [string]$CacheDir = "",
    [switch]$PrepareOnly,
    [switch]$Offline,
    [switch]$NoFetchSample,
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = if ([System.IO.Path]::IsPathRooted($VenvDir)) { $VenvDir } else { Join-Path $RepoRoot $VenvDir }
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

# Detect GPU when TorchCuda is auto
$SelectedCuda = $TorchCuda
if ($SelectedCuda -eq "auto") {
    if ($Device -eq "cpu") {
        $SelectedCuda = "cpu"
    } else {
        $Smi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
        if ($Smi) {
            try {
                $GpuInfo = & $Smi.Source --query-gpu=name --format=csv,noheader 2>$null
                if ($LASTEXITCODE -eq 0 -and $GpuInfo) {
                    $SelectedCuda = "cu128"
                } else {
                    $SelectedCuda = "cpu"
                }
            } catch {
                $SelectedCuda = "cpu"
            }
        } else {
            $SelectedCuda = "cpu"
        }
    }
}

$TorchIndex = if ($SelectedCuda -eq "cpu") {
    "https://download.pytorch.org/whl/cpu"
} else {
    "https://download.pytorch.org/whl/$SelectedCuda"
}

Write-Host "[RibMap-X] Root: $RepoRoot"
Write-Host "[RibMap-X] Runtime venv: $VenvPath (PyTorch wheels: $SelectedCuda)"

if (-not (Test-Path $VenvPython)) {
    $Uv = Get-Command "uv" -ErrorAction SilentlyContinue
    if ($Uv) {
        & $Uv.Source venv --python 3.12 $VenvPath
    } else {
        $PyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            & $PyLauncher.Source -3.12 -m venv $VenvPath
        } else {
            & python -m venv $VenvPath
        }
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        throw "Failed to create Python virtual environment at $VenvPath"
    }
}

$ReqFile = Join-Path $RepoRoot "requirements_runtime.txt"
$StampFile = Join-Path $VenvPath ".ribmapx_runtime_installed"
$WantStamp = "$SelectedCuda|" + (Get-FileHash $ReqFile -Algorithm SHA256).Hash

$CurrentStamp = if (Test-Path $StampFile) { (Get-Content $StampFile -Raw).Trim() } else { "" }
if ($CurrentStamp -ne $WantStamp) {
    $Uv = Get-Command "uv" -ErrorAction SilentlyContinue
    if ($Uv) {
        & $Uv.Source pip install --python $VenvPython torch torchvision --index-url $TorchIndex
        if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch ($SelectedCuda)" }
        & $Uv.Source pip install --python $VenvPython -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to install runtime dependencies" }
        & $Uv.Source pip install --python $VenvPython --no-deps -e $RepoRoot
        if ($LASTEXITCODE -ne 0) { throw "Failed to install RibMap-X package" }
    } else {
        & $VenvPython -m pip install --upgrade pip
        & $VenvPython -m pip install torch torchvision --index-url $TorchIndex
        if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch ($SelectedCuda)" }
        & $VenvPython -m pip install -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to install runtime dependencies" }
        & $VenvPython -m pip install --no-deps -e $RepoRoot
        if ($LASTEXITCODE -ne 0) { throw "Failed to install RibMap-X package" }
    }
    Set-Content -Path $StampFile -Value $WantStamp -NoNewline
} else {
    Write-Host "[RibMap-X] Runtime environment already matches requirements ($SelectedCuda)."
}

$env:RIBMAPX_HOME = $RepoRoot
$env:PYTHONUTF8 = "1"
$Bootstrap = Join-Path $RepoRoot "scripts\bootstrap_app.py"
$ArgsList = @(
    $Bootstrap,
    "--host", $HostAddress,
    "--port", "$Port",
    "--device", $Device,
    "--seg-model", $SegModel,
    "--det-model", $DetModel,
    "--score-mode", $ScoreMode
)
if ($CacheDir) { $ArgsList += @("--cache-dir", $CacheDir) }
if (-not $NoFetchSample) { $ArgsList += "--fetch-sample" }
if ($Offline) { $ArgsList += "--offline" }
if ($PrepareOnly) { $ArgsList += "--prepare-only" }
if ($OpenBrowser) { $ArgsList += "--open-browser" }

& $VenvPython @ArgsList
exit $LASTEXITCODE
