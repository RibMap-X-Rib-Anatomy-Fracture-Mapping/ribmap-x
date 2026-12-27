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
    [string]$SegModel = "",
    [ValidateSet("F1-PROJECTED", "F0", "none")]
    [string]$DetModel = "",
    [ValidateSet("default", "val_fp_0.5")]
    [string]$ScoreMode = "default",
    [string]$VenvDir = "",
    [string]$Wheelhouse = "",
    [string]$CacheDir = "",
    [switch]$PrepareOnly,
    [switch]$Offline,
    [switch]$NoFetchSample,
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Setup = Join-Path $RepoRoot "scripts\runtime_env.py"
$ArgsList = @($Setup, "--host", $HostAddress, "--port", "$Port", "--device", $Device,
    "--torch-cuda", $TorchCuda, "--score-mode", $ScoreMode)
if ($VenvDir) { $ArgsList += @("--venv-dir", $VenvDir) }
if ($Wheelhouse) { $ArgsList += @("--wheelhouse", $Wheelhouse) }
if ($SegModel) { $ArgsList += @("--seg-model", $SegModel) }
if ($DetModel) { $ArgsList += @("--det-model", $DetModel) }
if ($CacheDir) { $ArgsList += @("--cache-dir", $CacheDir) }
if ($NoFetchSample) { $ArgsList += "--no-fetch-sample" }
if ($Offline) { $ArgsList += "--offline" }
if ($PrepareOnly) { $ArgsList += "--prepare-only" }
if ($OpenBrowser) { $ArgsList += "--open-browser" }
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 @ArgsList
} elseif (Get-Command uv -ErrorAction SilentlyContinue) {
    $Python = & uv python find --offline 3.12
    if ($LASTEXITCODE -ne 0) { throw "Install Python 3.12 first." }
    & $Python @ArgsList
} else {
    & python @ArgsList
}
exit $LASTEXITCODE
