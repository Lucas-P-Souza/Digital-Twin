# build.ps1
# PowerShell build helper for the c++ pybind11 module
# - Activates nearest .venv found in parent directories
# - Creates build dir if missing
# - Runs CMake configure (Release) using Python from .venv and pybind11 from .venv when available
# - Runs cmake --build (parallel) to produce the .pyd
# - Prints instructions to import the module from Python

param(
    [switch]$NoActivate  # pass -NoActivate to skip activating the found venv
)

$ErrorActionPreference = 'Stop'

function Find-VenvUpwards {
    param([string]$startDir)
    $cur = $startDir
    while ($cur -ne [System.IO.Path]::GetPathRoot($cur)) {
        $cand = Join-Path $cur '.venv'
        if (Test-Path $cand) { return (Resolve-Path $cand).Path }
        $cur = Split-Path -Parent $cur
    }
    return $null
}

Write-Host "[build.ps1] Starting build helper..." -ForegroundColor Cyan
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition

# Locate .venv
$venvPath = Find-VenvUpwards -startDir $scriptDir
if (-not $venvPath) {
    Write-Warning ".venv not found in parent directories. The script will try to continue but CMake may fail to find pybind11/Python." 
} else {
    Write-Host "Found .venv at: $venvPath"
}

if ($venvPath -and -not $NoActivate) {
    $activateScript = Join-Path $venvPath 'Scripts\Activate.ps1'
    if (Test-Path $activateScript) {
        Write-Host "Activating venv: $activateScript"
        & $activateScript
    } else {
        Write-Warning "Activate script not found at $activateScript. Skipping activation." 
    }
} else {
    if ($NoActivate) { Write-Host "Skipping venv activation (requested)." }
}

# Determine Python executable to pass to CMake
if ($venvPath) {
    $pythonExe = Join-Path $venvPath 'Scripts\python.exe'
    if (-not (Test-Path $pythonExe)) {
        Write-Warning "Python executable not found at $pythonExe. Falling back to 'python' in PATH."; $pythonExe = 'python'
    }
} else {
    $pythonExe = 'python'
}

# If pybind11 exists in venv, get its cmake dir
$pybind11CMakeDir = $null
if ($venvPath) {
    $cand = Join-Path $venvPath 'Lib\site-packages\pybind11\share\cmake\pybind11'
    if (Test-Path $cand) { $pybind11CMakeDir = (Resolve-Path $cand).Path; Write-Host "Found pybind11 CMake dir: $pybind11CMakeDir" }
}

# If repository has third_party/eigen-3.4.1, use it
$eigenDir = $null
$repoRoot = $null
if ($venvPath) { $repoRoot = Split-Path -Parent $venvPath } else { $repoRoot = Split-Path -Parent $scriptDir }
$candEigen = Join-Path $repoRoot 'third_party\eigen-3.4.1'
if (Test-Path $candEigen) { $eigenDir = (Resolve-Path $candEigen).Path; Write-Host "Found Eigen at: $eigenDir" }

# Ensure build directory exists
$buildDir = Join-Path $scriptDir 'build'
if (-not (Test-Path $buildDir)) { New-Item -ItemType Directory -Path $buildDir | Out-Null; Write-Host "Created build directory: $buildDir" }

# Prepare CMake configure arguments
# Ask pybind11 to find Python (ensures Python libs/headers are discovered in the venv)
$cmakeArgs = @('-S', $scriptDir, '-B', $buildDir, '-D', 'CMAKE_BUILD_TYPE=Release', '-D', "Python_EXECUTABLE=$pythonExe", '-D', 'PYBIND11_FINDPYTHON=ON')
if ($pybind11CMakeDir) { $cmakeArgs += ('-D', "pybind11_DIR=$pybind11CMakeDir") }
if ($eigenDir) { $cmakeArgs += ('-D', "EIGEN3_INCLUDE_DIR=$eigenDir") }

Write-Host "Running CMake configure..." -ForegroundColor Green
Write-Host "cmake $($cmakeArgs -join ' ')" -ForegroundColor DarkGray

$configure = & cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { Write-Error "CMake configure failed with exit code $LASTEXITCODE"; exit $LASTEXITCODE }

# Build (parallel)
$procCount = [int]([System.Environment]::ProcessorCount)
Write-Host "Building (parallel=$procCount)..." -ForegroundColor Green
$buildArgs = @('--build', $buildDir, '--config', 'Release', '--parallel', $procCount)
Write-Host "cmake $($buildArgs -join ' ')" -ForegroundColor DarkGray
$buildOut = & cmake @buildArgs
if ($LASTEXITCODE -ne 0) { Write-Error "Build failed with exit code $LASTEXITCODE"; exit $LASTEXITCODE }

Write-Host "Build finished." -ForegroundColor Cyan

# Locate built .pyd (Release folder)
$releaseDir = Join-Path $buildDir 'Release'
# Common pattern: dt_timeint*.pyd
$pyds = @()
if (Test-Path $releaseDir) { $pyds = Get-ChildItem -Path $releaseDir -Filter '*.pyd' -File -ErrorAction SilentlyContinue }

if ($pyds.Count -eq 0) {
    Write-Warning "No .pyd found under $releaseDir. You may need to check CMake output to confirm build artifacts location."
} else {
    Write-Host "Found built module(s):" -ForegroundColor Green
    $pyds | ForEach-Object { Write-Host " - $($_.FullName)" }
}

# If we found built .pyd files, copy the first one into the repository
# top-level package `dt_timeint`. This inlines the previous helper so
# `build.ps1` is the single canonical script to build+install the artifact.
if ($pyds.Count -gt 0) {
    try {
        # Determine repository root (prefer venv parent when available)
        if ($venvPath) { $repoRoot = Split-Path -Parent $venvPath } else { $repoRoot = Split-Path -Parent $scriptDir }
        $dstDir = Join-Path $repoRoot 'dt_timeint'
        if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Path $dstDir | Out-Null }
        $src = $pyds[0].FullName
        $dst = Join-Path $dstDir 'dt_timeint.pyd'
        Write-Host "Copying built .pyd into top-level dt_timeint package..." -ForegroundColor Cyan
        Copy-Item -Path $src -Destination $dst -Force
        Write-Host "Copied to: $dst" -ForegroundColor Green
    } catch {
        Write-Warning "Automatic copy of .pyd into dt_timeint package failed: $($_.Exception.Message)"
    }
}

# Print quick test instruction for Python import
Write-Host "`nTo test the module from the project venv run (PowerShell):" -ForegroundColor Yellow
# Prepare a Python-safe path (escape backslashes)
$releaseForPython = $releaseDir -replace '\\','\\\\'
if ($venvPath) {
    Write-Host "& '$venvPath\Scripts\Activate.ps1'  # (if not already active)"
    $inner = "import sys; sys.path.insert(0, '$releaseForPython'); import dt_timeint; print(dt_timeint)"
    $pyCmd = 'python -c "' + $inner + '"'
    Write-Host $pyCmd
} else {
    $inner = "import sys; sys.path.insert(0, '$releaseForPython'); import dt_timeint; print(dt_timeint)"
    $pyCmd = 'python -c "' + $inner + '"'
    Write-Host $pyCmd
}

Write-Host "`nDone." -ForegroundColor Cyan
