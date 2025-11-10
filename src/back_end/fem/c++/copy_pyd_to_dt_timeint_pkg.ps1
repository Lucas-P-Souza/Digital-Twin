<#
Copies the built dt_timeint .pyd from the local C++ build/Release folder into
the repository top-level package `dt_timeint` as `_dt_timeint.pyd`.

Usage (PowerShell, from repo root):
    & .\src\back_end\fem\c++\copy_pyd_to_dt_timeint_pkg.ps1

This is intentionally conservative: it locates a dt_timeint*.pyd artifact in
the build/Release directory and copies it to dt_timeint\_dt_timeint.pyd.
#>

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition

# Find the repository root by walking upwards until we find a top-level `dt_timeint`
function Find-RepoRootUpwards {
    param([string]$startDir)
    $resolved = Resolve-Path $startDir -ErrorAction SilentlyContinue
    if ($resolved) { $cur = $resolved.Path } else { $cur = $startDir }
    $lastCandidate = $null
    while ($true) {
        if (-not [string]::IsNullOrWhiteSpace($cur)) {
            if (Test-Path (Join-Path $cur 'dt_timeint')) { $lastCandidate = $cur }
        } else {
            break
        }
        # guard against empty current path before computing parent
        $parent = Split-Path -Parent $cur
        if ($parent -eq $cur) { break }
        $cur = $parent
    }
    if ($lastCandidate) { return $lastCandidate }
    # fallback: use startDir's parent parent if nothing found
    return (Split-Path -Parent (Split-Path -Parent $startDir))
}

$repoRoot = Find-RepoRootUpwards -startDir $scriptDir
$buildRelease = Join-Path $scriptDir 'build\Release'
if (-not (Test-Path $buildRelease)) {
    Write-Error "Build Release directory not found: $buildRelease"
    exit 1
}

# find a dt_timeint*.pyd
$pyds = Get-ChildItem -Path $buildRelease -Filter 'dt_timeint*.pyd' -File -ErrorAction SilentlyContinue
if ($pyds.Count -eq 0) {
    Write-Error "No dt_timeint*.pyd found under $buildRelease"
    exit 2
}

$src = $pyds[0].FullName
$dstDir = Join-Path $repoRoot 'dt_timeint'
if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Path $dstDir | Out-Null }
$dst = Join-Path $dstDir 'dt_timeint.pyd'

Write-Host "Copying:`n  $src`n-> $dst"
Copy-Item -Path $src -Destination $dst -Force
Write-Host "Done. You can now 'import dt_timeint' from the repository root."