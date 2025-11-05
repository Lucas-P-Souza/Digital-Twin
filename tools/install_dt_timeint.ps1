# tools\install_dt_timeint.ps1
# Usage: from repo root (where `src` is), run:
#   powershell -ExecutionPolicy Bypass -File .\tools\install_dt_timeint.ps1

$ErrorActionPreference = 'Stop'

# Adjust these relative paths if your build output is different
$repoRoot = (Resolve-Path .).Path
$sourcePyd = Join-Path $repoRoot 'src\back_end\fem\c++\build\Release\dt_timeint.cp313-win_amd64.pyd'
$destPackage = Join-Path $repoRoot 'src\back_end\dt_timeint'
$destPyd = Join-Path $destPackage '_dt_timeint.pyd'
$initFile = Join-Path $destPackage '__init__.py'

if (-not (Test-Path $sourcePyd)) {
    Write-Error "Compiled module not found at: $sourcePyd"
    Write-Host "Make sure you built the extension and that the path is correct."
    exit 1
}

# Create package dir
New-Item -ItemType Directory -Path $destPackage -Force | Out-Null

# Copy and rename the .pyd into the package (overwrite if exists)
Copy-Item -Path $sourcePyd -Destination $destPyd -Force

# Create __init__.py that re-exports the extension symbols and provides a load-check helper
$initContent = @'
# dt_timeint package wrapper
# Re-export symbols from the compiled extension _dt_timeint.
try:
    from ._dt_timeint import *   # noqa: F401,F403
    _DT_TIMEINT_LOADED = True
except Exception as _e:
    _DT_TIMEINT_LOADED = False
    _load_error = _e

def _is_loaded():
    """Return True if the compiled extension loaded successfully."""
    return _DT_TIMEINT_LOADED

if not _DT_TIMEINT_LOADED:
    # Provide a helpful ImportError when user attempts to use the package
    def _raise_load_error():
        raise ImportError(f"dt_timeint extension did not load: {_load_error}")
    # Expose the helper so scripts can call dt_timeint._raise_load_error() to see details.
    globals()['_raise_load_error'] = _raise_load_error
'@

# Write __init__.py (UTF8)
Set-Content -Path $initFile -Value $initContent -Encoding UTF8

Write-Host "Copied compiled extension to: $destPyd"
Write-Host "Created package wrapper: $initFile"
Write-Host ""

# Optional quick import test using the venv interpreter if it exists:
$venvPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (Test-Path $venvPython) {
    Write-Host 'Quick import test with venv python...'
    # Create a tiny temp python script to avoid complex quoting across PowerShell/python
    $temp = Join-Path (Join-Path $repoRoot 'src\back_end') 'dt_timeint_import_test.py'
    $script = @'
import dt_timeint
print('dt_timeint importable? ->', getattr(dt_timeint, '_is_loaded', lambda: False)())
'@
    Set-Content -Path $temp -Value $script -Encoding UTF8
    try {
        & $venvPython $temp
    } finally {
        Remove-Item $temp -Force
    }
} else {
    Write-Host "Venv python not found at $venvPython; to test do:"
    Write-Host '  python -c "import dt_timeint; print(dt_timeint._is_loaded())"'
}

Write-Host ""
Write-Host "Now you can run: python src/back_end/main.py"
