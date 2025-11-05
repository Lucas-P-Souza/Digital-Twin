"""Lightweight package wrapper to expose the compiled dt_timeint extension.

This package tries to load a binary extension named `_dt_timeint*.pyd` placed
next to this __init__.py (preferred), or falls back to locating the
build/Release directory under `src/back_end/fem/c++/build/Release`.

Usage:
    import dt_timeint
    # functions are available at module level

This keeps imports stable during development without installing the .pyd
into the venv site-packages. Use the provided script
`src/back_end/fem/c++/copy_pyd_to_dt_timeint_pkg.ps1` to copy the built
artifact into this package as `_dt_timeint.pyd`.
"""
from __future__ import annotations
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

__all__ = []

_LOADED = None

def _try_load(path: Path, module_fqname: str):
    """Load an extension module from path under the given fully-qualified
    module name (e.g. 'dt_timeint.dt_timeint') and return the module."""
    loader = importlib.machinery.ExtensionFileLoader(module_fqname, str(path))
    spec = importlib.util.spec_from_loader(module_fqname, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _locate_and_load():
    here = Path(__file__).resolve().parent
    # 1) Prefer a local dt_timeint*.pyd placed inside this package and import
    # it as a submodule (dt_timeint.dt_timeint). This avoids name collisions
    # with the package itself.
    candidates = list(here.glob('dt_timeint*.pyd')) + list(here.glob('_dt_timeint*.pyd'))
    if candidates:
        return _try_load(candidates[0], f"{__package__}.dt_timeint")

    # 2) Try the common local build/Release path relative to the repository root.
    # Walk upwards until we find a directory containing 'src', otherwise use
    # the current directory as a fallback.
    repo_root = here
    cur = here
    while True:
        if (cur / 'src').exists():
            repo_root = cur
            break
        if cur.parent == cur:
            # reached filesystem root
            repo_root = here
            break
        cur = cur.parent

    build_release = repo_root / 'src' / 'back_end' / 'fem' / 'c++' / 'build' / 'Release'
    if build_release.exists():
        pyds = list(build_release.glob('dt_timeint*.pyd'))
        if pyds:
            return _try_load(pyds[0], f"{__package__}.dt_timeint")

    # 3) No further fallback here — if we didn't find a binary artifact,
    #    return None so the caller raises a clear ImportError.
    return None


_LOADED = _locate_and_load()
if _LOADED is None:
    raise ImportError("Could not find compiled dt_timeint extension. Build it and place the .pyd in this package (see src/back_end/fem/c++/copy_pyd_to_dt_timeint_pkg.ps1)")

# Expose symbols at package level
for k, v in list(vars(_LOADED).items()):
    # Skip private names and module objects exported by the extension
    if k.startswith('_'):
        continue
    if isinstance(v, type(sys)):
        # skip module objects (e.g. importlib, sys) to avoid leaking internals
        continue
    globals()[k] = v
    __all__.append(k)

# Clean up helper names from this package's namespace if present
for _n in ('importlib', 'importlib.machinery', 'importlib.util', 'sys', 'Path', '_LOADED', '_try_load', '_locate_and_load', 'here', 'repo_root', 'cur', 'build_release', 'pyds', 'candidates'):
    globals().pop(_n, None)
