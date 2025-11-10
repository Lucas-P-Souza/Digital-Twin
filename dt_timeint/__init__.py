"""dt_timeint package wrapper.

This wrapper will try several strategies to load the compiled extension so that
``import dt_timeint`` works when running ``python src/back_end/main.py``.

Strategy:
1. Try to import a sibling compiled module named ``_dt_timeint`` (if present).
2. Otherwise, search the package directory for a compiled extension (``*.pyd``) and
   load it using an ExtensionFileLoader under the module name ``dt_timeint`` so the
   extension's PyInit symbol matches.

If loading fails, callers can inspect the underlying exception by calling
``dt_timeint._raise_load_error()``.
"""

_DT_TIMEINT_LOADED = False
_load_error = None

import importlib.machinery, importlib.util, sys, pathlib, types

# 1) Prefer a sibling compiled module named _dt_timeint
try:
    from ._dt_timeint import *   # noqa: F401,F403
    _DT_TIMEINT_LOADED = True
except Exception as _e1:
    _load_error = _e1

if not _DT_TIMEINT_LOADED:
    # 2) Try to locate any compiled extension file in this package and load it as
    # the module name 'dt_timeint' (this matches the PyInit symbol usually built).
    try:
        pkg_dir = pathlib.Path(__file__).parent
        pyd_path = None
        for p in pkg_dir.iterdir():
            if p.suffix.lower() in ('.pyd', '.dll') and 'dt_timeint' in p.name.lower():
                pyd_path = str(p)
                break
        if pyd_path:
            loader = importlib.machinery.ExtensionFileLoader('dt_timeint', pyd_path)
            spec = importlib.util.spec_from_loader('dt_timeint', loader)
            module = importlib.util.module_from_spec(spec)
            # Execute the compiled module; it should register as module name 'dt_timeint'
            loader.exec_module(module)
            # Copy public attributes into this package module namespace
            for k, v in module.__dict__.items():
                if not k.startswith('_'):
                    globals()[k] = v
            _DT_TIMEINT_LOADED = True
        else:
            # No compiled file found; keep the original error (if any)
            pass
    except Exception as _e2:
        # Record whichever error happened last
        _load_error = _e2

def _is_loaded():
    """Return True if the compiled extension loaded successfully."""
    return _DT_TIMEINT_LOADED

if not _DT_TIMEINT_LOADED:
    def _raise_load_error():
        """Raise a helpful ImportError including the original exception details."""
        raise ImportError(f"dt_timeint extension did not load: {_load_error}")
    globals()['_raise_load_error'] = _raise_load_error
