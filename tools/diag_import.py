import sys
from pathlib import Path
ROOT = Path('.').resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    import src.back_end.fem.time_integration as ti
    print('loaded time_integration, has integrer:', hasattr(ti, 'integrer_newmark_beta'))
    print('module dict keys (sample):', [k for k in dir(ti) if not k.startswith('_')][:40])
except Exception as e:
    print('IMPORT ERROR:', repr(e))
    import traceback
    traceback.print_exc()
