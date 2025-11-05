from pathlib import Path
import sys
ROOT = Path('.').resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.back_end.fem.formulation import build_global_mkc_from_config
M,K,C,meta = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
print('K diag (first 10):', K.diagonal()[:10])
print('K diag stats: min, max, mean =', K.diagonal().min(), K.diagonal().max(), K.diagonal().mean())
print('Typical K magnitude at interior node ~ index 25:', K.diagonal()[25])
