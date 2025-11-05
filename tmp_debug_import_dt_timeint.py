import traceback
import sys
print('CWD:', __import__('os').getcwd())
print('PYTHON:', sys.executable)
try:
    import dt_timeint
    print('IMPORT OK')
    print('symbols:', [n for n in dir(dt_timeint) if not n.startswith('_')])
except Exception:
    traceback.print_exc()
    sys.exit(2)
