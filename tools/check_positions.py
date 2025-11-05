import pandas as pd
import sys
csv='src/back_end/results/data/string_positions.csv'
try:
    reader=pd.read_csv(csv, chunksize=100000)
except Exception as e:
    print('ERROR reading CSV:', e)
    sys.exit(1)
max_abs=0.0
cols=None
for chunk in reader:
    if cols is None:
        cols=[c for c in chunk.columns if c.startswith('u_')]
    if cols:
        m=chunk[cols].abs().max().max()
        if m>max_abs:
            max_abs=float(m)
print('max_abs_u:', max_abs)
