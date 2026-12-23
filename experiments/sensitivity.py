"""Re-estimate HOLD with training-only encoders, leaving the archive intact."""
from pathlib import Path
import sys
import pandas as pd
import data
from run import run
from check import rates

out = Path('../runs/encoding')


def summarize():
    rows = []
    for name in data.HOLD:
        d = pd.read_csv(out/f'{name}.csv').dropna(subset=['drop'])
        d = d[~d.scen.isin(['offset','scale','stuck','noise'])].copy()
        d['ds'] = name
        d['y'] = (d['drop']>=.03).astype(int)
        rows.append(d)
    d = pd.concat(rows,ignore_index=True)
    table = pd.concat({m:rates(d,d[m]) for m in ['o_fixed','o_adapt']},axis=1)
    print(table.mean().round(4))
    table.columns = ['_'.join(pair) for pair in table.columns]
    table.to_csv(out/'summary.csv')


if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['--summary']:
        summarize()
    else:
        for name in sys.argv[1:] or data.HOLD:
            if name not in data.HOLD:
                raise ValueError(name)
            run(name,check=True).to_csv(out/f'{name}.csv',index=False)
            print(name,flush=True)
        if not sys.argv[1:]:
            summarize()
