"""Recompute the original decisions and drops from source data."""
import sys

import numpy as np, pandas as pd
from run import run
import data

def verify(name):
    actual = run(name, check=True, archived=True)
    saved = pd.read_csv(f'out/{name}.csv.gz')
    for key in ('split','scen','o_fixed','o_adapt'):
        np.testing.assert_array_equal(actual[key],saved[key],err_msg=f'{name}: {key}')
    np.testing.assert_allclose(actual['drop'],saved['drop'],rtol=5.1e-5,atol=1e-12,equal_nan=True)
    changed = (actual['drop']>=.03)!=(saved['drop']>=.03)
    if changed.any():
        raise ValueError(f'{name}: degradation labels differ at {actual.index[changed].tolist()}')
    print(name,len(actual),'OK',flush=True)
    return actual

if __name__=='__main__':
    for name in sys.argv[1:] or data.HOLD:
        verify(name)
