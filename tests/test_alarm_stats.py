"""Проверка усреднения по наборам данных."""
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import alarm_stats as stats


class AlarmStatsTest(unittest.TestCase):
    def test_inclusive_threshold_and_na(self):
        drop = np.array([-.02,.03,.07,.029,np.nan])
        bits = np.array([[0,1],[1,1],[0,1],[1,1],[0,0]])
        out = stats.counts(drop,bits,.03)
        np.testing.assert_array_equal(out, [[4,1,1,1,1,1],[4,1,2,2,0,0]])
        np.testing.assert_allclose(stats.rates(out),[[.5,.5,.5,.5,.5],[1.,1.,.5,.5,.5]])

    def test_macro_rates_and_denominators(self):
        table = np.array([[10,0,1,0,9,0], [100,1,0,10,0,90],
                          [5,0,0,0,5,0], [4,0,4,0,0,0], [0,5,0,0,0,0]])
        r = stats.rates(table)
        summary = stats.report(table,r)
        self.assertEqual([summary['n_'+s] for s in stats.RATES],[3,2,2,4,3])
        self.assertEqual([summary[s] for s in stats.COUNTS],[119,6,5,10,14,90])
        np.testing.assert_allclose([summary[s] for s in stats.RATES],[1/3,.5,.5,.75,2/3])
        self.assertEqual(stats.report(table[4:],r[4:])['recall'],'')
        self.assertEqual(stats.compare(r[4:],r[4:],True)['goal'],0)

    def test_criteria_and_pairwise_exclusions(self):
        fixed = np.tile([.5,.9,.7,.75,.6],(10,1))
        better = np.tile([.4,.88,.74,.77,.63],(10,1))
        fixed[0,-1] = better[1,-1] = np.nan
        contrast = stats.compare(better,fixed,True)
        self.assertEqual(contrast['n_precision'],8)
        self.assertEqual((contrast['hypothesis'],contrast['goal']),(1,1))
        self.assertAlmostEqual(contrast['fpr_hi'],-.1)
        self.assertEqual(stats.compare(better[:-1],fixed[:-1],True)['hypothesis'],0)
        self.assertEqual(stats.compare(better,fixed)['goal'],'')
        better[:,0:3] = [.49,.87,.69]
        self.assertEqual(stats.compare(better,fixed,True)['hypothesis'],1)
        self.assertEqual(stats.compare(better,fixed,True)['goal'],0)
        better[:,0:3] = [.2,.8,.8]
        self.assertEqual(stats.compare(better,fixed,True)['hypothesis'],0)
        self.assertEqual(stats.compare(fixed,fixed,True)['hypothesis'],0)

    def test_paired_resampling_by_source(self):
        values = np.array([[.2,.7,.75,.8,.9],[.1,.9,.9,.9,.7]])
        control = np.array([[.5,.6,.55,.5,.7],[.2,.6,.7,.75,.7]])
        a = stats.compare(values,control)
        self.assertAlmostEqual(a['fpr_lo'],-.3)
        self.assertAlmostEqual(a['fpr_hi'],-.1)
        self.assertAlmostEqual(a['delta_fpr'],-.2)
        self.assertAlmostEqual(a['ba_hi'],.2)
        self.assertAlmostEqual(a['ba_lo'],.2)

    def test_reject_incomplete_or_corrupt_windows(self):
        scenarios = ['uniform'] + [s+str(k) for s in ('domain','leading','uncertain') for k in (2,4,8)]
        header = 'uid,model,split,scenario,rep,drop,alarm\n'
        row = '1,tree,0,uniform,0,.03,10\n'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'windows.csv.gz'
            for payload, reason in [(row,'incomplete'),(row*2,'duplicate'),
                                    (row.replace('.03','nan'),'outside'),
                                    (row.replace(',10',',11a'),'invalid alarm')]:
                path.write_bytes(gzip.compress((header+payload).encode()))
                with self.assertRaisesRegex(ValueError,reason):
                    stats.read_cells(path,('fixed','adaptive'),scenarios)


if __name__ == '__main__':
    unittest.main()
