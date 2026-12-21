"""Small synthetic archives exercise schema and label isolation without the network."""
import gzip
import io
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from src.alarm_extra import decode, SPECS


def make_archive(uid, labels, bad_x=False):
    member, _, p = SPECS[uid][3:6]
    sep = {148:' ', 186:';', 464:',', 602:','}[uid]
    header = ''
    if uid == 602:
        header = '@relation example\n@DATA\n% comment\n'
    if uid in (186, 464):
        header = sep.join(['x']*p + ['"quality"' if uid == 186 else 'critical_temp'])+'\n'
    rows = [sep.join([str(i)]*p+[str(t)]) for i,t in enumerate(labels)]
    if bad_x:
        rows[0] = 'nan'+rows[0][1:]
    payload = (header+'\n'.join(rows)+'\n').encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        if uid == 148:
            z.writestr('shuttle.tst', b'not the training set')
            # GNU gzip decodes both compress and gzip streams.
            payload = gzip.compress(payload, mtime=0)
        if uid == 602:
            member = 'DryBeanDataset/'+member
        z.writestr(member, payload)
    return buf.getvalue()


class AlarmExtraTest(unittest.TestCase):
    def setUp(self):
        tiny = {u: (*s[:4], 4, *s[5:]) for u,s in SPECS.items()}
        mock_specs = patch.dict(SPECS, tiny)
        mock_specs.start()
        self.addCleanup(mock_specs.stop)

    def test_only_requested_labels(self):
        for uid, labels in [(148, [4,1,7]), (186, [5,6,3]),
                            (602, ['CALI', "'DERMASON'", 'SEKER']), (464, [1,9,5])]:
            with self.subTest(uid=uid):
                raw = make_archive(uid, labels+['bad'])
                x, y = decode(uid,raw)
                self.assertIsNone(y)
                self.assertEqual(x.shape,(4,SPECS[uid][5]))
                np.testing.assert_array_equal(x[:,0],np.arange(4))
                x2, y2 = decode(uid,raw,[0,1])
                np.testing.assert_array_equal(x,x2)
                np.testing.assert_array_equal(y2,[0,1])
                self.assertEqual(y2.dtype.kind,'i')
                _, y3 = decode(uid,raw,[0,1],[2,1,1,0])
                np.testing.assert_array_equal(y3,[0,1,1,0])
                with self.assertRaises(ValueError):
                    decode(uid,raw,[0,1],[3])

    def test_median_uses_only_train(self):
        # Train median is 5. The test and whole-sample medians are both above 7.5.
        raw = make_archive(464,[1,9,7.5,1000])
        _, labels = decode(464,raw,[0,1],[2,3])
        np.testing.assert_array_equal(labels,[1,1])

    def test_bad_inputs(self):
        raw = make_archive(186,[1,2,3,4])
        for bad in ([-1],[4],[],[.5],[True],[[2]]):
            with self.assertRaises(ValueError):
                decode(186,raw,[0],bad)
        with self.assertRaises(ValueError):
            decode(186,make_archive(186,[1,2,3]))
        with self.assertRaises(ValueError):
            decode(186,make_archive(186,[1,2,3,4],bad_x=True))
