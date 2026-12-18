import unittest

import numpy as np
import pandas as pd

import cancerxpress as cx


class FunctionalClusterTests(unittest.TestCase):
    def setUp(self):
        self.axes = pd.DataFrame(np.eye(8), columns=cx.FUNCTIONAL_AXIS_NAMES,
                                 index=list(cx.MANUSCRIPT_AXIS_NAMES.values()))

    def test_transfer_by_axis_name(self):
        result = cx.assign_functional_clusters(self.axes)
        self.assertEqual(result.functional_cluster.tolist(),
                         ['FC3', 'FC4', 'FC5', 'FC4', 'FC4', 'FC5', 'FC3', 'FC2'])
        self.assertAlmostEqual(result.loc['Development', 'cosine_similarity_FC5'],
                               0.5048442970604704)
        np.testing.assert_allclose(np.linalg.norm(result.iloc[:, 1:], axis=0), 1)
        pd.testing.assert_frame_equal(
            result, cx.assign_functional_clusters(2 * self.axes.iloc[:, ::-1]))

    def test_invalid_inputs(self):
        for invalid in (self.axes.iloc[:, 1:], self.axes * 0,
                        self.axes * np.nan, self.axes.astype(bool)):
            with self.assertRaises(ValueError):
                cx.assign_functional_clusters(invalid)
