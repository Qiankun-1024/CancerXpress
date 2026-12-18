from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

import cancerxpress as cx


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.scores = pd.DataFrame(np.zeros((2, 8)), index=['a', 'b'],
                                   columns=cx.FUNCTIONAL_AXIS_NAMES)

    def test_manuscript_columns_match_frozen_identifiers(self):
        self.scores['immune_inflammation'] = [-1., 3.]
        paper = self.scores.rename(columns=cx.MANUSCRIPT_AXIS_NAMES).iloc[:, ::-1]
        pd.testing.assert_frame_equal(cx.tcga_axis_percentiles(paper), cx.axis_percentiles(self.scores))
        pd.testing.assert_frame_equal(cx.assign_functional_clusters(paper),
                                      cx.assign_functional_clusters(self.scores))
        pd.testing.assert_frame_equal(cx.project_functional_risk_states(axis_shapley=paper),
                                      cx.project_risk_states(axis_shapley=self.scores))
        with self.assertRaises(ValueError):
            cx.assign_functional_clusters(paper.assign(immune_response=0.))

    def test_reference_groups_align_by_id(self):
        groups = pd.Series({'b': 'READ', 'a': 'COAD'})
        result = cx.axis_percentiles(self.scores.iloc[:, ::-1], groups)
        self.assertEqual(len(result), 16)
        self.assertTrue(result.pan_cancer_n.eq(9624).all())
        self.assertTrue(result.loc['a'].cancer_n.eq(448).all())
        self.assertTrue(result.loc['b'].cancer_n.eq(163).all())
        self.assertTrue(cx.axis_percentiles(self.scores, 'CRC').cancer_n.eq(611).all())
        self.assertTrue(cx.axis_percentiles(self.scores, 'LAML').cancer_n.eq(123).all())

    def test_interpolation_and_limits(self):
        table = pd.read_table(Path(cx.__file__).with_name('tcga_axis_reference.tsv'))
        knots = table[table.cancer_type == 'Pan-cancer'].set_index('axis')
        self.scores.loc['a'] = (knots.p50 + knots.p55) / 2
        self.scores.loc['b'] = 1e6
        result = cx.axis_percentiles(self.scores)
        self.assertNotIn('cancer_percentile', result)
        np.testing.assert_allclose(result.loc['a'].pan_cancer_percentile, 52.5)
        self.assertTrue(result.loc['b'].pan_cancer_percentile.eq(100).all())

    def test_bad_inputs(self):
        for labels in ['not_a_cancer', pd.Series({'b': 'BRCA'}), ['BRCA', 'READ']]:
            with self.assertRaises(ValueError):
                cx.axis_percentiles(self.scores, labels)
        for invalid in [self.scores.iloc[:, 1:], self.scores * np.nan, self.scores.astype(bool)]:
            with self.assertRaises(ValueError):
                cx.project_risk_states(axis_shapley=invalid)

    def test_shapley_projection_preserves_sign_not_magnitude(self):
        self.scores['immune_inflammation'] = [-1., 3.]
        result = cx.project_risk_states(axis_shapley=self.scores)
        self.assertEqual(result.projected_state.tolist(), ['C03', 'C04'])
        larger = cx.project_risk_states(axis_shapley=5 * self.scores.iloc[:, ::-1])
        np.testing.assert_allclose(larger.distance, result.distance)
        self.assertTrue((result.distance_gap > 0).all())
        self.assertTrue(cx.project_risk_states(axis_shapley=self.scores * 0).projected_state.isna().all())


class SignatureTests(unittest.TestCase):
    def setUp(self):
        self.genes = cx.get_signatures()
        self.names = self.genes.gene.unique()

    def test_signature_labels_preserve_direction_and_coverage(self):
        counts = pd.DataFrame([np.arange(len(self.names))], columns=self.names)
        paper = cx.score_axis_signatures(counts, manuscript_names=True)
        legacy = cx.score_signatures(counts)
        self.assertEqual(len(cx.get_axis_signatures(manuscript_names=True)), len(self.genes))
        pd.testing.assert_series_equal(paper.signed['Immune response', 'Pos'],
                                       legacy.signed['immune_inflammation', 'Pos'], check_names=False)
        self.assertEqual(paper.coverage.loc[('Immune response', 'Neg', 'up'), 'measured'], 1)

    def test_full_design_and_weak_components(self):
        scores = cx.score_signatures(pd.DataFrame([np.ones(len(self.names))], columns=self.names))
        self.assertEqual(scores.signed.shape, (1, 16))
        self.assertEqual(len(self.genes), 797)
        self.assertTrue(scores.coverage.evaluable.all())
        self.assertEqual(scores.coverage.strict.sum(), 28)
        self.assertEqual(scores.coverage.loc[('immune_inflammation', 'Neg', 'up'), 'measured'], 1)

    def test_ties_background_and_empty_rows(self):
        selected = self.genes.query("axis == 'proliferation' and direction == 'Pos'")
        gene = selected[selected.component == 'up'].gene.iloc[0]
        frame = pd.DataFrame(0., columns=list(self.names) + ['outside_1', 'outside_2'],
                             index=['cell', 'empty'])
        frame.loc['cell', [gene, 'outside_1', 'outside_2']] = [1., 1., 2.]
        result = cx.score_signatures(frame, batch_size=1)
        expected = (1500 - 2.5) / (30 * 1500 - 30 * 31 / 2)
        self.assertAlmostEqual(result.signed.loc['cell', ('proliferation', 'Pos')], expected)
        self.assertTrue(result.signed.loc['empty'].isna().all())
        self.assertEqual(frame.loc['cell', gene], 1.)

    def test_duplicate_symbols_and_sparse_counts(self):
        matrix = np.random.RandomState(42).poisson(2, size=(3, len(self.names)))
        duplicated = np.column_stack([matrix, matrix[:, 0]])
        raw = sparse.csr_matrix(duplicated)
        matrix[:, 0] *= 2
        expected = cx.score_signatures(matrix, gene_names=self.names)
        actual = cx.score_signatures(raw, gene_names=list(self.names) + [self.names[0]], batch_size=2)
        pd.testing.assert_frame_equal(expected.signed, actual.signed)
        np.testing.assert_array_equal(raw.toarray(), duplicated)

    def test_rank_cutoff_and_missing_genes(self):
        names = list(self.names) + ['outside_%d' % number for number in range(1500)]
        values = np.array([1.] * len(self.names) + [2.] * 1500)
        result = cx.score_signatures(values[None, :], gene_names=names)
        self.assertTrue((result.up == 0).all().all())
        gene = self.genes.query("axis == 'immune_inflammation' and direction == 'Neg' and component == 'up'").gene.iloc[0]
        partial = cx.score_signatures(pd.DataFrame([values], columns=names).drop(columns=gene))
        self.assertTrue(partial.signed['immune_inflammation', 'Neg'].isna().all())

    def test_invalid_matrices(self):
        for counts in [np.array([[-1.]]), np.array([[np.nan]]), np.array([[1.]])]:
            with self.assertRaises(ValueError):
                cx.score_signatures(counts, gene_names=['not_found'])
        with self.assertRaises(ValueError):
            cx.score_signatures(np.ones((1, len(self.names))))
