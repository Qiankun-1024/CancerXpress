"""Descriptive TCGA reference positions for frozen bulk-axis predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from .axes import FUNCTIONAL_AXIS_NAMES
from .clusters import _axis_table


REFERENCE_SIGNATURE = 'df0692b286c4a86ef2c6d040e7d01d3f499186e28d4b52d09ed3cf1b2adb41a1'


def _reference_table():
    return pd.read_table(Path(__file__).with_name('tcga_axis_reference.tsv'),
                         index_col=['cancer_type', 'axis'])


def _cancer_labels(cancer_type, index, reference):
    if isinstance(cancer_type, str):
        cancer_type = pd.Series(cancer_type, index=index)
    if not isinstance(cancer_type, pd.Series) or cancer_type.index.has_duplicates:
        raise ValueError('cancer_type must be a string or uniquely sample-indexed Series')
    labels = cancer_type.reindex(index)
    if labels.isna().any():
        raise ValueError('Missing cancer_type for one or more samples')
    labels = labels.astype(str).str.strip().str.upper().replace({'LAML': 'AML'})
    unknown = set(labels) - set(reference.index.get_level_values('cancer_type'))
    if unknown:
        raise ValueError('No TCGA reference for: ' + ', '.join(sorted(unknown)))
    return labels


def axis_percentiles(functional_axes, cancer_type=None):
    """Interpolate TCGA percentile positions (0–100) on a five-percentile grid.

    Pass unchanged predict_functional_axes output. cancer_type is an optional
    disease code or a Series keyed by sample ID. CRC pools COAD and READ.
    """
    scores = _axis_table(functional_axes, 'functional_axes')
    reference = _reference_table()
    levels = np.arange(0, 101, 5)
    knots = reference[['p%d' % level for level in levels]]
    values = scores.to_numpy(dtype=float)
    result = pd.DataFrame(index=pd.MultiIndex.from_product(
        [scores.index, FUNCTIONAL_AXIS_NAMES], names=['sample_id', 'axis']))
    result['score'] = values.ravel()
    result['pan_cancer_n'] = reference.loc['Pan-cancer', 'n'].iloc[0]
    result['pan_cancer_percentile'] = np.column_stack([
        np.interp(values[:, position], knots.loc[('Pan-cancer', axis)].to_numpy(), levels)
        for position, axis in enumerate(FUNCTIONAL_AXIS_NAMES)
    ]).ravel()
    if cancer_type is not None:
        labels = _cancer_labels(cancer_type, scores.index, reference)
        percentiles = np.empty_like(values)
        for label in labels.unique():
            selected = labels.to_numpy() == label
            for position, axis in enumerate(FUNCTIONAL_AXIS_NAMES):
                percentiles[selected, position] = np.interp(
                    values[selected, position], knots.loc[(label, axis)].to_numpy(), levels)
        result['cancer_type'] = np.repeat(labels.to_numpy(), len(FUNCTIONAL_AXIS_NAMES))
        result['cancer_n'] = result.cancer_type.map(reference.n.groupby(level=0).first())
        result['cancer_percentile'] = percentiles.ravel()
    return result
