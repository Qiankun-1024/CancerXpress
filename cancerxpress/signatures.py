"""Directional UCell scores for single-cell and spatial count matrices."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .axes import FUNCTIONAL_AXIS_NAMES, MANUSCRIPT_AXIS_NAMES


@dataclass
class SignatureScores:
    signed: pd.DataFrame
    up: pd.DataFrame
    down: pd.DataFrame
    coverage: pd.DataFrame


def get_signatures(*, manuscript_names=False):
    """Return the complete Fig. S15 gene lists, not the held-out folds."""
    genes = pd.read_table(Path(__file__).with_name('signature_genes.tsv'))
    if manuscript_names:
        genes['axis'] = genes.axis.map(MANUSCRIPT_AXIS_NAMES)
    return genes


def _counts_matrix(counts, gene_names, sample_ids):
    if isinstance(counts, pd.DataFrame):
        if gene_names is not None or sample_ids is not None:
            raise ValueError('DataFrames already supply gene names and sample IDs')
        gene_names, sample_ids = counts.columns, counts.index
        counts = counts.to_numpy()
    if gene_names is None:
        raise ValueError('Pass gene_names for unlabeled count matrices')
    if not sparse.issparse(counts):
        counts = np.asarray(counts)
    if counts.ndim != 2 or not all(counts.shape) or counts.dtype.kind not in 'iuf':
        raise ValueError('Expected a nonempty real numeric observations-by-genes matrix')
    genes = pd.Index(gene_names)
    if len(genes) != counts.shape[1] or not all(isinstance(gene, str) and gene.strip() for gene in genes):
        raise ValueError('Provide a gene symbol for every column')
    rows = pd.RangeIndex(counts.shape[0]) if sample_ids is None else pd.Index(sample_ids)
    if len(rows) != counts.shape[0] or rows.has_duplicates or rows.hasnans:
        raise ValueError('Provide unique, nonmissing IDs for every row')
    matrix = sparse.csr_matrix(counts, dtype=np.float64, copy=True)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError('Counts must be finite and nonnegative')
    if genes.has_duplicates:
        codes, symbols = genes.factorize()
        matrix = sparse.csr_matrix((matrix.data, codes[matrix.indices], matrix.indptr),
                                   shape=(len(rows), len(symbols)))
        genes = symbols
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix, genes, rows


def _signature_design(genes, columns):
    signatures = get_signatures()
    groups = signatures.groupby(['axis', 'direction', 'component']).gene
    membership = np.zeros((len(genes), 2 * len(columns)), dtype=np.float32)
    records = []
    for position, (axis, direction) in enumerate(columns):
        for offset, component in enumerate(('up', 'down')):
            requested = groups.get_group((axis, direction, component))
            indices = genes.get_indexer(requested)
            present = indices >= 0
            membership[indices[present], 2 * position + offset] = 1
            records.append(dict(axis=axis, direction=direction, component=component,
                                requested=len(indices), measured=present.sum(),
                                missing_genes=','.join(requested[~present])))
    coverage = pd.DataFrame(records).set_index(['axis', 'direction', 'component'])
    sizes = membership.sum(axis=0)
    pairs = sizes.reshape(-1, 2)
    valid = (pairs.min(axis=1) > 0) & (pairs.sum(axis=1) >= 5)
    coverage['evaluable'] = np.repeat(valid, 2)
    coverage['strict'] = np.repeat(pairs.min(axis=1) >= 5, 2)
    if not valid.any():
        raise ValueError('No evaluable signatures; use full gene symbols, not Ensembl IDs')
    divisors = sizes * 1500 - sizes * (sizes + 1) / 2
    divisors[~coverage.evaluable.to_numpy()] = np.nan
    return membership, divisors, coverage


def score_signatures(counts, *, gene_names=None, sample_ids=None, batch_size=2048,
                     manuscript_names=False):
    """Score 16 directional signatures, ranking all detected genes in each row.

    Input is cells or bins by gene symbols. Duplicate symbols are summed.
    A signed score requires at least one measured gene per component and five
    total. Empty observations and unevaluable signatures return NaN.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    matrix, genes, rows = _counts_matrix(counts, gene_names, sample_ids)
    columns = pd.MultiIndex.from_product([FUNCTIONAL_AXIS_NAMES, ['Pos', 'Neg']],
                                         names=['axis', 'direction'])
    membership, divisors, coverage = _signature_design(genes, columns)
    scores = np.empty((len(rows), len(divisors)), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        block = matrix[start:stop]
        for lower, upper in zip(block.indptr[:-1], block.indptr[1:]):
            if lower == upper:
                continue
            values = block.data[lower:upper]
            _, inverse, frequencies = np.unique(values, return_inverse=True, return_counts=True)
            midranks = len(values) - frequencies.cumsum() + (frequencies + 1) / 2
            values[:] = np.maximum(1500 - midranks[inverse], 0)
        scores[start:stop] = (block @ membership) / divisors
    scores[np.diff(matrix.indptr) == 0] = np.nan
    up = pd.DataFrame(scores[:, ::2], index=rows, columns=columns)
    down = pd.DataFrame(scores[:, 1::2], index=rows, columns=columns)
    if manuscript_names:
        up = up.rename(columns=MANUSCRIPT_AXIS_NAMES, level='axis')
        down = down.rename(columns=MANUSCRIPT_AXIS_NAMES, level='axis')
        coverage = coverage.rename(index=MANUSCRIPT_AXIS_NAMES, level='axis')
    return SignatureScores(up - down, up, down, coverage)
