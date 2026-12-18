"""Transfer the five reference functional clusters to standardized axis predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .axes import FUNCTIONAL_AXIS_NAMES, MANUSCRIPT_AXIS_NAMES, validate_axis_name
from .validation import validate_frame_labels


def _axis_table(frame, name):
    validate_frame_labels(frame, name)
    frame = frame.rename(columns=validate_axis_name)
    if frame.columns.has_duplicates or set(frame.columns) != set(FUNCTIONAL_AXIS_NAMES):
        raise ValueError(name + ' must have one column for each of the eight functional axes')
    if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
           or pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError(name + ' requires real-valued axis inputs')
    ordered = frame.loc[:, list(FUNCTIONAL_AXIS_NAMES)]
    if not np.isfinite(ordered.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(name + ' requires finite axis inputs')
    return ordered


def assign_functional_clusters(functional_axes):
    """Return the nearest frozen FC and all five cosine similarities per sample.

    Pass predict_functional_axes output without cohort-wise rescaling.
    The centers are normalized means of 31,656 unit directions (Figure S8).
    No patient grouping, outcome information or refitting is used here.
    """
    ordered = _axis_table(functional_axes, 'functional_axes')
    values = ordered.to_numpy(dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-12) or not np.isfinite(norms).all():
        raise ValueError('Cosine assignment requires finite nonzero axis vectors')
    centers = pd.read_csv(Path(__file__).with_name('functional_cluster_centers.tsv'),
                          sep='\t', index_col='functional_cluster', float_precision='round_trip')
    centers = centers.loc[:, [MANUSCRIPT_AXIS_NAMES[name] for name in ordered]]
    similarities = (values / norms) @ centers.to_numpy().T
    result = pd.DataFrame(similarities, index=ordered.index,
                          columns=['cosine_similarity_' + group for group in centers.index])
    result.insert(0, 'functional_cluster', centers.index.take(similarities.argmax(axis=1)))
    return result


def project_risk_states(*, axis_shapley):
    """Compare signed log-risk contributions, never axis scores, to Fig. 5 centers.

    A different model or baseline gives an exploratory projection only.
    Zero-contribution rows have no defined direction and remain unassigned.
    """
    ordered = _axis_table(axis_shapley, 'axis_shapley')
    values = ordered.to_numpy(dtype=float)
    totals = np.abs(values).sum(axis=1)
    if not np.isfinite(totals).all():
        raise ValueError('Nonfinite total absolute contribution')
    shares = values / np.maximum(totals[:, None], 1e-12)
    centers = pd.read_csv(Path(__file__).with_name('risk_state_centers.tsv'),
                          sep='\t', index_col='state_id')
    distances = cdist(shares, centers[ordered.columns].to_numpy(), metric='euclidean')
    nearest = distances.argmin(axis=1)
    best = distances.min(axis=1)
    result = pd.DataFrame({
        'projected_state': centers.index.take(nearest),
        'state_label': centers.state_label.to_numpy()[nearest],
        'distance': best,
        'distance_gap': np.partition(distances, 1, axis=1)[:, 1] - best,
    }, index=ordered.index)
    result.loc[totals < 1e-12, :] = np.nan
    result['total_absolute_shapley'] = totals
    return result
