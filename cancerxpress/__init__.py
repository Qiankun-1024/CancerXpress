from .pipeline import CancerXpress, CancerXpressResult
from .axes import FUNCTIONAL_AXIS_NAMES, FUNCTIONAL_AXIS_LABELS, MANUSCRIPT_AXIS_NAMES
from .clusters import assign_functional_clusters, project_risk_states
from .percentiles import axis_percentiles
from .signatures import SignatureScores, get_signatures, score_signatures
from .reference import ReferenceAtlas
from .sample_database import SampleDatabase, RangeNotSupportedError
from .adaptation import LatentAdapter, AdaptationResult, fit_latent_adapter
from .downloads import download_models, verify_resources
from .attribution import AttributionResult, CancerXpressAttributor, IntegratedGradients
from .preprocess import ExpressionPreprocessor, GeneIDConverter, PreprocessAssets
from .resources import ModelPaths, ResourcePaths
from .models import task_model
from .utils import data_normalizer
from .risk_attribution import (
    AxisShapleyResult, GeneAxisIGResult, AxisRiskAttributionResult,
    exact_axis_shapley, gene_axis_integrated_gradients, allocate_axis_risk,
    optimize_axis_baseline,
)

tcga_axis_percentiles = axis_percentiles
project_functional_risk_states = project_risk_states
get_axis_signatures = get_signatures
score_axis_signatures = score_signatures

__all__ = [
    'tcga_axis_percentiles', 'project_functional_risk_states',
    'get_axis_signatures', 'score_axis_signatures',
    'SignatureScores', 'get_signatures', 'score_signatures',
    'axis_percentiles', 'project_risk_states',
    'MANUSCRIPT_AXIS_NAMES', 'assign_functional_clusters',
    'FUNCTIONAL_AXIS_NAMES',
    'FUNCTIONAL_AXIS_LABELS',
    'SampleDatabase', 'RangeNotSupportedError',
    'ReferenceAtlas', 'LatentAdapter', 'AdaptationResult', 'fit_latent_adapter',
    'download_models',
    'verify_resources',
    'AxisShapleyResult',
    'GeneAxisIGResult',
    'AxisRiskAttributionResult',
    'exact_axis_shapley',
    'gene_axis_integrated_gradients',
    'allocate_axis_risk',
    'optimize_axis_baseline',
    'CancerXpress',
    'CancerXpressResult',
    'AttributionResult',
    'CancerXpressAttributor',
    'IntegratedGradients',
    'ExpressionPreprocessor',
    'GeneIDConverter',
    'PreprocessAssets',
    'ModelPaths',
    'ResourcePaths',
    'task_model',
    'data_normalizer',
]
