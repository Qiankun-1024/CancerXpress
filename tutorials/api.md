# API Guide

Construct the main entry point using a local model bundle:

```python
import cancerxpress as cx

model = cx.CancerXpress(resource_dir="/your/data/cancerxpress/models_v1")
```

Bulk model inputs are samples-by-genes TPM DataFrames with unique
sample IDs. Use `gene_id_type="ensembl"` or `"symbol"` as appropriate.

Input validation is automatic: invalid TPM values, duplicate/missing labels,
or unmatched clinical sample IDs raise `ValueError`. Clinical rows are reordered
by sample ID internally. Version 1.3 retains the 1.2 API;
users of 1.1 must follow the [migration guide](installation.md#naming-migration).

## Functional clusters

Use `scores = model.predict_functional_axes(expr)` followed by
`cx.assign_functional_clusters(scores)` for per-sample FC1–FC5 assignments and
cosine similarities to the fixed reference centers. Do not re-standardize
predictions within your cohort. For manuscript labels use
`model.predict_functional_axes(expr, manuscript_names=True)`. The default
output still uses the stable identifiers. The five functional clusters are
distinct from the 32 expression clusters and the 14 functional risk states.

## TCGA percentile reference

```python
scores = model.predict_functional_axes(expr)
pan = cx.tcga_axis_percentiles(scores)
matched = cx.tcga_axis_percentiles(scores, clinical["cancer_type"])
print(matched.xs("proliferation", level="axis"))
```

Provide one disease code for all rows or a sample-indexed Series. Missing or
unsupported codes raise an error. Omit the argument for pan-cancer positions
alone. The result has one row per sample and axis with the original score,
reference sizes and approximate percentiles (0–100).

The reference uses the 9,624 TCGA samples from the Fig. S5 evaluation cohort,
one per patient, re-scored with frozen v1.0.0 resources. It is not the entire
CancerXpress-51K collection, an independent cohort, the WGCNA targets or the out-of-fold scores.
Each patient has equal weight. COAD and READ have separate references; CRC
uses their pooled distribution. LAML is treated as AML. Interpolation is
linear between empirical quantiles spaced five percentile points apart,
clipped at the observed minimum and maximum. Tail positions are approximate.
Use only the original bulk predictor scale, not cohort-standardized values,
adapted embeddings, Shapley values or UCell scores.

## Exploratory risk-state projection

```python
projection = model.project_functional_risk_states(expr, clinical)
print(projection[["projected_state", "state_label", "distance", "distance_gap"]])
```

This computes all 256 coalitions with the packaged run1 model, keeping
clinical inputs fixed and using cancer-specific mean predicted axes from the
TCGA reference. Here CRC is not a valid model input: use COAD or READ as
recorded. The result includes the baseline, predicted log risk, eight
`shapley_*` columns, total absolute contribution and completeness residual.

To compare an **existing** samples-by-axes table of signed log-risk
contributions, use `cx.project_functional_risk_states(axis_shapley=contributions)`.
Supply one column per axis using manuscript labels or API identifiers. Never pass expression or axis
scores. Divide by the sum of absolute contributions and find the nearest of
14 fixed centers by Euclidean distance. Totals below 1e-12 remain unassigned.
The distance gap is second-nearest minus nearest distance; small gaps indicate
similar proximity, not a calibrated confidence measure.

The original centers came from a separately trained, cancer-weighted
out-of-fold model using fold-specific baselines. Reassigning its own reference
profiles checks the implementation, not generalization to new tumors. A
projection does not establish a molecular subtype, an MRP or clinical risk.

## Single-cell and spatial UCell scores

```python
genes = cx.get_axis_signatures(manuscript_names=True)
result = cx.score_axis_signatures(counts, manuscript_names=True)
print(result.coverage)
positive = result.signed["Proliferation", "Pos"]
negative = result.signed["Proliferation", "Neg"]
```

Use a cells/bins-by-genes DataFrame or pass a SciPy sparse matrix or NumPy
array with `gene_names=` and optionally `sample_ids=`. Pass gene symbols and
the full count matrix, not just variable genes or signature genes. Duplicate
symbols are summed before ranking. For very large atlases, pass row slices
separately; `batch_size` controls ranking blocks, not the full input copy.

The 16 full signatures use 797 gene memberships. Pos/Neg denotes the
Scissor association, not up/down expression. Within each row, all detected
genes receive descending average ranks, including genes outside the signature.
Each component sums max(1500 − rank, 0) over detected members and divides
by 1500m − m(m+1)/2, with m measured members, including undetected ones.
The signed score is `up - down` separately for each direction. Empty rows
are missing. A signature needs both components and at least five measured
members total. Inspect missing genes and `strict` (at least five per
component); non-strict scores are exploratory. Unevaluable signatures are
missing; if none is evaluable, an error is raised.

These scores do not predict bulk axes or run Scissor. High-score calls
require a suitable reference distribution; the paper calibrated single-cell
and spatial thresholds separately. No thresholds are transferred by default.

## Functional-Axis Names

Use the manuscript label, its snake-case form or the stable identifier for
`axis_name`. The default output columns and on-disk identifiers are unchanged.
For example, `Immune response`, `immune_response` and `immune_inflammation`
select the same axis. Color codes are not public names.

The original 1.3.0 names `axis_percentiles`, `project_risk_states`,
`get_signatures` and `score_signatures` remain aliases of
`tcga_axis_percentiles`, `project_functional_risk_states`,
`get_axis_signatures` and `score_axis_signatures`, respectively.

| Identifier | Display name |
| --- | --- |
| `repair_proteostasis` | Homeostasis |
| `immune_inflammation` | Immune response |
| `hypoxia_myogenesis` | Hypoxia |
| `inflammatory_stress` | Stress response |
| `stromal_remodeling` | Stromal remodeling |
| `developmental_regulation` | Development |
| `proliferation` | Proliferation |
| `metabolism_detoxification` | Metabolism |

The order is unchanged from the frozen model. Access display labels with
`cx.FUNCTIONAL_AXIS_LABELS["developmental_regulation"]["en"]` or `["zh"]`.
These labels describe existing functional axes, not newly trained outputs.

## Prediction and Batch Correction

| Method | Additional inputs | Output |
| --- | --- | --- |
| `harmonize_expression(expr)` | Gene ID type | Matrix aligned to model genes |
| `batch_correct(expr)` | Optional batch size | Latent means and corrected expression |
| `predict_functional_axes(expr)` | Optional batch size | Eight functional-axis scores |
| `predict_survival_risk(expr, clinical)` | Age, sex, race, stage, cancer type | Model risk score |
| `run_all(expr, clinical)` | Same clinical table | Result object containing all four output tables |

The survival risk score is not an absolute survival probability. Cancer type
is an observed input label, not a classification output.

## Attribution

| Method | Question |
| --- | --- |
| `attribute_functional_axis(expr, axis_name)` | Which genes contribute to this functional-axis prediction? |
| `attribute_survival_risk(expr, clinical)` | Which genes contribute to overall predicted risk? |
| `attribute_axis_risk(expr, clinical, axis_name, reference_tpm)` | How is one axis's risk contribution allocated to genes? |

These interfaces currently take one query sample at a time. Hierarchical
attribution requires reference TPM and returns `axis_shapley`,
`gene_to_axis_ig`, `gene_risk_contribution`, and `diagnostics`. Inspect QC before
interpreting the allocation. Attribution sign is not expression activation or
inhibition, and attribution does not establish causality.

## Reference Search

- `encode_features(expr)` returns functional-axis-model encoder features and functional-axis scores.
- `build_reference(expr, metadata)` constructs a `ReferenceAtlas`.
- `query(expr, reference, space="latent")` retrieves similar reference samples.
- Set `space="functional_axes"` to query functional-axis space instead.
- Set `same_cancer=True` only when valid matching cancer-type labels are supplied.

The functional-axis-model encoder and the batch-correction generator have distinct latent
representations. Do not combine them just because their dimensions agree.

`ReferenceAtlas.save()` / `.load()` persist the small feature atlas.
`SampleDatabase.from_directory()` / `.fetch()` read selected samples from
a separately built indexed database. They cannot read the CancerXpress-51K
matrix shards. Read those as TSV with Zstandard support, using the matrix
index to select CX profiles. Extract the atlas ZIP for reference queries.

## Target-Cohort Adaptation

`adapt(expr, metadata, reference, biological_labels=None)` fits a target-only
latent adapter within shared biological strata. Cancer type is always included;
additional biological labels are optional. Supply patient IDs to prevent
repeated measurements from leaking across splits.

The result provides `adapter`, `history`, `splits`, and `metrics`.
Use `result.save()` and `LatentAdapter.load_adapter()` to persist the adapter.

Pass the adapter explicitly to `encode_features()` or `query()`. It is not
automatically applied to risk prediction or attribution. The interface does
not provide training from scratch.

See the [Quickstart](01_quickstart.md) for executable examples and interpretation
limits.
