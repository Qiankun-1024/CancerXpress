# CancerXpress

CancerXpress v1.0 compares functional states across cancers. The pretrained
model was developed using **CancerXpress-51K**, a reference collection of
51,052 bulk RNA-seq profiles. The Python package is independently versioned.
It supports functional-axis prediction, functional clustering, prognostic risk
attribution and scoring of axis-associated single-cell and spatial signatures.

Start with [Installation and Compatibility](installation.md), then follow the
[Quickstart](01_quickstart.md). The [API Guide](api.md) explains which interface
to use and how to interpret its outputs.

## Inputs and Outputs

The main input is a samples-by-genes TPM matrix. Risk prediction also requires
sample-matched clinical covariates. Models and reference data are supplied
separately from the Python package.

- Predict eight functional-axis scores and a model-based risk score.
- Attribute a functional axis or predicted risk to input genes.
- Search a local reference atlas in latent or functional-axis space.
- Adapt a target cohort using biological strata shared with a reference atlas.

This release does not predict cancer type or primary site and does not include
plotting functions. Results are intended for research, not clinical diagnosis.

## Version Notice

**Python package 1.3.1** supports Python 3.8-3.14 and provides verified
model downloads, sample-level FC assignment, TCGA percentiles, exploratory
risk-state projection and single-cell/spatial signature scores.
Install from PyPI or the GitHub project. Users upgrading from 1.1 must update
method and axis names; see the [migration guide](installation.md#naming-migration).

The website displays documentation and examples. It does not run models on
uploaded patient data or provide an online prediction service.
