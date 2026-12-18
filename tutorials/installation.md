# Installation and Compatibility

## CancerXpress 1.3.1

CancerXpress 1.3.1 supports **Python 3.8 through 3.14**. Python 3.11 or
3.12 is recommended for new environments. The package selects runtime
dependencies using Python-version markers:

| Python | TensorFlow | Keras implementation |
| --- | --- | --- |
| 3.8 | 2.13.x | TensorFlow's bundled Keras 2 |
| 3.9-3.13 | 2.20.x | Explicit `tf-keras` 2.20.x |
| 3.14 (standard CPython) | 2.22.x | Explicit `tf-keras` 2.22.x |

Use a modern Linux distribution such as Ubuntu 22.04 or later; CentOS 7's
system glibc is too old for the 3.14 dependency wheels.

```bash
conda create -n cancerxpress python=3.11 -y
conda activate cancerxpress
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: "cancerxpress==1.3.1"
python -m pip check
```

Alternatively, download or clone the GitHub project, run `cd /path/to/CancerXpress`,
then `python -m pip install --only-binary=:all: .`. Use a specific commit for
reproducibility. Version 1.1 supports the same Python versions but retains the
previous API names; it cannot run the renamed examples unchanged.

## Naming Migration

Use `predict_functional_axes(expr)`, `attribute_functional_axis(expr, axis_name="developmental_regulation")`,
and `query(expr, atlas, space="functional_axes")`. Result objects and database
components expose `functional_axes`; output columns use the biological identifiers
listed in the API guide. Existing resource bundles and reference data can be
read unchanged. New atlases are saved in format version 2. The old public method
names are not retained. Version 1.2 therefore requires updating calls written
for 1.1, even though the model parameters and numerical outputs are unchanged.

The `environment.yml` file provides an alternative conda setup. GPU libraries
are not pinned to the old CUDA 11.0 stack. CPU is sufficient for the walkthrough;
GPU setup and validation must match the selected TensorFlow version and platform.
The binary-only option avoids silently compiling large dependencies on older
Linux systems. It does not prevent pip from building the local CancerXpress
package, which contains Python code and small reference tables.

## Why a Compatibility Layer?

The released model bundle uses Keras 2 TensorFlow checkpoints. CancerXpress
imports `tf_keras` explicitly on newer TensorFlow versions rather than changing
`TF_USE_LEGACY_KERAS` globally. This avoids changing another library's Keras
selection in the same process. Do not mix Keras 3 layers with these model objects.

TensorFlow Addons is no longer required. The package supplies the channels-last
group-normalization operation needed by the released models, preserving its
groups, epsilon, gamma/beta variables, and checkpoint attributes.

The implementation follows the
[Keras legacy-package guidance](https://keras.io/keras_3/).
TensorFlow Addons' retirement is documented in its
[maintainer announcement](https://github.com/tensorflow/addons/issues/2807).

## Model Resources

Run `python -c "import cancerxpress as cx; cx.download_models()"`
once to install the verified bundle to the default cache. Alternatively, manually
extract the [matching model bundle](https://doi.org/10.5281/zenodo.23050455) and set:

```bash
export CANCERXPRESS_HOME=/your/data/cancerxpress/models_v1
```

Preserve `assets/`, `models/`, `encoders/`, `gene_annotation/`, `mappings/`, and
`resource_manifest.json`. Do not mix checkpoints and preprocessing assets from
different bundles. No model or patient data is installed with the wheel.

For reference queries, separately supply an atlas containing `atlas.json`,
`features.npz`, and `samples.tsv`. Indexed expression retrieval additionally
requires the reference index and all indexed ZIP shards. This optional
database is not the CancerXpress-51K download. The latter uses independent
Zstandard-compressed TSV files, an atlas ZIP and a tables ZIP that includes
the functional reference summaries. Downloading study data is not required
for prediction on your own samples.

## Reproducing the Original 1.0 Release

PyPI `cancerxpress==1.0.0` and `requirements-release-lock.txt` describe the
historical Python 3.8 / TensorFlow 2.4 environment. Keep it separate from the
environments for versions 1.1 or later. Do not apply that old lock file as constraints when installing
the new runtime.

## Conflicting Historical Constraints

Do not combine the current `requirements.txt` with the historical
`requirements-release-lock.txt`. In particular, this command is not supported:

```bash
# Incorrect: combines two incompatible runtime generations.
python -m pip install -c requirements-release-lock.txt -r requirements.txt
```

The current Python 3.8 runtime requires `numpy>=1.22,<2`, whereas the historical
lock pins `numpy==1.19.5`. The ranges do not overlap. Other dependencies also
differ, so changing only the NumPy pin is not a fix. Do not use `--no-deps`
to bypass this conflict.

Install the current checkout in a fresh environment instead:

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip check
```

Run these commands from the cloned repository. Python 3.11 or 3.12 can replace
Python 3.8 for a new environment. The package metadata selects the appropriate
dependencies. Remove any externally configured `PIP_CONSTRAINT` pointing to the
historical lock as well. Installing `-r requirements.txt` alone installs runtime
dependencies, not the CancerXpress package itself.

## Validation

Local Linux CPU checks for `1.2.0` tested installed wheels outside the
source checkout, not just imports from source:

| Python | Unit tests |
| --- | --- |
| 3.8 | 59 passed |
| 3.9 | 59 passed |
| 3.10 | 59 passed |
| 3.11 | 59 passed |
| 3.12 | 59 passed |
| 3.13 | 59 passed |

On Python 3.12, the migration comparison uses two fixed synthetic TPM profiles
and the released 1.1.0 runtime as its reference. Predictions and attribution
arrays had zero differences for those inputs; this is not a claim of exhaustive
equivalence for all data. The full quickstart, adapter training/save/reload,
reference search, and indexed retrieval were also checked on Python 3.12 using
the unchanged local 51,052-sample reference database. Only a small number of
synthetic queries and retrieved samples were used, not an exhaustive database scan.

Before the naming migration, the 1.1 runtime was additionally compared against
1.0.0 / TensorFlow 2.4 on Python 3.8-3.13 at `rtol=2e-4, atol=2e-5`.

For 1.3.0rc2, 71 tests passed on each Python version from 3.8 through 3.14
on Linux CPU using wheel contents. Re-projecting the 9,579 original
attribution profiles recovered all reference labels. For 512 single cells
and 512 bins per CRC section (P1, P2, P5), all 16 signatures matched stored
up, down and signed scores within absolute tolerance 1e-7. These checks
test implementation agreement, not predictive performance.

For 1.3.0rc1 a separate Linux CPU check on CPython 3.14 with isolated
glibc 2.36, TensorFlow 2.22 and the v1.0.0 resources passed 62 tests.
On two synthetic TPM profiles, axis and risk predictions matched the
1.2.0 wheel on Python 3.13; attribution arrays met the same numerical tolerance.

GPU execution, other operating systems, free-threaded builds and pretraining scripts
have not been validated by these checks.

The GitHub Actions matrix is configured to build and test the installed wheel
on Python 3.8-3.14 using synthetic fixtures. This configuration is not a claim
that a remote CI run or Read the Docs deployment has completed.
Real-model validation additionally
requires the matching resource bundle:

```bash
# Run from outside the source checkout, using the environment with the wheel installed.
python /path/to/CancerXpress/scripts/check_model_compatibility.py \
  --resources /your/data/cancerxpress/models_v1 \
  --output /your/work/runtime_check \
  --baseline /your/work/original_runtime/outputs.npz
```

Generate the baseline using the comparison script from the reference release's
source revision in its matching environment, omitting `--baseline`. The current
script accepts the historical fixture keys. The comparison covers functional-axis values, risk, corrected expression,
both latent representations, axis Shapley values, and gene attribution.
It checks numerical compatibility, not clinical predictive performance.

The compatibility matrix applies to the installed package and its public
inference, attribution, search, and adaptation interfaces. Historical research
scripts under `training/` are not shipped in the wheel and are not covered by
this runtime migration.
