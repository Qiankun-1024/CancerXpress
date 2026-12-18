# Model Resources

Weights and required preprocessing assets are distributed separately from the
Python wheel and source distribution. The published bundle is
[CancerXpress model resources v1.0.0](https://doi.org/10.5281/zenodo.23050455).
The resource version is independent of the Python package version.

CancerXpress-51K v1.0 is the 51,052-profile bulk RNA-seq reference collection
used to develop the CancerXpress pretrained model. Neither this sample-level
collection nor an individual-level search atlas is part of the model bundle.

## Download and use

```python
import cancerxpress as cx
cx.download_models(
    url="https://zenodo.org/records/23050455/files/CancerXpress-models-v1.0.0.tar.gz",
    sha256="0df42970a926c12af4735b379c446d1e8a9e6e054f9034f84568f78d31af546d",
)
model = cx.CancerXpress()
```

CancerXpress 1.3.0 also accepts `cx.download_models()` for this
specific bundle. The default destination is `~/.cache/cancerxpress/resources`, or
`CANCERXPRESS_HOME` when set. A custom download destination can be passed as
`resource_dir`; pass the same directory to `CancerXpress(resource_dir=...)`.
The archive contains the following paths directly (no extra top-level folder):

```text
resource_manifest.json
assets/
encoders/
gene_annotation/
mappings/survival_risk_preprocessing.json
models/pretrained/batch_correction/
models/finetuned/me/
models/finetuned/primary_site/
models/finetuned/cancer_type/
models/finetuned/survival_risk/
```

The legacy `me/` directory contains the axis regressor. Do not rename it.
The legacy primary-site and cancer-type checkpoints are not exposed by the current API.
The survival model consumes predicted functional-axis scores and clinical covariates:
age, sex, race, tumor stage and cancer type. Model order and preprocessing
parameters are frozen in the bundle.

## Maintainer release

For a future bundle, review its version and file selection first. Run
`scripts/prepare_zenodo_release.py --output /path/to/new-release` in the
supported TensorFlow environment. It explicitly selects inference resources,
re-saves checkpoint groups without optimizer state, rewrites
checkpoint paths to relative paths, computes per-file hashes, and creates:

- `CancerXpress-models-v1.0.0.tar.gz`
- `resource_manifest.json`
- `SHA256SUMS.txt`

Upload these three files to one Zenodo record. Review licensing for both model
weights and third-party reference assets before publishing. Do not upload
source training directories, datasets, example patient expression, or logs.
After publication, add the permanent file URL and SHA-256 to this document.
Test a real remote download before announcing public availability.

`verify_resources` checks integrity, not biological validity or publisher
identity. Obtain the archive checksum through the trusted release record.
