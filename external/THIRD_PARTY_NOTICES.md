# Third-party notices

This project invokes the following third-party predictors. Their original
license texts and provenance records are retained beside the downloaded
assets. Model predictions are computational screening signals and do not
replace experimental MIC, HC50, toxicity, or solubility measurements.

## HemoPI2

- Purpose: peptide hemolysis classification and HC50/EC50 regression. This
  project uses the HC50 regression output.
- Upstream: <https://github.com/raghavagps/HemoPI2>
- Pinned commit: `2b67a5c85422b25ae847100ebaa81ad586950928`
- Model archive: <https://webs.iiitd.edu.in/raghava/hemopi2/download/Model.zip>
- License: GNU General Public License v3.0; retained at
  `external/hemopi2/LICENSE.txt`.
- Provenance and SHA-256 values: `external/hemopi2/SOURCE_INFO.json`.
- Citation: Rathore et al., *Prediction of hemolytic peptides and their
  hemolytic concentration*, Communications Biology 8, 176 (2025),
  <https://doi.org/10.1038/s42003-025-07615-w>.

The upstream CLI and model assets are unmodified. The local adapter runs each
batch in an isolated temporary working directory because the CLI expects
relative model paths and creates scratch files.

## ToxinPred3

- Purpose: peptide toxin/non-toxin prediction. This project uses it as a hard
  safety filter rather than an NSGA-II objective.
- Upstream: <https://github.com/raghavagps/toxinpred3>
- Pinned release: `v1.0`, commit
  `c1fff5c551f8ffa86a649a2424ad2170f1eb238d`
- License: GNU General Public License v3.0; retained at
  `external/toxinpred3/LICENSE`.
- Provenance and SHA-256 values: `external/toxinpred3/SOURCE_INFO.json`.
- Citation: Rathore et al., *ToxinPred3.0: An improved method for predicting
  the toxicity of peptides*, Computers in Biology and Medicine 179, 108926
  (2024), <https://doi.org/10.1016/j.compbiomed.2024.108926>.

The upstream CLI and model assets are unmodified. The local adapter runs each
batch in an isolated temporary working directory because the CLI uses fixed
scratch filenames.

For iterative hard filtering, use ToxinPred3 `model=1` (the AAC/DPC Extra
Trees model). The upstream `model=2` MERCI hybrid has cohort-dependent batch
parsing: the same peptide can receive a different hybrid score when unrelated
batch members change. It is therefore available for compatibility/final audit,
but is not a stable NSGA-II selection oracle. The adapter also works around the
upstream one-row `numpy.loadtxt` failure by running a disposable second row and
returning only the requested result.

## Peptide Dashboard MahLooL/Sol-RNN

- Purpose: short-peptide solubility prediction.
- Upstream: <https://github.com/ur-whitelab/peptide-dashboard>
- Pinned commit: `b02d011a1ee64887e663730b66fdc2c1e92a0c43`
- License: GNU General Public License v3.0; retained at
  `external/peptide_dashboard/sol-rnn/LICENSE`.

The model, weights, and model card are retained unmodified. The local inference
graph is compatibility-rebuilt because the published Keras 2.8 JSON is not
reliably deserializable with Keras 3.

## Runtime isolation

The main VAE environment does not need to import every predictor's framework.
`HemoPI2Predictor` and `ToxinPred3Predictor` accept a configurable external
Python executable and call the upstream programs through subprocesses. Missing
scripts, models, interpreters, malformed output, or timeouts cause explicit
errors; production prediction never silently falls back to heuristic scores.

The real-model smoke tests on this workspace use two isolated environments,
because the upstream pickles require mutually incompatible scikit-learn
versions:

```text
HemoPI2:   /data/zzt/app/venvs/amp_hemopi2/bin/python
            Python 3.11, numpy 1.26.4, pandas 2.1.4,
            scikit-learn 1.3.1, tqdm 4.67.1

ToxinPred3:/data/zzt/app/venvs/amp_toxinpred3/bin/python
            Python 3.10, numpy 1.23.5, pandas 1.5.3, scipy 1.10.1,
            scikit-learn 1.0.2, joblib 1.2.0
```

They can be recreated without modifying the main `iter` environment:

```bash
python amp_iterative_gen/external/setup_external_predictors.py --create-venvs
```

The equivalent explicit commands are:

```bash
/data/zzt/app/miniconda3/envs/iter/bin/python -m venv \
  /data/zzt/app/venvs/amp_hemopi2
/data/zzt/app/venvs/amp_hemopi2/bin/python -m pip install \
  numpy==1.26.4 pandas==2.1.4 scikit-learn==1.3.1 tqdm==4.67.1

/data/zzt/app/miniconda3/envs/amp/bin/python -m venv \
  /data/zzt/app/venvs/amp_toxinpred3
/data/zzt/app/venvs/amp_toxinpred3/bin/python -m pip install \
  numpy==1.23.5 pandas==1.5.3 scipy==1.10.1 \
  scikit-learn==1.0.2 joblib==1.2.0
```

Run the official-model smoke test with:

```bash
RUN_EXTERNAL_PREDICTOR_SMOKE=1 \
HEMOPI2_PYTHON=/data/zzt/app/venvs/amp_hemopi2/bin/python \
TOXINPRED3_PYTHON=/data/zzt/app/venvs/amp_toxinpred3/bin/python \
/data/zzt/app/miniconda3/envs/iter/bin/python -m pytest -q \
  amp_iterative_gen/validation/test_external_predictors.py
```
