# STCH-AMP

STCH-AMP is a framework for antimicrobial peptide generation. This guide covers environment setup and how to run the pipeline.

## Requirements

- Linux x86_64 with Bash and Conda.
- An NVIDIA GPU with a driver compatible with CUDA 12.8.
- Two separate Conda environments under the same installation (`<conda-root>/envs/`):

| Environment | Python | Purpose | Main packages |
| --- | --- | --- | --- |
| `iter` | 3.11 | Training and iterative generation | TensorFlow, Keras, NumPy, pandas, SciPy, scikit-learn |
| `mic_hc50` | 3.10 | ProtT5 and external predictor support | PyTorch, Transformers, SentencePiece, TensorFlow CPU, scikit-learn |

Package versions and CUDA libraries are pinned in [requirement.txt](requirement.txt). Python-version conditions select the dependencies for each environment. The NVIDIA driver must be installed separately.

## Installation

Run all commands from the repository root.

```bash
conda create -n iter python=3.11 pip -y
conda activate iter
python -m pip install -r requirement.txt

conda create -n mic_hc50 python=3.10 pip -y
conda activate mic_hc50
python -m pip install -r requirement.txt
```

Keep the environment names and Python versions as shown. The pipeline uses these names to locate its Python interpreters; other Python versions do not select the complete dependency set.

## Data and model files

Prepare the following resources before starting a default run. Paths are relative to the repository root.

| Path | Required contents |
| --- | --- |
| `data/pretraining/uniref-cropped.csv` | Pretraining sequences with a `sequence` column. |
| `data/property_predictor/esampmic/data/` | Nine CSV files named `{EC,SA,PA}_X_{train,val,test}_40.csv`. |
| `data/property_predictor/hemopi2/` | `cross_val_dataset.csv` and `independent_dataset.csv`. |
| `external/esampmic/prot_t5_xl_half_uniref50_enc/` | ProtT5 encoder weights (`pytorch_model.bin`), model configuration, and tokenizer files. |

Data and model weights are excluded from Git. Sources and recorded versions are listed in [external/SOURCES.md](external/SOURCES.md).

Check the resource and interpreter paths in [stch_amp/configs/](stch_amp/configs/) before running. The default run prepares MIC/HC50 labels and downloads the pinned DBAASP reference to `data/dbaasp.json` when needed. Network access is required for that download.

## Environment variables

Activate `iter` before running the pipeline. No API keys or `.env` file are required.

| Variable | Setting |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | GPU indices to use. Defaults to `0,1`; set to `0` to use one GPU. |
| `CONDA_EXE` | Absolute path to the Conda executable, normally set by Conda activation. Set it explicitly if your shell does not provide it. |

```bash
conda activate iter
export CUDA_VISIBLE_DEVICES=0,1
# If needed, replace this example with your Conda executable path:
# export CONDA_EXE=/path/to/miniconda3/bin/conda
```

`run.sh` sets `AMP_OUTPUT_ROOT`, the CUDA library search path (`LD_LIBRARY_PATH`), and reproducibility variables automatically. Use `--seed` to select the random seed.

## Running

Check required inputs and preview the commands without starting training:

```bash
bash stch_amp/run.sh --experiment experiment_01 --dry-run
```

Train the predictors and generator, then run iterative generation:

```bash
bash stch_amp/run.sh --experiment experiment_01
```

Use a new experiment name for each fresh run. Names follow `experiment_NN`; omit `--experiment` to assign the next number automatically. The default seed is `1688`; override it with `--seed INTEGER`.

Resume an interrupted run from its saved iteration state:

```bash
bash stch_amp/run.sh --experiment experiment_01 --resume
```

To reuse a previously trained predictor bundle for a new run:

```bash
bash stch_amp/run.sh --experiment experiment_02 \
  --predictor-run /path/to/predictor_bundle
```

The bundle must already exist; it is not included in the repository. Generator training still runs when predictors are reused.

Default settings are stored in [stch_amp/configs/](stch_amp/configs/). Use `--generation-config PATH` to supply a different generation configuration, or `bash stch_amp/run.sh --help` to view available options.

## Outputs

Results are saved under `outputs/<experiment_name>/`. Generated sequences are written to `generation/final_candidates.csv` and `generation/final_candidates.fasta` within that directory.
