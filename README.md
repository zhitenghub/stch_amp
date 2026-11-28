# STCH-AMP

STCH-AMP is a multi-objective framework for antimicrobial peptide generation.

## Installation

Use Linux x86_64 with Bash, Conda, and an NVIDIA GPU with a driver compatible with CUDA 12.8. Create both named environments under the same Conda installation (`<conda-root>/envs/`). `iter` runs TensorFlow training and generation. `mic_hc50` runs the PyTorch ProtT5 worker. [requirement.txt](requirement.txt) selects pinned packages by Python version.

Run all commands from the repository root.

```bash
conda create -n iter python=3.11 pip -y
conda activate iter
python -m pip install -r requirement.txt

conda create -n mic_hc50 python=3.10 pip -y
conda activate mic_hc50
python -m pip install -r requirement.txt
```

## Data and model files

Prepare the following resources before starting a default run. Paths are relative to the repository root.

| Path | Required contents |
| --- | --- |
| `data/pretraining/uniref-cropped.csv` | Pretraining sequences with a `sequence` column. |
| `data/property_predictor/esampmic/data/` | Nine CSV files named `{EC,SA,PA}_X_{train,val,test}_40.csv`. |
| `data/property_predictor/hemopi2/` | `cross_val_dataset.csv` and `independent_dataset.csv`. |
| `external/esampmic/prot_t5_xl_half_uniref50_enc/` | ProtT5 encoder weights (`pytorch_model.bin`), model configuration, and tokenizer files. |

The pipeline prepares MIC/HC50 labels and downloads the pinned DBAASP reference to `data/dbaasp.json` as needed. Source versions are listed in [external/SOURCES.md](external/SOURCES.md).

## Running

Activate `iter` from the repository root. `CUDA_VISIBLE_DEVICES` defaults to `0,1`. Set it to `0` to use a single GPU. Conda is located through `CONDA_EXE` or `PATH`. Preview the run with `--dry-run` before starting training.

```bash
conda activate iter
bash stch_amp/run.sh --experiment experiment_01 --dry-run
```

Start training after checking the preview.

```bash
bash stch_amp/run.sh --experiment experiment_01
```

Use a fresh `experiment_NN` name or omit `--experiment` to select the next number. The default seed is `1688`. Use `--seed INTEGER` to change it, `--generation-config PATH` to override the [generation configuration](stch_amp/configs/iterative_generation.json), or `--help` to see all options.

Resume an interrupted run from its saved iteration state:

```bash
bash stch_amp/run.sh --experiment experiment_01 --resume
```

To reuse a previously trained predictor bundle for a new run:

```bash
bash stch_amp/run.sh --experiment experiment_02 \
  --predictor-run /path/to/predictor_bundle
```

Predictor reuse still trains a fresh generator.

## Outputs

Results are saved under `outputs/<experiment_name>/`. Generated sequences are written to `generation/final_candidates.csv` and `generation/final_candidates.fasta` within that directory.
