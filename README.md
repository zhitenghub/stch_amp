![STCH-AMP workflow overview](external/toc.jpg)

# STCH-AMP

STCH-AMP is a closed-loop framework that alternates between local latent optimization and global model updates.

## Installation

 `iter` runs TensorFlow training and generation. 
 `mic_hc50` runs the PyTorch ProtT5 worker. [requirement.txt](requirement.txt) selects pinned packages by Python version.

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

See [external/SOURCES.md](external/SOURCES.md) for the required data and model files.

## Running

Activate `iter` from the repository root. Preview the run with `--dry-run` before starting training.

```bash
conda activate iter
bash stch_amp/run.sh --experiment experiment_01 --dry-run
```

Start training:

```bash
bash stch_amp/run.sh --experiment experiment_01
```

Resume an interrupted run from its saved iteration state:

```bash
bash stch_amp/run.sh --experiment experiment_01 --resume
```

## Outputs

Results are saved under `outputs/<experiment_name>/`.
