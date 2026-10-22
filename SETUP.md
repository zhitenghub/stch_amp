# Environment Setup

Requirements: Linux x86_64, Conda, and an NVIDIA GPU with a driver compatible with CUDA 12.8.

Run the following commands from the project root. Keep the two environments separate.

## Training Environment

- Python 3.11
- TensorFlow 2.21 and Keras 3.15

```bash
conda create -n iter python=3.11 pip -y
conda activate iter
python -m pip install -r requirements-iter.txt
```

## ProtT5 and External Evaluation Environment

- Python 3.10
- PyTorch 2.7.1 with CUDA 12.8
- TensorFlow CPU 2.12 and scikit-learn 1.3.1

```bash
conda create -n mic_hc50 python=3.10 pip -y
conda activate mic_hc50
python -m pip install -r requirements-mic_hc50.txt
```

The requirements files pin package versions and CUDA dependencies. Create both environments under the same Conda installation (`<conda-root>/envs/`).

## Before Running

Prepare the required training data under `data/` and pretrained models under `external/`. Check the resource and interpreter paths in the project configuration. If Conda is installed outside `/data/zzt/app/miniconda3`, set `CONDA_EXE` to its `bin/conda` executable.

Activate `iter` and follow [README.md](README.md) to run the pipeline.

New MIC training freezes the original ProtT5 encoder and caches its residue
features. Only the three species-conditioned Transformer heads are trained.
ProtT5 feature extraction and gradient recomputation use the existing
`mic_hc50` worker; external MIC evaluation remains a separate analysis step.

The pipeline prepares MIC labels from esAMPMIC and HC50 labels from HemoPI2.
It downloads and verifies the pinned `data/dbaasp.json` snapshot as a composition
reference for generation; QMAP benchmark splits are not used.

Prepared labels and the MIC split are stored in `data/property_predictor/labels/`.
`data/property_data.json` records MIC/HC50 preparation and the DBAASP reference.
