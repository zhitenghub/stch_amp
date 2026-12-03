# Third-party sources

Prepare the pretraining CSV, HemoPI2 and esAMPMIC tables, and ProtT5 encoder
before running `stch_amp/run.sh`. All local paths are relative to the repository
root.

## Cropped UniRef pretraining data

Save the APEXGo VAE training CSV to `data/pretraining/uniref-cropped.csv`.
[Download the CSV](https://drive.google.com/file/d/1WZyR-UZ78jktdO-w2yeKEVT-Bgfe9QRo/view?usp=sharing)

- Reference: Torres et al. (2026), <https://doi.org/10.1038/s42256-026-01237-5>.

## HemoPI2

Save `cross_val_dataset.csv` and `independent_dataset.csv` to
`data/property_predictor/hemopi2/`.
[Download the tables](https://github.com/raghavagps/hemopi2/tree/2b67a5c85422b25ae847100ebaa81ad586950928/Dataset)

The frozen HemoPI2 regression model is used for optional post-generation scoring.

- License: GPL-3.0.
- Reference: Rathore et al. (2025), <https://doi.org/10.1038/s42003-025-07615-w>.

## esAMPMIC / ProtT5

Save the nine CSV files matching `{EC,SA,PA}_X_{train,val,test}_40.csv` to
`data/property_predictor/esampmic/data/`.
[Download the tables](https://github.com/chungcr/esAMPMIC/tree/3ff207b27821282ea0b0f5189a5857f636545bd1/data)

Save `pytorch_model.bin`, `config.json`, `spiece.model`,
`tokenizer_config.json`, and `special_tokens_map.json` to
`external/esampmic/prot_t5_xl_half_uniref50_enc/`.
[Download the ProtT5 files](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc/tree/94a6abc029ae13029317b140b7424e012bf8dfbf)

The upstream esAMPMIC predictor weights are used for optional post-generation
scoring.

- Reference: Chung et al. (2024), <https://doi.org/10.1016/j.isci.2024.110718>.

## QMAP

The default workflow downloads the pinned DBAASP reference to
`data/dbaasp.json` and builds the MIC and HC50 label tables as needed.

- Source: <https://huggingface.co/datasets/anthol42/qmap_benchmark_2025>.
- Revision: `cf5ff24fd963f293ff4bc24e5933b411bec1bf33`.
- Redistribution license: unspecified in the recorded source; download the
  pinned dataset directly. Raw data are excluded from Git.
- Reference: Lavertu et al. (2026), <https://doi.org/10.1038/s41598-026-56004-8>.
