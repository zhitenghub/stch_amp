# Third-party sources

The default workflow uses the datasets and ProtT5 encoder listed below.
See the [README](../README.md#data-and-model-files) for their local paths.

## AMPSphere

Peptide sequences for generator training, restricted to canonical peptides
of at most 20 amino acids.

- Source: <https://doi.org/10.5281/zenodo.4606582>, version `2021-03`.
- License: Creative Commons Attribution 4.0.
- Reference: Santos-Júnior et al. (2024), <https://doi.org/10.1016/j.cell.2024.05.013>.

## HemoPI2

The default workflow uses the HC50 training tables. The frozen HemoPI2
regression model is used for optional post-generation scoring.

- Source: <https://github.com/raghavagps/HemoPI2>.
- Commit: `2b67a5c85422b25ae847100ebaa81ad586950928`.
- License: GPL-3.0; retained at `data/property_predictor/hemopi2/LICENSE.txt`.
- Reference: Rathore et al. (2025), <https://doi.org/10.1038/s42003-025-07615-w>.

## esAMPMIC / ProtT5

The default workflow uses the esAMPMIC training tables and the
`Rostlab/prot_t5_xl_half_uniref50-enc` encoder. The upstream esAMPMIC
predictor weights are used for optional post-generation scoring.

- Source: <https://github.com/cbbl-skku-org/AMP-MIC_Prediction>.
- esAMPMIC commit: `3ff207b27821282ea0b0f5189a5857f636545bd1`.
- ProtT5 revision: `94a6abc029ae13029317b140b7424e012bf8dfbf`.
- Reference: Chung et al. (2024), <https://doi.org/10.1016/j.isci.2024.110718>.

## QMAP

Pinned DBAASP sequences (`dbaasp.json`) for composition diversity in generation.

- Source: <https://huggingface.co/datasets/anthol42/qmap_benchmark_2025>.
- Revision: `cf5ff24fd963f293ff4bc24e5933b411bec1bf33`.
- Redistribution license: unspecified in the recorded source; download the
  pinned dataset directly. Raw data are excluded from Git.
- Reference: Lavertu et al. (2026), <https://doi.org/10.1038/s41598-026-56004-8>.
