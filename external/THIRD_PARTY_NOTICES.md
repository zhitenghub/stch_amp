# Third-party notices

## AMPSphere peptide sequences

The data-preparation command downloads the pinned AMPSphere v.2021-03 peptide
FASTA and retains canonical sequences no longer than 20 aa. The downloaded
archive and derived large CSV files are excluded from Git.

- Dataset: <https://doi.org/10.5281/zenodo.4606582>
- File: `AMPSphere_v.2021-03.faa.gz`
- MD5: `bbb91749c8e176b4cb36ccec50c1b791`
- License: Creative Commons Attribution 4.0
- Citation: Santos-Júnior et al., *Discovery of antimicrobial peptides in the
  global microbiome with machine learning*, Cell 187, 3761–3778 (2024),
  <https://doi.org/10.1016/j.cell.2024.05.013>.

## HemoPI2 HC50 data

This project uses the continuous HC50 data distributed with HemoPI2 to train
its own differentiable sequence-property predictor. It does not invoke the
published HemoPI2 prediction model during generation.

- Upstream: <https://github.com/raghavagps/HemoPI2>
- Pinned commit: `2b67a5c85422b25ae847100ebaa81ad586950928`
- License: GNU General Public License v3.0, retained at
  `data/property_predictor/hemopi2/LICENSE.txt`.
- Provenance: `data/property_predictor/hemopi2/SOURCE_INFO.json`.
- Citation: Rathore et al., *Prediction of hemolytic peptides and their
  hemolytic concentration*, Communications Biology 8, 176 (2025),
  <https://doi.org/10.1038/s42003-025-07615-w>.

The retained input files are:

```text
data/property_predictor/hemopi2/cross_val_dataset.csv
data/property_predictor/hemopi2/independent_dataset.csv
```

The post-generation comparison additionally invokes the authors' frozen
HemoPI2 quantitative regression model as a common HC50 scorer for every
method. These scores are not used during candidate selection.

- Scoring source: `external/hemopi2/upstream`
- Pinned commit: `2b67a5c85422b25ae847100ebaa81ad586950928`
- Downloaded `Model.zip` SHA-256:
  `743e1967b2b646075cef17bbf2dbfba3e3ee9ad8ad30464f4369de2c946f483a`
- `HemoPI2_reg.sav` SHA-256:
  `72b8afc63ed7803955aae970ab93627bb710fab17db027bf6110a0237abb6955`

## esAMPMIC external MIC scoring

The post-generation comparison uses the authors' frozen esAMPMIC CNN,
BiLSTM, and multi-branch regressors with the published 0.3/0.4/0.3 ensemble
weights. The three target strains are scored separately. ProtT5 embeddings
are produced with the pinned `Rostlab/prot_t5_xl_half_uniref50-enc` encoder.

- Upstream: <https://github.com/cbbl-skku-org/AMP-MIC_Prediction>
- Pinned esAMPMIC commit:
  `3ff207b27821282ea0b0f5189a5857f636545bd1`
- Pinned ProtT5 revision:
  `94a6abc029ae13029317b140b7424e012bf8dfbf`
- ProtT5 weights SHA-256:
  `7f51ba885541c7dc569d46b796af57cc7a2ba7945107dced4f19d1b5ec091157`
- Citation: Chung et al., *An ensemble deep learning model for predicting
  minimum inhibitory concentrations of antimicrobial peptides against
  pathogenic bacteria*, iScience 27, 110718 (2024),
  <https://doi.org/10.1016/j.isci.2024.110718>.

## QMAP MIC and HC50 benchmark data

The property-data command downloads a fixed QMAP dataset revision and uses
`qmap-benchmark==0.1.1` to construct homology-aware development and test roles.
MIC labels are built only from the fixed QMAP/DBAASP revision. QMAP and HemoPI2
labels are combined only for the HC50 task. For overlapping sequences, HemoPI2
is used in development while a QMAP fixed-test sequence uses its QMAP HC50
label when available; disagreements remain in a separate audit report.

- Dataset: <https://huggingface.co/datasets/anthol42/qmap_benchmark_2025>
- Pinned revision: `cf5ff24fd963f293ff4bc24e5933b411bec1bf33`
- File hashes: `configs/property_data.json`
- Citation: Lavertu et al., *QMAP: a benchmark for standardized evaluation of
  antimicrobial peptide MIC and hemolytic activity regression*, Scientific
  Reports (2026), <https://doi.org/10.1038/s41598-026-56004-8>.

The upstream dataset card does not currently state a redistribution license.
For that reason, raw QMAP files and derived label tables are excluded from Git
and are downloaded directly from the pinned upstream revision by each user.
