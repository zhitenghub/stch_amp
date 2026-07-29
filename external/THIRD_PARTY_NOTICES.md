# Third-party notices

## AMPSphere peptide sequences

The data-preparation command downloads the pinned AMPSphere v.2021-03 peptide
FASTA and retains only canonical 11–19 aa sequences. The downloaded archive and
derived large CSV files are excluded from Git.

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
  `external/hemopi2/LICENSE.txt`.
- Provenance: `external/hemopi2/SOURCE_INFO.json`.
- Citation: Rathore et al., *Prediction of hemolytic peptides and their
  hemolytic concentration*, Communications Biology 8, 176 (2025),
  <https://doi.org/10.1038/s42003-025-07615-w>.

The retained input files are:

```text
external/hemopi2/Dataset/cross_val_dataset.csv
external/hemopi2/Dataset/independent_dataset.csv
```
