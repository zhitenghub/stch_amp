# Third-party notices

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
