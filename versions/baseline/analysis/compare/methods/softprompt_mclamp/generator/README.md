# SoftPrompt-MCLAMP generator

This adapter reproduces the released pipeline as two explicit stages:

1. generate 30,000 raw candidates with the 200-epoch AMP-GPT soft prompt and
   the authors' published decoding settings;
2. retain unique canonical 10--30 aa peptides, embed them with
   `esm2_t33_650M_UR50D`, rank them with the released MCL-AMP checkpoint, and
   save the top 3,000 as the fixed comparison cohort.

The paper-style top 9 are also retained in `native_top_candidates.csv`; they
are not used as the statistical comparison cohort because the other methods
contribute 3,000 sequences each.

The public ProtGPT2 and ESM-2 weights are downloaded into `compare/assets`.
The project's MIC/HC50 predictors are applied only after native ranking.
