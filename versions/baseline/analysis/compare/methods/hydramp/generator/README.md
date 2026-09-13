# HydrAMP generator

Runs the authors' positive-mode unconstrained de novo algorithm with 64
Gumbel-Softmax attempts per latent point. The native final set requires both
the bundled AMP and low-MIC classifier probabilities to be at least 0.8.

The frozen legacy model is run in the separate `hydramp_compare` environment;
the project's common MIC/HC50 predictors are applied only after generation.
