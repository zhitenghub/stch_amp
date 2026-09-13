# Random peptide baseline

This baseline samples peptide lengths uniformly from the configured inclusive
range, then samples every residue independently and uniformly from the 20
canonical amino acids. It has no learned model, optimizer, or native filter;
therefore every sampled sequence belongs to its native final set.

The common MIC/HC50 models are applied only after generation and never guide or
filter Random.

