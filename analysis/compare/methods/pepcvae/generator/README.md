# PepCVAE generator

Runs positive-mode de novo latent sampling with the authors' frozen PepCVAE
checkpoint. The decoder is deterministic after the paper's Softmax ablation,
so one decoding attempt is equivalent to repeating the same latent point 64
times. Every selected model output belongs to the native final set.
