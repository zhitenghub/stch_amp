# HMAMP generator

This adapter reproduces the documented HMAMP method in four explicit steps:

1. reconstruct deterministic paper-sized DAMP, DMIC, and DHEMO splits from the
   released archive;
2. pretrain the LSTM prior generator and the two BiGRU target discriminators;
3. refine the generator with the paper's hypervolume-driven policy-gradient
   formulation;
4. generate a fixed comparison cohort, perform nondominated sorting, and save
   knee candidates separately.

Training retains the 26-symbol alphabet used by the released implementation
because one DAMP record contains the ambiguous residue `B`. Final comparison
sequences are restricted to the 20 canonical amino acids so the common
MIC/HC50 evaluator can score every retained candidate.

The archive does not include the authors' final generator or their Prot-BERT
attribute predictors. This is therefore a method reproduction trained from
the released data, not inference from an author checkpoint. That distinction,
all settings, and checkpoint hashes are written to the output metadata.
