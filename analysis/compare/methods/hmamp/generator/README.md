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

The 10,000-candidate config uses `author_random_residue` stopping: choose a
random prime residue and a random stopping residue from the released 26-letter
alphabet for each sequence. The prime is input only and the stopping residue
is retained, matching the released `Generator.generate()` implementation.
The upstream loop permits `maximum_length - 1` output residues (59 for a limit
of 60). Special BOS/EOS/PAD tokens are excluded from this sampling mode.
Training continues to use the existing EOS rule; this is a generation-only
compatibility mode for the locally trained checkpoint, not a complete author
model reproduction. `selection_mode=random` samples the final comparison set
without replacement, independently of native scores. Both stopping and
selection modes, and candidate/final length histograms, are saved in metadata.
