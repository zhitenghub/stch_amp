"""HMAMP training and final-comparison peptide alphabets."""

from __future__ import annotations


# The order matches the authors' released generator and discriminator code.
HMAMP_TRAINING_ALPHABET = "BARNDCQEGHILKMFPSTWYVXZUJO"
CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


__all__ = ["CANONICAL_AMINO_ACIDS", "HMAMP_TRAINING_ALPHABET"]
