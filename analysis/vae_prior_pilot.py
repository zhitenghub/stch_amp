"""Paired, zero-iteration test of a short-AMP VAE prior.

This is a diagnostic only. It does not alter the production VAE or use
esAMPMIC/HemoPI2 predictions for training or selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from stch_amp.gen_iter import generate_fixed_vae_samples
from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
from stch_amp.sequence.fasta_utils import encode_sequences, is_standard_sequence, read_fasta
from stch_amp.train import exact_sequence_group_split, pretraining_stopping_callbacks


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/property_predictor/reference_amp"
SPLIT = ROOT / "data/property_predictor/splits_esampmic/mic_official_split.csv"
HEMOPI_TEST = ROOT / "data/property_predictor/hemopi2/independent_dataset.csv"
COMPARISON_CONFIG = ROOT / "analysis/compare/results/mic_hc50/analysis/config.json"


def _csv_sequences(path: Path, column: str) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or ()):
            raise ValueError(f"Missing {column!r} column in {path}.")
        return {row[column].strip().upper() for row in reader}


def _training_sequences() -> tuple[list[str], dict[str, int]]:
    """Exclude exact benchmark overlaps and close held-out homologues."""
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    sources = (REFERENCE / "apd2024_natural.fasta", REFERENCE / "dramp3_natural.fasta")
    source_sequences = {
        sequence
        for path in sources
        for sequence in read_fasta(path)
        if 15 <= len(sequence) <= 30 and is_standard_sequence(sequence)
    }
    with SPLIT.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"Sequence", "Role"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid official split manifest: {SPLIT}")
        split_rows = list(reader)
    all_mic = {row["Sequence"].strip().upper() for row in split_rows}
    mic_holdout = {
        row["Sequence"].strip().upper()
        for row in split_rows
        if row["Role"] in {"validation", "test"}
    }
    hc50_holdout = _csv_sequences(HEMOPI_TEST, "SEQUENCE")
    config = json.loads(COMPARISON_CONFIG.read_text(encoding="utf-8"))
    comparator_sequences: set[str] = set()
    for baseline in config["baselines"]:
        if baseline.get("show_in_figures") is False:
            continue
        path = ROOT / baseline["path"]
        comparator_sequences.update(_csv_sequences(path, "sequence"))
    exact_blocked = all_mic | hc50_holdout | comparator_sequences
    exact_clean = source_sequences - exact_blocked
    holdout = tuple(sorted(mic_holdout | hc50_holdout))
    clean = [
        sequence
        for sequence in sorted(exact_clean)
        if process.extractOne(
            sequence,
            holdout,
            scorer=Levenshtein.normalized_similarity,
            score_cutoff=0.80,
        ) is None
    ]
    if len(clean) < 1000:
        raise ValueError("Fewer than 1,000 eligible AMP sequences remain.")
    return clean, {
        "raw_unique_15_to_30": len(source_sequences),
        "excluded_exact": len(source_sequences) - len(exact_clean),
        "excluded_close_to_heldout": len(exact_clean) - len(clean),
        "training_pool": len(clean),
    }


def _save_samples(path: Path, sequences: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_index", "sequence", "length", "in_target_length"))
        for index, sequence in enumerate(sequences):
            writer.writerow((index, sequence, len(sequence), 15 <= len(sequence) <= 30))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-vae", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--sample-count", type=int, default=1000)
    args = parser.parse_args()
    if args.epochs < 1 or args.sample_count < 1:
        raise ValueError("epochs and sample-count must be positive.")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite pilot output: {output}")
    source = args.source_vae.resolve()
    for name in ("encoder.keras", "decoder.keras", "vae_metadata.json"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    import tensorflow as tf
    from tensorflow import keras

    from stch_amp.vae.seq_vae import SequenceVAE, load_decoder, load_encoder

    configure_visible_gpus(tf)
    set_global_determinism(271, tf)
    sequences, data_counts = _training_sequences()
    train, validation = exact_sequence_group_split(
        sequences, validation_fraction=0.1, seed=271,
    )
    metadata = json.loads((source / "vae_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("max_length") != 40 or metadata.get("latent_dim") != 64:
        raise ValueError("This pilot requires the existing 40-aa, 64-latent VAE.")
    output.mkdir(parents=True, exist_ok=True)
    encoder = load_encoder(str(source / "encoder.keras"))
    decoder = load_decoder(str(source / "decoder.keras"))
    original = generate_fixed_vae_samples(
        source / "decoder.keras", latent_dim=64, sample_count=args.sample_count,
        max_length=40, temperature=0.85, seed=2029, loaded_decoder=decoder,
    )
    _save_samples(output / "uniref_prior_samples.csv", original)

    vae = SequenceVAE(encoder, decoder, beta=float(metadata["beta"]))
    vae.compile(optimizer=keras.optimizers.Adam(1e-5))
    history = vae.fit(
        encode_sequences(train, max_length=40),
        validation_data=encode_sequences(validation, max_length=40),
        epochs=args.epochs,
        batch_size=256,
        shuffle=True,
        callbacks=pretraining_stopping_callbacks(
            minimum_epochs=0, epochs=args.epochs, patience=2, min_delta=1e-4,
        ),
        verbose=2,
    )
    encoder.save(output / "encoder.keras")
    decoder.save(output / "decoder.keras")
    tuned = generate_fixed_vae_samples(
        output / "decoder.keras", latent_dim=64, sample_count=args.sample_count,
        max_length=40, temperature=0.85, seed=2029, loaded_decoder=decoder,
    )
    _save_samples(output / "amp_prior_samples.csv", tuned)
    source_digest = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("encoder.keras", "decoder.keras", "vae_metadata.json")
    }
    report = {
        "purpose": "paired zero-iteration prior diagnostic; not a final generation result",
        "source_vae": str(source),
        "source_sha256": source_digest,
        "data_counts": data_counts,
        "training_count": len(train),
        "validation_count": len(validation),
        "seed_training": 271,
        "seed_sampling": 2029,
        "epochs_completed": len(history.history["loss"]),
        "training_loss": [float(value) for value in history.history["loss"]],
        "validation_loss": [float(value) for value in history.history["val_loss"]],
        "sample_count_per_arm": args.sample_count,
        "source_reference_is_used_in_figures": True,
        "samples_unique_15_to_30": {
            "uniref": len({s for s in original if 15 <= len(s) <= 30}),
            "amp": len({s for s in tuned if 15 <= len(s) <= 30}),
        },
    }
    (output / "pilot_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
