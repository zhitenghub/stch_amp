"""Legacy-compatible de novo generation for the HydrAMP model family.

This module deliberately uses Python 3.8-compatible syntax because the frozen
HydrAMP checkpoints depend on the TensorFlow/Keras 2.2 generation stack.
TensorFlow and the external ``amp`` package are imported lazily after the CLI
has disabled GPU visibility.
"""

from __future__ import print_function

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import joblib
import numpy as np


CANONICAL_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _sha256(path):
    """Return the SHA-256 digest of one model artifact."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_tree_digest(model_dir):
    """Fingerprint every JSON/NumPy artifact in a serialized HydrAMP model."""

    root = Path(model_dir).resolve()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".npy"}
    )
    if not files:
        raise FileNotFoundError("No serialized model artifacts found: {}".format(root))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def translate_peptide(encoded):
    """Translate padded integer encoding into one canonical peptide string."""

    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    return "".join(alphabet[index - 1] for index in encoded if index != 0)


def select_best_candidates(sequences, amp_scores, mic_scores, attempts):
    """Select the paper's best positive-mode candidate for every latent draw.

    Candidates with native AMP score below 0.8 are masked. Among the remaining
    candidates the highest native low-MIC probability is selected. If every
    attempt is masked, NumPy's masked argmax selects the first attempt, matching
    the authors' published notebook.
    """

    sequence_matrix = np.asarray(sequences).reshape(attempts, -1)
    amp_matrix = np.asarray(amp_scores, dtype=np.float64).reshape(attempts, -1)
    mic_matrix = np.asarray(mic_scores, dtype=np.float64).reshape(attempts, -1)
    masked_mic = np.ma.masked_where(amp_matrix < 0.8, mic_matrix)
    selected_attempt = masked_mic.argmax(axis=0)
    latent_index = np.arange(sequence_matrix.shape[1])
    return (
        sequence_matrix.T[latent_index, selected_attempt],
        amp_matrix.T[latent_index, selected_attempt],
        mic_matrix.T[latent_index, selected_attempt],
    )


def _write_csv(path, rows, columns, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to overwrite existing file: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, payload, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to overwrite existing file: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _load_models(source_root, model_dir, pca_path, softmax):
    source_root = Path(source_root).resolve()
    if not (source_root / "amp").is_dir():
        raise FileNotFoundError("HydrAMP source package not found: {}".format(source_root))
    sys.path.insert(0, str(source_root))

    from amp.config import LATENT_DIM
    from amp.utils.basic_model_serializer import (
        BasicModelSerializer,
        load_master_model_components,
    )

    components = load_master_model_components(
        str(Path(model_dir).resolve()),
        return_master=False,
        softmax=bool(softmax),
    )
    decoder = components[1]

    serializer = BasicModelSerializer()
    amp_classifier = serializer.load_model(
        str(source_root / "models" / "amp_classifier")
    )()
    mic_classifier = serializer.load_model(
        str(source_root / "models" / "mic_classifier")
    )()
    decomposer = joblib.load(str(Path(pca_path).resolve()))
    return decoder, amp_classifier, mic_classifier, decomposer, LATENT_DIM


def _generate_round(
    decoder,
    amp_classifier,
    mic_classifier,
    decomposer,
    latent_dim,
    latent_count,
    attempts,
    prediction_batch_size,
):
    latent = np.random.normal(size=(latent_count, latent_dim))
    latent = decomposer.inverse_transform(latent)
    repeated = np.vstack([latent] * attempts)
    conditions = np.ones((len(repeated), 1), dtype=np.float32)
    conditioned = np.hstack([repeated, conditions, conditions])
    decoded = decoder.predict(
        conditioned,
        batch_size=prediction_batch_size,
        verbose=0,
    )
    if isinstance(decoded, list):
        decoded = decoded[0]
    encoded = np.asarray(decoded).argmax(axis=2)
    sequences = [translate_peptide(row) for row in encoded]
    amp_scores = amp_classifier.predict(
        encoded,
        batch_size=prediction_batch_size,
        verbose=0,
    ).reshape(-1)
    mic_scores = mic_classifier.predict(
        encoded,
        batch_size=prediction_batch_size,
        verbose=0,
    ).reshape(-1)
    return select_best_candidates(sequences, amp_scores, mic_scores, attempts)


def generate_model_outputs(
    method,
    model_kind,
    source_root,
    model_dir,
    pca_path,
    output_dir,
    count,
    seed,
    attempts,
    prediction_batch_size,
    native_filter,
    overwrite,
):
    """Generate one model family's native final sequence set."""

    if count < 1 or attempts < 1 or prediction_batch_size < 1:
        raise ValueError("count, attempts, and prediction_batch_size must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)
    decoder, amp_classifier, mic_classifier, decomposer, latent_dim = _load_models(
        source_root,
        model_dir,
        pca_path,
        softmax=model_kind in {"PepCVAE", "Basic"},
    )

    output_dir = Path(output_dir).resolve()
    trial_rows = []
    accepted_rows = []
    generation_round = 0
    while len(accepted_rows) < count:
        generation_round += 1
        remaining = count - len(accepted_rows)
        # The official implementation samples n_target latent points per round.
        sequences, amp_scores, mic_scores = _generate_round(
            decoder,
            amp_classifier,
            mic_classifier,
            decomposer,
            latent_dim,
            latent_count=count if native_filter else remaining,
            attempts=attempts,
            prediction_batch_size=prediction_batch_size,
        )
        round_rows = []
        for sequence, amp_score, mic_score in zip(
            sequences,
            amp_scores,
            mic_scores,
        ):
            sequence = str(sequence).strip().upper()
            evaluable = bool(sequence and set(sequence) <= CANONICAL_ALPHABET)
            target_met = bool(amp_score >= 0.8 and mic_score >= 0.8)
            selected = bool(evaluable and (target_met if native_filter else True))
            row = {
                "sequence": sequence,
                "native_amp_probability": float(amp_score),
                "native_low_mic_probability": float(mic_score),
                "native_targets_met": target_met,
                "native_selected": selected,
                "generation_round": generation_round,
            }
            trial_rows.append(row)
            if selected:
                round_rows.append(row)

        # Match the official within-round uniqueness rule while preserving the
        # first occurrence. Cross-round duplicates remain visible to the common
        # uniqueness statistic rather than being silently deleted.
        if native_filter:
            seen = set()
            unique_round_rows = []
            for row in round_rows:
                sequence = row["sequence"]
                if sequence in seen:
                    continue
                seen.add(sequence)
                unique_round_rows.append(row)
            round_rows = unique_round_rows
        accepted_rows.extend(round_rows)
        if not native_filter:
            break
        if generation_round >= 100 and len(accepted_rows) < count:
            raise RuntimeError(
                "Native filtering did not yield {} sequences after 100 rounds".format(
                    count
                )
            )

    if native_filter:
        accepted_rows.sort(
            key=lambda row: float(row["native_low_mic_probability"]),
            reverse=True,
        )
    final_rows = accepted_rows[:count]
    _write_csv(
        output_dir / "original_output.csv",
        trial_rows,
        (
            "sequence",
            "native_amp_probability",
            "native_low_mic_probability",
            "native_targets_met",
            "native_selected",
            "generation_round",
        ),
        overwrite,
    )
    _write_csv(
        output_dir / "final_sequences.csv",
        ({"sequence": row["sequence"]} for row in final_rows),
        ("sequence",),
        overwrite,
    )
    _write_json(
        output_dir / "metadata.json",
        {
            "method": method,
            "model_kind": model_kind,
            "generation_mode": "positive de novo unconstrained generation",
            "native_final_definition": (
                "Sequences passing the authors' native AMP>=0.8 and low-MIC>=0.8 "
                "filter, ranked by native low-MIC probability."
                if native_filter
                else "One paper-style positive-mode selection per sampled latent point."
            ),
            "count": len(final_rows),
            "seed": seed,
            "attempts_per_latent": attempts,
            "prediction_batch_size": prediction_batch_size,
            "native_filter": bool(native_filter),
            "trial_count": len(trial_rows),
            "accepted_before_truncation": len(accepted_rows),
            "source_root": str(Path(source_root).resolve()),
            "model_dir": str(Path(model_dir).resolve()),
            "pca_path": str(Path(pca_path).resolve()),
            "model_tree_sha256": _model_tree_digest(model_dir),
            "pca_sha256": _sha256(pca_path),
            "software": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "tensorflow": tf.__version__,
                "joblib": joblib.__version__,
            },
            "common_evaluation_applied_during_generation": False,
        },
        overwrite,
    )
    return len(final_rows)


def build_parser(default_model_kind=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument(
        "--model-kind",
        choices=("HydrAMP", "PepCVAE", "Basic"),
        default=default_model_kind,
        required=default_model_kind is None,
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pca-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--attempts", type=int, default=64)
    parser.add_argument("--prediction-batch-size", type=int, default=1000)
    parser.add_argument("--native-filter", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def run_cli(default_model_kind=None, argv=None):
    args = build_parser(default_model_kind).parse_args(argv)
    count = generate_model_outputs(
        method=args.method,
        model_kind=args.model_kind,
        source_root=args.source_root,
        model_dir=args.model_dir,
        pca_path=args.pca_path,
        output_dir=args.output_dir,
        count=args.count,
        seed=args.seed,
        attempts=args.attempts,
        prediction_batch_size=args.prediction_batch_size,
        native_filter=args.native_filter,
        overwrite=args.overwrite,
    )
    print(json.dumps({"method": args.method, "final_count": count}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
