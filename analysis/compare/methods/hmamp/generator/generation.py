"""Generate, score, and Pareto-rank a fixed HMAMP comparison cohort."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .alphabet import CANONICAL_AMINO_ACIDS
from .model import decode_sequences, encode_sequences
from .selection import comparison_order, knee_indices, pareto_ranks
from .training import load_trained_models


ORIGINAL_COLUMNS = (
    "generation_index",
    "sequence",
    "native_mic_target_probability",
    "native_hemo_target_probability",
    "native_mic_objective",
    "native_hemo_objective",
    "pareto_rank",
    "is_knee_point",
    "native_selected",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_hmamp_outputs(
    *,
    checkpoint_dir: Path,
    output_dir: Path,
    raw_count: int,
    comparison_count: int,
    seed: int,
    device_name: str,
    minimum_length: int,
    maximum_length: int,
    temperature: float,
    generation_batch_size: int,
    scoring_batch_size: int,
    maximum_attempt_factor: int,
    knee_front_count: int,
    ideal_point: tuple[float, float],
    overwrite: bool,
    stopping_rule: str = "eos",
    selection_mode: str = "native",
    selection_seed: int = 42,
) -> dict[str, object]:
    """Generate the paper-sized pool and select a fixed comparison cohort."""

    positive_values = (
        raw_count,
        comparison_count,
        minimum_length,
        maximum_length,
        generation_batch_size,
        scoring_batch_size,
        maximum_attempt_factor,
        knee_front_count,
    )
    if any(value < 1 for value in positive_values) or maximum_length < minimum_length:
        raise ValueError("HMAMP generation counts and length limits are invalid.")
    if comparison_count > raw_count:
        raise ValueError("comparison_count must not exceed raw_count.")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    if stopping_rule not in {"eos", "author_random_residue"}:
        raise ValueError(f"Unknown HMAMP stopping rule: {stopping_rule!r}")
    if selection_mode not in {"native", "random"}:
        raise ValueError(f"Unknown HMAMP selection mode: {selection_mode!r}")
    output_dir = output_dir.resolve()
    paths = {
        "original": output_dir / "original_output.csv",
        "final": output_dir / "final_sequences.csv",
        "native_top": output_dir / "native_top_candidates.csv",
        "metadata": output_dir / "metadata.json",
        "status": output_dir / "status.json",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite HMAMP output: {existing[0]}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator, mic_discriminator, hemo_discriminator, device = load_trained_models(
        checkpoint_dir,
        device_name=device_name,
    )

    sequences: list[str] = []
    seen: set[str] = set()
    attempted = 0
    maximum_attempts = raw_count * maximum_attempt_factor
    with torch.no_grad():
        while len(sequences) < raw_count and attempted < maximum_attempts:
            current_batch = min(
                generation_batch_size,
                raw_count - len(sequences),
            )
            sampled = generator.sample(
                batch_size=current_batch,
                maximum_length=maximum_length,
                temperature=temperature,
                device=device,
                stopping_rule=stopping_rule,
            )
            attempted += current_batch
            for sequence in decode_sequences(sampled.tokens, sampled.lengths):
                if not minimum_length <= len(sequence) <= maximum_length:
                    continue
                if not set(sequence) <= CANONICAL_AMINO_ACIDS:
                    continue
                if sequence in seen:
                    continue
                seen.add(sequence)
                sequences.append(sequence)
    if len(sequences) < raw_count:
        raise RuntimeError(
            f"HMAMP generated only {len(sequences)} unique valid sequences after "
            f"{attempted} attempts; {raw_count} were required."
        )

    mic_probabilities: list[float] = []
    hemo_probabilities: list[float] = []
    with torch.no_grad():
        for start in range(0, len(sequences), scoring_batch_size):
            batch_sequences = sequences[start : start + scoring_batch_size]
            tokens, lengths = encode_sequences(
                batch_sequences,
                device=device,
                include_boundaries=False,
            )
            mic_probabilities.extend(
                torch.sigmoid(mic_discriminator(tokens, lengths)).cpu().tolist()
            )
            hemo_probabilities.extend(
                torch.sigmoid(hemo_discriminator(tokens, lengths)).cpu().tolist()
            )

    epsilon = 1e-8
    clipped_mic = np.clip(np.asarray(mic_probabilities), epsilon, 1.0 - epsilon)
    clipped_hemo = np.clip(np.asarray(hemo_probabilities), epsilon, 1.0 - epsilon)
    native_objectives = np.column_stack(
        (
            -np.log(clipped_mic / (1.0 - clipped_mic)),
            1.0 - clipped_hemo,
        )
    )
    ranks = pareto_ranks(native_objectives)
    knees = set(
        knee_indices(
            native_objectives,
            ranks,
            front_count=knee_front_count,
        )
    )
    order = comparison_order(native_objectives, ranks, ideal_point=ideal_point)
    selected_indices = order[:comparison_count]
    if selection_mode == "random":
        selected_indices = random.Random(selection_seed).sample(
            range(len(sequences)), comparison_count
        )
    selected_index_set = set(int(index) for index in selected_indices)
    rows = [
        {
            "generation_index": index,
            "sequence": sequence,
            "native_mic_target_probability": mic_probabilities[index],
            "native_hemo_target_probability": hemo_probabilities[index],
            "native_mic_objective": native_objectives[index, 0],
            "native_hemo_objective": native_objectives[index, 1],
            "pareto_rank": int(ranks[index]),
            "is_knee_point": index in knees,
            "native_selected": index in selected_index_set,
        }
        for index, sequence in enumerate(sequences)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(paths["original"], rows, ORIGINAL_COLUMNS)
    _write_csv(
        paths["final"],
        [{"sequence": sequences[int(index)]} for index in selected_indices],
        ("sequence",),
    )
    _write_csv(
        paths["native_top"],
        [rows[index] for index in sorted(knees, key=lambda value: ranks[value])],
        ORIGINAL_COLUMNS,
    )

    checkpoint_dir = checkpoint_dir.resolve()
    metadata = {
        "method": "HMAMP",
        "implementation": "Locally retrained method reproduction, not an author checkpoint.",
        "stopping_rule": stopping_rule,
        "selection_mode": selection_mode,
        "selection_seed": selection_seed if selection_mode == "random" else None,
        "candidate_count": len(sequences),
        "final_count": comparison_count,
        "candidate_length_histogram": dict(sorted(Counter(map(len, sequences)).items())),
        "final_length_histogram": dict(sorted(Counter(
            len(sequences[int(index)]) for index in selected_indices
        ).items())),
        "native_final_definition": (
            "A fixed-size comparison cohort ordered by HMAMP-native nondominated "
            "front rank and distance to the reported ideal point. Knee candidates "
            "from the first fronts are retained separately."
        ),
        "raw_sequence_count": raw_count,
        "comparison_sequence_count": comparison_count,
        "generation_attempt_count": attempted,
        "unique_valid_count": len(sequences),
        "native_knee_count": len(knees),
        "knee_front_count": knee_front_count,
        "ideal_point": list(ideal_point),
        "seed": seed,
        "minimum_length": minimum_length,
        "maximum_length": maximum_length,
        "final_sequence_alphabet": "ACDEFGHIKLMNPQRSTVWY",
        "extended_training_residues_rejected_during_generation": True,
        "temperature": temperature,
        "native_scoring": (
            "The two trained HMAMP target discriminators are used because the "
            "released archive omits the Prot-BERT predictor implementation."
        ),
        "checkpoint_sha256": {
            name: _sha256(checkpoint_dir / filename)
            for name, filename in {
                "generator": "A_generator.pt",
                "mic_discriminator": "A_discriminator_mic.pt",
                "hemo_discriminator": "A_discriminator_hemo.pt",
            }.items()
        },
        "software": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
        },
        "common_evaluation_applied_during_generation": False,
    }
    if selection_mode == "random":
        metadata["native_final_definition"] = (
            "Uniform random sampling without replacement from unique canonical "
            "generated candidates within the configured length domain."
        )
    metadata["native_scoring_applied_during_selection"] = selection_mode == "native"
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    status = {
        "method": "HMAMP",
        "status": "completed_reproduction",
        "included_in_numeric_comparison": True,
        "final_sequences_csv": str(paths["final"]),
        "original_count": raw_count,
        "final_count": comparison_count,
        "native_top_candidates_csv": str(paths["native_top"]),
    }
    with paths["status"].open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return status


__all__ = ["ORIGINAL_COLUMNS", "generate_hmamp_outputs"]
