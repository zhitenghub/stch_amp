"""Small CPU smoke test for the reconstructed HMAMP training pipeline."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from versions.baseline.analysis.compare.methods.hmamp.generator.generation import generate_hmamp_outputs
from versions.baseline.analysis.compare.methods.hmamp.generator.training import (
    ArchitectureConfig,
    TrainingConfig,
    train_hmamp,
)


SEQUENCES = (
    "ACDEFG",
    "KLLKLL",
    "GIGKFL",
    "RWRRFL",
    "VLKLAK",
    "KWKLFK",
    "ILPWKW",
    "GLFDIV",
)


def _write_sequences(path: Path, sequences: tuple[str, ...]) -> None:
    path.write_text("\n".join(sequences) + "\n", encoding="utf-8")


def _count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="hmamp_smoke_"))
    damp = root / "DAMP.txt"
    dmic = root / "DMIC_train.txt"
    dhemo = root / "DHEMO_train.txt"
    _write_sequences(damp, SEQUENCES)
    _write_sequences(dmic, SEQUENCES[:6])
    _write_sequences(dhemo, SEQUENCES[2:])

    architecture = ArchitectureConfig(
        generator_embedding_size=8,
        generator_hidden_size=16,
        generator_layer_count=1,
        discriminator_embedding_size=8,
        discriminator_hidden_size=12,
        discriminator_layer_count=1,
        discriminator_dropout=0.0,
    )
    training = TrainingConfig(
        seed=7,
        device="cpu",
        maximum_length=8,
        pretrain_epochs=1,
        pretrain_batch_size=4,
        discriminator_pretrain_epochs=1,
        adversarial_epochs=1,
        generator_steps_per_epoch=1,
        discriminator_steps_per_epoch=1,
        policy_batch_size=4,
        discriminator_batch_size=4,
        generator_learning_rate=1e-3,
        discriminator_learning_rate=1e-3,
        temperature=1.0,
        reference_slack=1.05,
        gradient_clip_norm=1.0,
    )
    checkpoint_dir = root / "checkpoints"
    train_hmamp(
        damp_path=damp,
        dmic_train_path=dmic,
        dhemo_train_path=dhemo,
        checkpoint_dir=checkpoint_dir,
        architecture=architecture,
        config=training,
        overwrite=False,
    )
    output_dir = root / "output"
    status = generate_hmamp_outputs(
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        raw_count=8,
        comparison_count=5,
        seed=7,
        device_name="cpu",
        minimum_length=1,
        maximum_length=8,
        temperature=1.0,
        generation_batch_size=8,
        scoring_batch_size=4,
        maximum_attempt_factor=1000,
        knee_front_count=2,
        ideal_point=(-1.0, 0.0),
        overwrite=False,
    )
    assert status["final_count"] == 5
    assert _count_csv_rows(output_dir / "final_sequences.csv") == 5
    assert _count_csv_rows(output_dir / "original_output.csv") == 8
    assert (output_dir / "native_top_candidates.csv").is_file()
    print(f"HMAMP smoke test passed; artifacts: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
