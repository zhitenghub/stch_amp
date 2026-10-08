"""Complete random 10,000-candidate cohorts, excluding SoftPrompt-MCLAMP."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "analysis/compare/config_10000.json"
COUNT = 10_000
SEED = 42
ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
CONDA = Path(sys.executable).resolve().parent / "conda"


def main() -> int:
    """Generate missing pools, resample cohorts, and verify final counts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if not __package__:
        sys.path.insert(0, str(ROOT.parent))
    from amp_iterative_gen.analysis.compare.generate_all_10000 import _check_outputs
    from amp_iterative_gen.analysis.compare.methods.random_peptide.generator.generate import (
        generate_random_outputs,
    )

    if config["multiobjective_baselines"]["moformer"].get("selection_mode") != "random":
        raise ValueError("This runner requires MOFormer selection_mode='random'.")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT.parent), env.get("PYTHONPATH", "")) if part
    )

    # Reuse complete seed outputs, generate missing seeds, and select randomly.
    module = "amp_iterative_gen.analysis.compare.methods.moformer.generator.pipeline"
    environment = str(config["multiobjective_baselines"]["moformer"]["environment"])
    for stage in ("generate", "select"):
        print(f"\nRunning MOFormer: {stage}", flush=True)
        subprocess.run(
            [
                str(CONDA),
                "run", "--no-capture-output", "-n", environment,
                "python", "-m", module,
                "--config", str(config_path),
                "--stage", stage,
                "--resume" if stage == "generate" else "--overwrite",
            ],
            check=True,
            cwd=ROOT,
            env=env,
        )

    # Build a candidate pool from the authors' released PepZOO outputs.
    subprocess.run(
        [
            sys.executable,
            "-m", "amp_iterative_gen.analysis.compare.run_multiobjective_baselines",
            "--config", str(config_path),
            "--method", "pepzoo",
            "--stage", "generate",
            "--overwrite",
        ],
        check=True,
        cwd=ROOT,
        env=env,
    )

    jobs = [
        ("LSTM", config["phase4"]["lstm"], "original_output.csv"),
        ("PepGAN", config["phase4"]["pepgan"], "original_output.csv"),
        ("HMAMP", config["phase3"]["hmamp"], "original_output.csv"),
        ("PepZOO", config["multiobjective_baselines"]["pepzoo"], "candidate_pool.csv"),
    ]
    jobs.extend(
        (item["method"], item, "original_output.csv")
        for item in config["phase2"]["models"]
    )

    prepared = []
    for method, item, filename in jobs:
        output_dir = Path(item["output_dir"])
        source = output_dir / filename
        sequences: dict[str, None] = {}
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if "sequence" not in (reader.fieldnames or []):
                raise ValueError(f"Missing sequence column: {source}")
            for row in reader:
                valid_length = str(row.get("length_in_range", "true")).lower()
                if valid_length not in {"true", "1"}:
                    continue
                sequence = "".join((row.get("sequence") or "").split()).upper()
                if sequence and set(sequence) <= ALPHABET:
                    sequences.setdefault(sequence, None)
        if len(sequences) < COUNT:
            raise ValueError(
                f"{method}: only {len(sequences)} valid unique candidates; "
                f"{COUNT} required."
            )
        selected = random.Random(SEED).sample(list(sequences), COUNT)
        prepared.append((method, output_dir, source, len(sequences), selected))
        print(f"{method}: pool={len(sequences)}, selected={COUNT}", flush=True)

    # Verify all resampling pools before replacing their final cohorts.
    for method, output_dir, source, pool_count, selected in prepared:
        with (output_dir / "final_sequences.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence"])
            writer.writeheader()
            writer.writerows({"sequence": sequence} for sequence in selected)

        metadata_path = output_dir / "metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file() else {}
        )
        definition = (
            "Uniform random sampling without replacement from unique canonical "
            "candidates, respecting existing length filters."
        )
        metadata.update({
            "method": method,
            "selection_mode": "random",
            "selection_seed": SEED,
            "selection_source_file": str(source),
            "candidate_count": pool_count,
            "final_count": COUNT,
            "native_final_definition": definition,
            "comparison_final_definition": definition,
            "native_scoring_applied_during_selection": False,
            "common_evaluation_applied_during_selection": False,
        })
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    item = config["phase1"]["random_peptide"]
    generate_random_outputs(
        Path(item["output_dir"]),
        method=str(item["method"]),
        count=COUNT,
        min_length=int(item["min_length"]),
        max_length=int(item["max_length"]),
        alphabet=str(item["alphabet"]),
        seed=int(item["seed"]),
        overwrite=True,
    )

    counts = _check_outputs(config, skip_softprompt=True)
    manifest = {
        "expected_count_per_method": COUNT,
        "excluded_methods": ["SoftPrompt-MCLAMP"],
        "counts": counts,
        "config": str(config_path),
    }
    manifest_path = ROOT / "analysis/compare/outputs_10000/generation_10000_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\nCompleted:", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
