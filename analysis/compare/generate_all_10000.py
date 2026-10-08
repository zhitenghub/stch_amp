"""Generate 10,000 candidates for every configured comparison method."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "analysis/compare/config_10000.json"
OUTPUT_ROOT = ROOT / "analysis/compare/outputs_10000"
EXPECTED_COUNT = 10_000


def _run(command: list[str], *, cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    env = os.environ.copy()
    package_parent = str(ROOT.parent)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        package_parent
        if not existing_pythonpath
        else os.pathsep.join((package_parent, existing_pythonpath))
    )
    subprocess.run(command, cwd=cwd, check=True, env=env)


def _count_sequences(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing final sequence file: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "sequence" not in (reader.fieldnames or []):
            raise ValueError(f"Missing sequence column: {path}")
        return sum(1 for row in reader if (row.get("sequence") or "").strip())


def _check_outputs(
    config: dict[str, object], *, skip_softprompt: bool = False
) -> dict[str, int]:
    phase1 = dict(config["phase1"])
    phase2 = dict(config["phase2"])
    phase3 = dict(config["phase3"])
    phase4 = dict(config["phase4"])
    multi = dict(config["multiobjective_baselines"])
    paths = {
        "OurMethod": Path(dict(phase1["our_method"])["source_csv"]),
        "Random": Path(dict(phase1["random_peptide"])["output_dir"]) / "final_sequences.csv",
        "LSTM": Path(dict(phase4["lstm"])["output_dir"]) / "final_sequences.csv",
        "PepGAN": Path(dict(phase4["pepgan"])["output_dir"]) / "final_sequences.csv",
        "HMAMP": Path(dict(phase3["hmamp"])["output_dir"]) / "final_sequences.csv",
        "MOFormer": Path(dict(multi["moformer"])["output_dir"]) / "final_sequences.csv",
        "PepZOO": Path(dict(multi["pepzoo"])["output_dir"]) / "final_sequences.csv",
    }
    if not skip_softprompt:
        paths["SoftPrompt-MCLAMP"] = (
            Path(dict(phase3["softprompt_mclamp"])["output_dir"])
            / "final_sequences.csv"
        )
    for entry in phase2["models"]:
        model = dict(entry)
        paths[str(model["method"])] = Path(str(model["output_dir"])) / "final_sequences.csv"
    counts = {method: _count_sequences(path) for method, path in paths.items()}
    invalid = {method: count for method, count in counts.items() if count != EXPECTED_COUNT}
    if invalid:
        raise RuntimeError(f"Expected {EXPECTED_COUNT} rows per method; observed {invalid}.")
    return counts


def main() -> int:
    if not __package__:
        sys.path.insert(0, str(ROOT.parent))
    from amp_iterative_gen.analysis.compare.methods.random_peptide.generator.generate import (
        generate_random_outputs,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--create-environments", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-softprompt", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    lstm_config = dict(dict(config["phase4"])["lstm"])
    training_csv = Path(str(lstm_config["training_csv"]))
    with training_csv.open("r", encoding="utf-8") as handle:
        # The official LSTM file has one sequence per non-empty line and no header.
        training_count = sum(1 for line in handle if line.strip())
    configured_training_count = int(lstm_config.get("expected_training_count", 0))
    if configured_training_count != training_count:
        print(
            "LSTM training count mismatch in config; using the actual CSV count "
            f"{training_count} instead of {configured_training_count}.",
            flush=True,
        )
        config["phase4"]["lstm"]["expected_training_count"] = training_count
        config_path = config_path.with_name(config_path.stem + "_resolved.json")
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    common = [sys.executable, "-m"]
    overwrite = ["--overwrite"] if args.overwrite else []

    random = dict(dict(config["phase1"])["random_peptide"])
    generate_random_outputs(
        Path(random["output_dir"]),
        method=str(random["method"]),
        count=EXPECTED_COUNT,
        min_length=int(random["min_length"]),
        max_length=int(random["max_length"]),
        alphabet=str(random["alphabet"]),
        seed=int(random["seed"]),
        overwrite=args.overwrite,
    )
    _run(common + ["amp_iterative_gen.analysis.compare.run_phase2", "--config", str(config_path)] + overwrite, cwd=ROOT)
    _run(common + ["amp_iterative_gen.analysis.compare.run_phase4", "--config", str(config_path), "--method", "all"] + overwrite, cwd=ROOT)
    phase3 = common + ["amp_iterative_gen.analysis.compare.run_phase3", "--config", str(config_path), "--stage", "all", "--hmamp-stage", "all"]
    if args.skip_download:
        phase3.append("--skip-download")
    if args.skip_softprompt:
        phase3.append("--skip-softprompt")
    _run(phase3 + overwrite, cwd=ROOT)
    multi = common + ["amp_iterative_gen.analysis.compare.run_multiobjective_baselines", "--config", str(config_path), "--method", "all", "--stage", "all"]
    if args.create_environments:
        multi.append("--create-environments")
    _run(multi + overwrite, cwd=ROOT)

    counts = _check_outputs(config, skip_softprompt=args.skip_softprompt)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"expected_count_per_method": EXPECTED_COUNT, "counts": counts, "config": str(config_path)}
    (OUTPUT_ROOT / "generation_10000_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
