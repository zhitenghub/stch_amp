"""Score candidate peptides with the frozen official APEX 1.1 ensemble."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
REPOSITORY = "https://gitlab.com/machine-biology-group-public/apex-pathogen.git"
REVISION = "417a4441a1e6ef8b10d2352e1c059622d5259f3a"
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
# Preserve official column spelling; PA01 denotes PAO1 in the paper.
STRAINS = (
    "A. baumannii ATCC 19606", "E. coli ATCC 11775", "E. coli AIC221",
    "E. coli AIC222", "K. pneumoniae ATCC 13883", "P. aeruginosa PA01",
    "P. aeruginosa PA14", "S. aureus ATCC 12600",
    "S. aureus (ATCC BAA-1556) - MRSA",
    "vancomycin-resistant E. faecalis ATCC 700802",
    "vancomycin-resistant E. faecium ATCC 700221",
)
SPECIES = {
    "A_baumannii": STRAINS[0:1],
    "E_coli": STRAINS[1:4],
    "K_pneumoniae": STRAINS[4:5],
    "P_aeruginosa": STRAINS[5:7],
    "S_aureus": STRAINS[7:9],
    "E_faecalis": STRAINS[9:10],
    "E_faecium": STRAINS[10:11],
}
LOGGER = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    """Hash a file without loading the whole checkpoint into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(directory: Path, *arguments: str) -> str:
    """Run a bounded, read-only Git query."""
    return subprocess.check_output(
        ["git", "-C", str(directory), *arguments], text=True, timeout=60,
    ).strip()


def prepare_assets() -> None:
    """Download the pinned official repository; never replace existing assets."""
    upstream = ROOT / "upstream"
    if upstream.exists():
        raise FileExistsError(f"Assets already exist: {upstream}")
    subprocess.run(
        ["git", "clone", "--no-checkout", REPOSITORY, str(upstream)],
        check=True, timeout=1800,
    )
    subprocess.run(
        ["git", "-C", str(upstream), "checkout", "--detach", REVISION],
        check=True, timeout=300,
    )
    models = sorted((upstream / "APEX_pathogen_models").glob("APEX_*"))
    if len(models) != 8:
        raise ValueError(f"Expected 8 official checkpoints, found {len(models)}")
    files = git_output(upstream, "ls-files").splitlines()
    manifest = {
        "repository": REPOSITORY, "revision": REVISION,
        "sha256": {name: sha256(upstream / name) for name in files},
    }
    with (upstream / "asset_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    LOGGER.info("Pinned official assets prepared in %s", upstream)


def read_candidates(path: Path, expected_count: int) -> pd.DataFrame:
    """Validate canonical sequences without truncation, normalization or filtering."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "sequence" not in frame:
        raise ValueError(f"Missing sequence column: {path}")
    if not len(frame) or (expected_count and len(frame) != expected_count):
        raise ValueError(f"Expected {expected_count} rows; found {len(frame)}")
    if frame.sequence.duplicated().any():
        raise ValueError("Duplicate candidate sequences are not allowed")
    for index, sequence in enumerate(frame.sequence, start=2):
        if not 1 <= len(sequence) <= 50 or set(sequence) - AMINO_ACIDS:
            raise ValueError(f"Invalid sequence at CSV line {index}: length/alphabet")
    if "length" in frame:
        if not np.array_equal(pd.to_numeric(frame.length), frame.sequence.str.len()):
            raise ValueError("Input length column does not match sequence lengths")
    return frame


def predict(frame: pd.DataFrame, *, device: str, batch_size: int) -> np.ndarray:
    """Return member MICs in uM with shape [8, number_of_sequences, 11]."""
    upstream = ROOT / "upstream"
    manifest_path = upstream / "asset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run --prepare-assets before inference")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["revision"] != REVISION
            or git_output(upstream, "rev-parse", "HEAD") != REVISION):
        raise ValueError("Official asset revision mismatch")
    for name, expected_hash in manifest["sha256"].items():
        if sha256(upstream / name) != expected_hash:
            raise ValueError(f"Official asset changed: {name}")
    models = sorted((upstream / "APEX_pathogen_models").glob("APEX_*"))
    if len(models) != 8 or any(
        str(p.relative_to(upstream)) not in manifest["sha256"] for p in models
    ):
        raise ValueError("Expected exactly 8 manifested checkpoints")
    sys.path.insert(0, str(upstream))
    importlib.import_module("APEX_models")
    helpers = importlib.import_module("utils")
    vocabulary, _ = helpers.make_vocab()
    tokens = helpers.onehot_encoding(frame.sequence.tolist(), 52, vocabulary)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select --device cpu explicitly")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    results = []
    for member, path in enumerate(models, start=1):
        LOGGER.info("Predicting member %d/8: %s", member, path.name)
        # Official checkpoints serialize full modules, not state dictionaries.
        # Only the pinned, hash-verified author files above are deserialized.
        model = torch.load(path, map_location="cpu", weights_only=False)
        model = model.to(target).eval()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(frame), batch_size):
                batch = torch.as_tensor(
                    tokens[start:start + batch_size], dtype=torch.long, device=target,
                )
                raw = model(batch).cpu().numpy()
                mic = np.power(10.0, 6.0 - raw)
                if (mic.shape != (len(batch), len(STRAINS))
                        or not np.all(np.isfinite(mic) & (mic > 0))):
                    raise ValueError(f"Invalid MIC output from {path.name}")
                batches.append(mic)
        results.append(np.concatenate(batches))
        del model
    return np.stack(results)


def main() -> None:
    """Provide explicit asset preparation, input validation and inference modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=ROOT.parent / "versions/baseline/ec_sa_selection/candidate_pool/candidates.csv",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/raw_candidates")
    parser.add_argument("--expected-count", type=int, default=0, help="0 accepts any nonempty cohort")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-assets", action="store_true")
    modes.add_argument("--check-input", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.prepare_assets:
        prepare_assets()
        return
    if args.batch_size < 1 or args.expected_count < 0:
        parser.error("batch-size must be positive; expected-count must be nonnegative")
    frame = read_candidates(args.input, args.expected_count)
    LOGGER.info(
        "Validated %d sequences; lengths %d–%d", len(frame),
        frame.sequence.str.len().min(), frame.sequence.str.len().max(),
    )
    if args.check_input:
        return
    if args.output.exists():
        raise FileExistsError(f"Refusing to reuse result directory: {args.output}")
    columns = [f"APEX_MIC_uM::{strain}" for strain in STRAINS]
    if set(columns) & set(frame.columns) or "apex_member" in frame:
        raise ValueError("Input contains reserved APEX output columns")
    members = predict(frame, device=args.device, batch_size=args.batch_size)
    mean = members.mean(axis=0)
    args.output.mkdir(parents=True, exist_ok=False)
    scored = frame.copy()
    scored[columns] = mean
    scored.to_csv(args.output / "predictions.csv", index=False)
    member_frames = []
    for index, values in enumerate(members):
        result = pd.DataFrame(values, columns=columns)
        result.insert(0, "sequence", frame.sequence.to_numpy())
        result.insert(0, "apex_member", index + 1)
        member_frames.append(result)
    pd.concat(member_frames, ignore_index=True).to_csv(
        args.output / "member_predictions.csv", index=False,
    )
    summaries = []
    for index, strain in enumerate(STRAINS):
        values = mean[:, index]
        row = {"strain": strain, "n": len(values), "median_um": float(np.median(values)),
               "q25_um": float(np.quantile(values, 0.25)), "q75_um": float(np.quantile(values, 0.75))}
        for threshold in (10, 32, 64):
            row[f"predicted_le_{threshold}_count"] = int((values <= threshold).sum())
            row[f"predicted_le_{threshold}_fraction"] = float((values <= threshold).mean())
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(args.output / "summary.csv", index=False)
    metadata = {
        "status": "complete", "model": "APEX 1.1", "revision": REVISION,
        "input": str(args.input.resolve()), "input_sha256": sha256(args.input),
        "entrypoint_sha256": sha256(Path(__file__)), "n": len(frame),
        "device": args.device, "batch_size": args.batch_size, "seed": 0,
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "numpy": np.__version__, "pandas": pd.__version__,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "aggregation": "arithmetic mean of 8 member MICs after 10**(6-output), uM",
        "strain_aliases": {"P. aeruginosa PA01": "P. aeruginosa PAO1"},
        "assets": json.loads((ROOT / "upstream/asset_manifest.json").read_text(encoding="utf-8")),
        "member_order": [
            p.name for p in sorted((ROOT / "upstream/APEX_pathogen_models").glob("APEX_*"))
        ],
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LOGGER.info("Complete: %s", args.output)


if __name__ == "__main__":
    main()
