"""Reproduce the AMP-GPT generation and MCL-AMP ranking pipeline.

Heavy PyTorch, Transformers, and PEFT imports are intentionally lazy so the
sequence-cleaning and ranking logic can be tested in the project's main
environment without installing the legacy model stack there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


CANONICAL_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
RAW_COLUMNS = (
    "generation_index",
    "raw_sequence",
    "sequence",
    "canonical",
    "length_in_range",
    "duplicate",
    "native_screened",
)
SCORED_COLUMNS = (
    "native_rank",
    "sequence",
    "mcl_amp_score",
    "mlp_weight",
    "cnn_weight",
    "bilstm_weight",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    columns: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def clean_generated_sequences(
    raw_sequences: Sequence[str],
    *,
    min_length: int,
    max_length: int,
) -> tuple[list[dict[str, object]], list[str]]:
    """Validate generated text and retain first occurrences in native domain."""

    if min_length < 1 or max_length < min_length:
        raise ValueError("Invalid peptide length interval.")
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    screened: list[str] = []
    for index, raw in enumerate(raw_sequences):
        normalized = str(raw).strip().upper()
        canonical = bool(normalized and set(normalized) <= CANONICAL_ALPHABET)
        length_in_range = bool(min_length <= len(normalized) <= max_length)
        duplicate = normalized in seen if canonical and length_in_range else False
        selected = bool(canonical and length_in_range and not duplicate)
        if canonical and length_in_range:
            seen.add(normalized)
        if selected:
            screened.append(normalized)
        rows.append(
            {
                "generation_index": index,
                "raw_sequence": str(raw),
                "sequence": normalized,
                "canonical": canonical,
                "length_in_range": length_in_range,
                "duplicate": duplicate,
                "native_screened": selected,
            }
        )
    return rows, screened


def rank_mcl_scores(
    sequences: Sequence[str],
    scores: Sequence[float],
    weights: Sequence[Sequence[float]],
) -> list[dict[str, object]]:
    """Rank MCL-AMP predictions with deterministic sequence tie breaking."""

    if len(sequences) != len(scores) or len(sequences) != len(weights):
        raise ValueError("Sequence, score, and weight counts must match.")
    rows: list[dict[str, object]] = []
    for sequence, score, expert_weights in zip(sequences, scores, weights):
        if len(expert_weights) != 3:
            raise ValueError("Every MCL-AMP result must contain three weights.")
        rows.append(
            {
                "sequence": sequence,
                "mcl_amp_score": float(score),
                "mlp_weight": float(expert_weights[0]),
                "cnn_weight": float(expert_weights[1]),
                "bilstm_weight": float(expert_weights[2]),
            }
        )
    rows.sort(key=lambda row: (-float(row["mcl_amp_score"]), str(row["sequence"])))
    for rank, row in enumerate(rows, start=1):
        row["native_rank"] = rank
    return rows


def _resolve_device(torch_module: object, requested: str) -> object:
    torch = torch_module
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {requested!r}, but CUDA is unavailable.")
    return torch.device(requested)


def generate_amp_gpt(
    *,
    base_model_dir: Path,
    adapter_dir: Path,
    count: int,
    batch_size: int,
    seed: int,
    max_length: int,
    top_k: int,
    repetition_penalty: float,
    device_name: str,
) -> list[str]:
    """Generate raw candidates using the authors' published decoding settings."""

    if count < 1 or batch_size < 1 or max_length < 2 or top_k < 1:
        raise ValueError("Generation counts and decoding limits must be positive.")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _resolve_device(torch, device_name)
    tokenizer = AutoTokenizer.from_pretrained(
        str(base_model_dir),
        local_files_only=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)

    # PEFT 0.13 expects this optional key even when the base GPT-2 helper omits
    # it. Restoring the explicit ``None`` keeps prompt injection compatible
    # without changing logits, cache use, or sampling parameters.
    original_prepare = model.base_model_prepare_inputs_for_generation

    def prepare_with_cache_key(*values: object, **options: object) -> dict[str, object]:
        prepared = original_prepare(*values, **options)
        prepared.setdefault("past_key_values", None)
        return prepared

    model.base_model_prepare_inputs_for_generation = prepare_with_cache_key
    model.to(device)
    model.eval()
    encoded = tokenizer(["<|endoftext|>"], return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    eos_token_id = 0
    generated: list[str] = []
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            current_batch = min(batch_size, count - start)
            output = model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_length=max_length,
                do_sample=True,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                num_return_sequences=current_batch,
                eos_token_id=eos_token_id,
                pad_token_id=eos_token_id,
            )
            generated.extend(
                tokenizer.batch_decode(output.detach().cpu(), skip_special_tokens=True)
            )
            print(f"AMP-GPT generated {len(generated)}/{count}", flush=True)
    return generated


def _build_mcl_classifier(torch_module: object) -> object:
    torch = torch_module
    nn = torch.nn

    class MLPExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(1280, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
            )
            self.classifier = nn.Linear(256, 1)

        def forward(self, values: object) -> tuple[object, object]:
            features = self.encoder(values.mean(dim=1))
            return torch.sigmoid(self.classifier(features)).squeeze(-1), features

    class CNNExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1280, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            )
            self.fc = nn.Sequential(nn.Linear(64, 256), nn.ReLU())
            self.classifier = nn.Linear(256, 1)

        def forward(self, values: object) -> tuple[object, object]:
            features = self.conv(values.transpose(1, 2)).squeeze(-1)
            features = self.fc(features)
            return torch.sigmoid(self.classifier(features)).squeeze(-1), features

    class BiLSTMExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(1280, 256, batch_first=True, bidirectional=True)
            self.fc = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
            self.classifier = nn.Linear(256, 1)

        def forward(self, values: object) -> tuple[object, object]:
            output, _ = self.lstm(values)
            features = self.fc(output[:, -1, :])
            return torch.sigmoid(self.classifier(features)).squeeze(-1), features

    class VotingNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(768, 64),
                nn.ReLU(),
                nn.Linear(64, 3),
                nn.Softmax(dim=1),
            )

        def forward(self, features: object) -> object:
            return self.fc(features)

    class MCLAMPClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_expert = MLPExpert()
            self.cnn_expert = CNNExpert()
            self.lstm_expert = BiLSTMExpert()
            self.voting_net = VotingNetwork()

        def forward(self, values: object) -> tuple[object, object]:
            mlp_output, mlp_features = self.mlp_expert(values)
            cnn_output, cnn_features = self.cnn_expert(values)
            lstm_output, lstm_features = self.lstm_expert(values)
            features = torch.cat(
                (mlp_features, cnn_features, lstm_features), dim=1
            )
            weights = self.voting_net(features)
            outputs = torch.stack((mlp_output, cnn_output, lstm_output), dim=1)
            return (outputs * weights).sum(dim=1), weights

    return MCLAMPClassifier()


def _fixed_training_embeddings(
    *,
    torch_module: object,
    tokenizer: object,
    esm_model: object,
    sequences: Sequence[str],
    embedding_length: int,
    device: object,
) -> object:
    """Match the fixed-length zero padding used to train the released MCL model."""

    torch = torch_module
    batch = tokenizer(
        list(sequences),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=embedding_length,
    )
    batch = {key: value.to(device) for key, value in batch.items()}
    output = esm_model(**batch).last_hidden_state
    fixed = torch.zeros(
        (len(sequences), embedding_length, output.shape[-1]),
        device=device,
        dtype=output.dtype,
    )
    attention_mask = batch["attention_mask"]
    for index in range(len(sequences)):
        token_count = int(attention_mask[index].sum().item())
        valid = output[index, 1 : max(token_count - 1, 1)]
        copy_count = min(int(valid.shape[0]), embedding_length)
        fixed[index, :copy_count] = valid[:copy_count]
    return fixed


def score_with_mcl_amp(
    *,
    sequences: Sequence[str],
    esm_model_dir: Path,
    classifier_path: Path,
    batch_size: int,
    embedding_length: int,
    device_name: str,
) -> tuple[list[float], list[list[float]]]:
    """Calculate released MCL-AMP scores for screened candidates."""

    if not sequences:
        raise ValueError("No screened candidates are available for MCL-AMP.")
    if batch_size < 1 or embedding_length < 1:
        raise ValueError("Scoring batch size and embedding length must be positive.")
    import torch
    from transformers import EsmModel, EsmTokenizer

    device = _resolve_device(torch, device_name)
    tokenizer = EsmTokenizer.from_pretrained(
        str(esm_model_dir), local_files_only=True
    )
    esm_model = EsmModel.from_pretrained(
        str(esm_model_dir),
        local_files_only=True,
        add_pooling_layer=False,
    ).to(device)
    esm_model.eval()
    classifier = _build_mcl_classifier(torch).to(device)
    state = torch.load(classifier_path, map_location=device, weights_only=True)
    classifier.load_state_dict(state, strict=True)
    classifier.eval()
    scores: list[float] = []
    weights: list[list[float]] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            sequence_batch = sequences[start : start + batch_size]
            embeddings = _fixed_training_embeddings(
                torch_module=torch,
                tokenizer=tokenizer,
                esm_model=esm_model,
                sequences=sequence_batch,
                embedding_length=embedding_length,
                device=device,
            )
            predictions, expert_weights = classifier(embeddings)
            scores.extend(float(value) for value in predictions.cpu().tolist())
            weights.extend(
                [float(value) for value in row]
                for row in expert_weights.cpu().tolist()
            )
            completed = min(start + batch_size, len(sequences))
            print(f"MCL-AMP scored {completed}/{len(sequences)}", flush=True)
    return scores, weights


def _read_screened(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"{path} is missing the sequence column.")
        return [str(row["sequence"]).strip().upper() for row in reader]


def _software_versions() -> dict[str, str]:
    import peft
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }


def run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    output_dir = args.output_dir.resolve()
    original_path = output_dir / "original_output.csv"
    screened_path = output_dir / "screened_candidates.csv"
    if args.stage in {"generate", "all"}:
        raw_sequences = generate_amp_gpt(
            base_model_dir=args.base_model_dir.resolve(),
            adapter_dir=args.adapter_dir.resolve(),
            count=args.raw_count,
            batch_size=args.generation_batch_size,
            seed=args.seed,
            max_length=args.generation_max_length,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            device_name=args.device,
        )
        raw_rows, screened = clean_generated_sequences(
            raw_sequences,
            min_length=args.min_peptide_length,
            max_length=args.max_peptide_length,
        )
        _write_csv(
            original_path,
            raw_rows,
            RAW_COLUMNS,
            overwrite=args.overwrite,
        )
        _write_csv(
            screened_path,
            ({"sequence": sequence} for sequence in screened),
            ("sequence",),
            overwrite=args.overwrite,
        )
    else:
        screened = _read_screened(screened_path)

    result: dict[str, object] = {"screened_count": len(screened)}
    if args.stage in {"score", "all"}:
        scores, weights = score_with_mcl_amp(
            sequences=screened,
            esm_model_dir=args.esm_model_dir.resolve(),
            classifier_path=args.classifier_path.resolve(),
            batch_size=args.scoring_batch_size,
            embedding_length=args.embedding_length,
            device_name=args.device,
        )
        ranked = rank_mcl_scores(screened, scores, weights)
        if len(ranked) < args.final_count:
            raise RuntimeError(
                f"SoftPrompt-MCLAMP produced only {len(ranked)} ranked candidates; "
                f"the comparison requires {args.final_count}."
            )
        if args.native_reported_count < 1:
            raise ValueError("native_reported_count must be positive.")
        final_rows = ranked[: args.final_count]
        native_reported_rows = ranked[: args.native_reported_count]
        _write_csv(
            output_dir / "scored_candidates.csv",
            ranked,
            SCORED_COLUMNS,
            overwrite=args.overwrite,
        )
        _write_csv(
            output_dir / "final_sequences.csv",
            ({"sequence": row["sequence"]} for row in final_rows),
            ("sequence",),
            overwrite=args.overwrite,
        )
        _write_csv(
            output_dir / "native_top_candidates.csv",
            native_reported_rows,
            SCORED_COLUMNS,
            overwrite=args.overwrite,
        )
        _write_json(
            output_dir / "metadata.json",
            {
                "method": "SoftPrompt-MCLAMP",
                "native_final_definition": (
                    f"Top {args.native_reported_count} unique canonical "
                    f"{args.min_peptide_length}-{args.max_peptide_length} aa "
                    "AMP-GPT candidates ranked by the released MCL-AMP checkpoint; "
                    "retained separately in native_top_candidates.csv."
                ),
                "comparison_cohort_definition": (
                    f"Top {args.final_count} candidates under the same native "
                    "MCL-AMP ranking, stored in final_sequences.csv for the "
                    "fixed-size cross-method comparison."
                ),
                "raw_generation_count": args.raw_count,
                "screened_unique_count": len(screened),
                "final_count": len(final_rows),
                "native_reported_count": len(native_reported_rows),
                "seed": args.seed,
                "generation": {
                    "max_length_tokens": args.generation_max_length,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "batch_size": args.generation_batch_size,
                    "device": args.device,
                },
                "native_screening": {
                    "minimum_length": args.min_peptide_length,
                    "maximum_length": args.max_peptide_length,
                    "deduplication": "retain first occurrence",
                    "mcl_amp_batch_size": args.scoring_batch_size,
                    "esm_embedding_length": args.embedding_length,
                },
                "adapter_path": str(args.adapter_dir.resolve()),
                "adapter_sha256": _sha256(
                    args.adapter_dir.resolve() / "adapter_model.safetensors"
                ),
                "mcl_amp_checkpoint": str(args.classifier_path.resolve()),
                "mcl_amp_checkpoint_sha256": _sha256(
                    args.classifier_path.resolve()
                ),
                "base_model_path": str(args.base_model_dir.resolve()),
                "base_model_weight_sha256": _sha256(
                    args.base_model_dir.resolve() / "pytorch_model.bin"
                ),
                "esm_model_path": str(args.esm_model_dir.resolve()),
                "esm_model_weight_sha256": _sha256(
                    args.esm_model_dir.resolve() / "model.safetensors"
                ),
                "software": _software_versions(),
                "common_evaluation_applied_during_generation": False,
            },
            overwrite=args.overwrite,
        )
        result["final_count"] = len(final_rows)
        result["native_reported_count"] = len(native_reported_rows)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--esm-model-dir", type=Path, required=True)
    parser.add_argument("--classifier-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("generate", "score", "all"), default="all")
    parser.add_argument("--raw-count", type=int, default=30000)
    parser.add_argument("--final-count", type=int, default=3000)
    parser.add_argument("--native-reported-count", type=int, default=9)
    parser.add_argument("--generation-batch-size", type=int, default=50)
    parser.add_argument("--scoring-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generation-max-length", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--min-peptide-length", type=int, default=10)
    parser.add_argument("--max-peptide-length", type=int, default=30)
    parser.add_argument("--embedding-length", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_pipeline(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
