"""Run the frozen esAMPMIC ProtT5 encoder and ensemble regressors."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


LOGGER = logging.getLogger(__name__)
CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAXIMUM_LENGTH = 40
EMBEDDING_SIZE = 1024
MODEL_FILENAMES = {
    "cnn": "T5_Three_CNN_40.h5",
    "bilstm": "T5_Three_Bi_40.h5",
    "multibranch": "T5_Three_MB_40.h5",
}
STRAINS = ("SA", "EC", "PA")


def read_sequences(path: Path) -> List[str]:
    """Read and validate the sequence column used by both subprocess stages."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"{path} is missing the required 'sequence' column.")
        sequences = [str(row["sequence"]).strip().upper() for row in reader]
    if not sequences:
        raise ValueError(f"No sequences were found in {path}.")
    for sequence in sequences:
        if not sequence or len(sequence) > MAXIMUM_LENGTH:
            raise ValueError(
                f"esAMPMIC requires non-empty sequences of at most {MAXIMUM_LENGTH} aa."
            )
        invalid = sorted(set(sequence).difference(CANONICAL_AMINO_ACIDS))
        if invalid:
            raise ValueError(
                f"Sequence {sequence!r} contains unsupported residues: {invalid}."
            )
    return sequences


def embed_sequences(
    sequences: Sequence[str],
    *,
    model_dir: Path,
    output_path: Path,
    batch_size: int,
    device_name: str,
) -> None:
    """Encode peptides as zero-padded 40 x 1024 ProtT5 residue embeddings."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    requested_device = device_name.lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for ProtT5, but no CUDA device is available.")

    tokenizer = T5Tokenizer.from_pretrained(str(model_dir), do_lower_case=False)
    model = T5EncoderModel.from_pretrained(str(model_dir))
    model = model.to(device)
    if device.type == "cpu":
        model = model.float()
    model.eval()

    embeddings = np.zeros(
        (len(sequences), MAXIMUM_LENGTH, EMBEDDING_SIZE),
        dtype=np.float32,
    )
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = list(sequences[start : start + batch_size])
            spaced = [" ".join(sequence) for sequence in batch]
            encoded = tokenizer.batch_encode_plus(
                spaced,
                add_special_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
            for offset, sequence in enumerate(batch):
                residue_embedding = output[offset, : len(sequence), :].float().cpu().numpy()
                if residue_embedding.shape != (len(sequence), EMBEDDING_SIZE):
                    raise RuntimeError(
                        "ProtT5 produced an unexpected residue embedding shape: "
                        f"{residue_embedding.shape}."
                    )
                embeddings[start + offset, : len(sequence), :] = residue_embedding
            LOGGER.info(
                "ProtT5 encoded %d/%d sequences",
                min(start + len(batch), len(sequences)),
                len(sequences),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        np.save(handle, embeddings, allow_pickle=False)
    temporary_path.replace(output_path)


def _r_squared(y_true, y_pred):
    """Compatibility metric required when deserializing the MBM HDF5 model."""

    import tensorflow.keras.backend as keras_backend

    residual = keras_backend.sum(keras_backend.square(y_true - y_pred))
    total = keras_backend.sum(
        keras_backend.square(y_true - keras_backend.mean(y_true))
    )
    return 1 - residual / (total + keras_backend.epsilon())


def _load_genome_vectors(data_dir: Path) -> Dict[str, np.ndarray]:
    """Load the constant 84-dimensional genome vector for each target strain."""

    import pandas as pd

    vectors: Dict[str, np.ndarray] = {}
    for strain in STRAINS:
        table_path = data_dir / f"{strain}_X_test_40.csv"
        table = pd.read_csv(table_path)
        genome = table.iloc[:, 250:-12]
        if genome.shape[1] != 84:
            raise ValueError(
                f"Expected 84 genome features in {table_path}; found {genome.shape[1]}."
            )
        if int(genome.nunique(dropna=False).max()) != 1:
            raise ValueError(f"Genome features are not constant within {table_path}.")
        vectors[strain] = genome.iloc[0].to_numpy(dtype=np.float32)
    return vectors


def predict_mic(
    sequences: Sequence[str],
    embeddings_path: Path,
    *,
    esampmic_root: Path,
    output_path: Path,
    batch_size: int,
) -> None:
    """Apply the published 0.3/0.4/0.3 ensemble and return MIC in micromolar."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    import tensorflow as tf

    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(sequences), MAXIMUM_LENGTH, EMBEDDING_SIZE)
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected embeddings with shape {expected_shape}; found {embeddings.shape}."
        )

    model_dir = esampmic_root / "model_max_40"
    models = {
        name: tf.keras.models.load_model(
            model_dir / filename,
            custom_objects={"r_squared": _r_squared},
            compile=False,
        )
        for name, filename in MODEL_FILENAMES.items()
    }
    genome_vectors = _load_genome_vectors(esampmic_root / "data")
    predictions: Dict[str, np.ndarray] = {}
    embedding_array = np.asarray(embeddings, dtype=np.float32)
    cnn_input = embedding_array[..., np.newaxis]
    for strain in STRAINS:
        genome = np.repeat(
            genome_vectors[strain][np.newaxis, :],
            len(sequences),
            axis=0,
        )
        cnn = models["cnn"].predict(
            [cnn_input, genome], batch_size=batch_size, verbose=0
        ).reshape(-1)
        bilstm = models["bilstm"].predict(
            [embedding_array, genome], batch_size=batch_size, verbose=0
        ).reshape(-1)
        multibranch = models["multibranch"].predict(
            [cnn_input, embedding_array, genome],
            batch_size=batch_size,
            verbose=0,
        ).reshape(-1)
        log10_mic = 0.3 * cnn + 0.4 * bilstm + 0.3 * multibranch
        predictions[strain] = np.power(
            10.0,
            log10_mic.astype(np.float64),
        )
        LOGGER.info("esAMPMIC completed strain %s", strain)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("sequence", "mic_sa_um", "mic_ec_um", "mic_pa_um"),
        )
        writer.writeheader()
        for index, sequence in enumerate(sequences):
            writer.writerow(
                {
                    "sequence": sequence,
                    "mic_sa_um": float(predictions["SA"][index]),
                    "mic_ec_um": float(predictions["EC"][index]),
                    "mic_pa_um": float(predictions["PA"][index]),
                }
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed = subparsers.add_parser("embed", help="Generate ProtT5 embeddings.")
    embed.add_argument("--input", type=Path, required=True)
    embed.add_argument("--model-dir", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    embed.add_argument("--batch-size", type=int, default=64)
    embed.add_argument("--device", default="auto")

    predict = subparsers.add_parser("predict", help="Run the three MIC regressors.")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--embeddings", type=Path, required=True)
    predict.add_argument("--esampmic-root", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--batch-size", type=int, default=64)
    return parser


def main() -> None:
    args = _parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    sequences = read_sequences(args.input)
    if args.command == "embed":
        embed_sequences(
            sequences,
            model_dir=args.model_dir.resolve(),
            output_path=args.output.resolve(),
            batch_size=args.batch_size,
            device_name=args.device,
        )
    elif args.command == "predict":
        predict_mic(
            sequences,
            args.embeddings.resolve(),
            esampmic_root=args.esampmic_root.resolve(),
            output_path=args.output.resolve(),
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
