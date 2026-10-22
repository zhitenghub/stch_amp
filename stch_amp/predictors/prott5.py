"""Frozen ProtT5 embeddings and input VJPs across the two project environments.

The worker owns PyTorch/CUDA; TensorFlow owns the MIC heads and VAE. Forward
calls keep no activation graph. VJPs recompute bounded microbatches in eval mode,
so graph lifetimes do not depend on TensorFlow callback/thread scheduling.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
from pathlib import Path
import pickle
import socket
import struct
import subprocess
import threading
import traceback

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_CLIENTS: dict[tuple, "ProtT5Client"] = {}
_CLIENT_LOCK = threading.RLock()


def _receive(stream: socket.socket):
    def read(count):
        chunks = []
        while count:
            block = stream.recv(count)
            if not block:
                raise EOFError("ProtT5 worker disconnected")
            chunks.append(block)
            count -= len(block)
        return b"".join(chunks)
    size = struct.unpack("!Q", read(8))[0]
    if size > 512 * 1024**2:
        raise ValueError("ProtT5 message exceeds the bounded local protocol")
    return pickle.loads(read(size))


def _send(stream: socket.socket, message):
    payload = pickle.dumps(message, protocol=4)
    stream.sendall(struct.pack("!Q", len(payload)) + payload)


class ProtT5Client:
    def __init__(self, settings: dict, device: str):
        self.settings = dict(settings)
        self.device = device
        self.lock = threading.RLock()
        self.closed = False
        parent, child = socket.socketpair()
        self.stream = parent
        python = Path(settings["python_executable"])
        if not python.is_file():
            raise FileNotFoundError(f"ProtT5 worker Python is missing: {python}")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=device,
                           LD_LIBRARY_PATH="", PYTHONDONTWRITEBYTECODE="1")
        environment.setdefault("OMP_NUM_THREADS", "2")
        try:
            self.process = subprocess.Popen(
                [str(python), str(Path(__file__).resolve()), "--worker-fd", str(child.fileno())],
                pass_fds=(child.fileno(),), env=environment,
            )
        finally:
            child.close()
        self.info = self.request("initialize", settings=settings)
        atexit.register(self.close)

    def request(self, operation: str, **values):
        with self.lock:
            if self.closed:
                raise RuntimeError("ProtT5 client has been closed")
            _send(self.stream, {"operation": operation, **values})
            response = _receive(self.stream)
            if "error" in response:
                raise RuntimeError(f"ProtT5 {operation} failed:\n{response['error']}")
            return response["result"]

    def embeddings(self, probabilities, lengths):
        return self.request("forward", probabilities=np.asarray(probabilities, np.float32),
                            lengths=np.asarray(lengths, np.int32))

    def vjp(self, probabilities, lengths, upstream):
        return self.request("vjp", probabilities=np.asarray(probabilities, np.float32),
                            lengths=np.asarray(lengths, np.int32),
                            upstream=np.asarray(upstream, np.float32))

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.stream.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)


def get_client(settings: dict, device: str) -> ProtT5Client:
    key = (json.dumps(settings, sort_keys=True), device)
    with _CLIENT_LOCK:
        if key not in _CLIENTS or _CLIENTS[key].closed:
            _CLIENTS[key] = ProtT5Client(settings, device)
        return _CLIENTS[key]


def tensorflow_embeddings(client: ProtT5Client, probabilities, lengths):
    """Explicit first-order gradient; transfers never implicitly bridge autograd."""
    import tensorflow as tf
    from stch_amp.sequence.fasta_utils import AMINO_ACIDS as project_alphabet
    if "".join(project_alphabet) != AMINO_ACIDS:
        raise ValueError("Project and ProtT5 amino-acid index order differ")

    @tf.custom_gradient
    def encode(values, sizes):
        result = tf.py_function(client.embeddings, [values, sizes], Tout=tf.float32)
        result.set_shape([None, 40, 1024])

        def gradient(upstream):
            grad = tf.py_function(client.vjp, [values, sizes, upstream], Tout=tf.float32)
            grad.set_shape(values.shape)
            return grad, None
        return result, gradient
    return encode(probabilities, lengths)


class EmbeddingStore:
    """Memory-mapped fixed sequence features used only for head training."""

    def __init__(self, path: Path, sequences: list[str]):
        self.values = np.load(path, mmap_mode="r", allow_pickle=False)
        self.indices = {sequence: index for index, sequence in enumerate(sequences)}
        if len(self.indices) != len(sequences) or self.values.shape != (len(sequences), 40, 1024):
            raise ValueError("ProtT5 embedding store and sequence manifest differ")

    def lookup(self, sequences):
        return np.asarray(self.values[[self.indices[s] for s in sequences]], np.float32)

    def __deepcopy__(self, memo):
        # pandas copies frame attrs for every batch. The store is immutable;
        # copying the memory map would materialize the entire feature cache.
        return self


def prepare_embedding_store(directory: Path, sequences: list[str], settings: dict) -> EmbeddingStore:
    from concurrent.futures import ThreadPoolExecutor
    from stch_amp.config_io import file_digest, read_json, write_json
    from stch_amp.sequence.fasta_utils import encode_sequences

    directory.mkdir(parents=True, exist_ok=True)
    signature = {"sequences": sequences, "settings": settings,
                 "checkpoint_sha256": file_digest(Path(settings["model_path"]) / "pytorch_model.bin")}
    manifest = directory / "manifest.json"
    values_path = directory / "embeddings.npy"
    complete = directory / "completed.json"
    if manifest.exists() and read_json(manifest) != signature:
        raise ValueError("ProtT5 embedding inputs changed; use a fresh output directory")
    write_json(manifest, signature)
    if complete.exists():
        if read_json(complete)["sha256"] != file_digest(values_path):
            raise ValueError("ProtT5 embedding cache changed")
        return EmbeddingStore(values_path, sequences)
    values = np.lib.format.open_memmap(values_path, mode="w+", dtype=np.float16,
                                      shape=(len(sequences), 40, 1024))
    devices = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]
    clients = [get_client(settings, device) for device in devices]
    # Assign each persistent worker sequential chunks; the two GPUs work independently.
    chunks = list(range(0, len(sequences), 128))
    def encode(client, assigned):
        for start in assigned:
            batch = sequences[start:start + 128]
            tokens = encode_sequences(batch, 40)
            probabilities = np.eye(21, dtype=np.float32)[tokens]
            embeddings = client.embeddings(probabilities, np.asarray([len(s) for s in batch]))
            if not np.isfinite(embeddings).all():
                raise RuntimeError("Non-finite cached ProtT5 embeddings")
            values[start:start + len(batch)] = embeddings
    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        futures = [pool.submit(encode, client, chunks[i::len(clients)]) for i, client in enumerate(clients)]
        for future in futures:
            future.result()
    values.flush()
    write_json(complete, {"sha256": file_digest(values_path), "sequences": len(sequences),
                          "worker_versions": [client.info for client in clients]})
    for client in clients:
        client.close()
    return EmbeddingStore(values_path, sequences)


def build_mic_head(
    species_count: int, dense_units: int = 128, dropout: float = .1,
    transformer_blocks: int = 3, num_heads: int = 4,
    feed_forward_dim: int = 2048, species_embedding_dim: int = 16,
):
    from tensorflow import keras
    from stch_amp.predictors.property_model import LengthMask
    from stch_amp.vae.seq_vae import TransformerBlock

    embeddings = keras.Input((40, 1024), name="prott5_residue_embeddings")
    lengths = keras.Input((), dtype="int32", name="sequence_lengths")
    species = keras.Input((), dtype="int32", name="species_index")
    mask = LengthMask(40, name="mic_length_mask")(lengths)
    states = embeddings
    for index in range(transformer_blocks):
        states = TransformerBlock(
            1024, num_heads, feed_forward_dim, dropout,
            name=f"mic_transformer_{index + 1}",
        )(states, mask=mask)
    states = keras.layers.LayerNormalization(
        epsilon=1e-6, name="mic_sequence_features",
    )(states)
    strain = keras.layers.Embedding(
        species_count, species_embedding_dim, name="mic_species_embedding",
    )(species)
    query = keras.layers.Dense(1024, name="mic_species_query")(strain)
    query = keras.layers.Reshape((1, 1024))(query)
    pooled = keras.layers.Attention(use_scale=True, name="mic_pooling")(
        [query, states], mask=[None, mask],
    )
    pooled = keras.layers.Reshape((1024,))(pooled)
    combined = keras.layers.Concatenate()([pooled, strain])
    combined = keras.layers.Dense(dense_units, activation="gelu", name="mic_dense")(combined)
    combined = keras.layers.Dropout(dropout, name="mic_dropout")(combined)
    output = keras.layers.Dense(1, name="standardized_log10_mic")(combined)
    return keras.Model([embeddings, lengths, species], output, name="prott5_mic_head")


def _attach_lora(model, rank: int, alpha: float):
    """Standard zero-initialized Q/V LoRA; no extra framework dependency."""
    import math
    import torch
    from torch.nn import functional as F
    if rank < 1 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")

    class LowRankLinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            for weight in base.parameters():
                weight.requires_grad_(False)
            self.lora_a = torch.nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.lora_b = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            torch.nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, values):
            delta = F.linear(F.linear(values.float(), self.lora_a), self.lora_b)
            return self.base(values) + (delta * (alpha / rank)).to(values.dtype)

    layers = {}
    for name, module in list(model.named_modules()):
        if name.endswith("SelfAttention.q") or name.endswith("SelfAttention.v"):
            parent_name, field = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            layer = LowRankLinear(module)
            setattr(parent, field, layer)
            layers[name] = layer
    if len(layers) != 2 * model.config.num_layers:
        raise ValueError("LoRA did not attach to all encoder Q/V projections")
    return layers


def _serve(fd: int):
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    torch.set_num_threads(2)
    stream = socket.socket(fileno=fd)
    model = embedding = eos = pad = settings = None
    lora_layers = {}
    lora_training = False
    lora_optimizer = None
    try:
        while True:
            try:
                message = _receive(stream)
            except EOFError:
                return
            try:
                operation = message["operation"]
                if operation == "initialize":
                    settings = message["settings"]
                    torch.manual_seed(7)
                    torch.set_float32_matmul_precision(settings.get("matmul_precision", "highest"))
                    tokenizer = T5Tokenizer.from_pretrained(settings["model_path"], do_lower_case=False)
                    tokens = [tokenizer.encode(a, add_special_tokens=False) for a in AMINO_ACIDS]
                    if any(len(ids) != 1 for ids in tokens):
                        raise ValueError("Each canonical amino acid must map to one ProtT5 token")
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    dtype = {"float16": torch.float16, "float32": torch.float32}[settings.get("dtype", "float16")]
                    model = T5EncoderModel.from_pretrained(settings["model_path"]).to(device=device, dtype=dtype).eval()
                    for weight in model.parameters():
                        weight.requires_grad_(False)
                    if settings.get("lora"):
                        record = settings["lora"]
                        import hashlib
                        adapter_path = Path(record["path"])
                        if hashlib.sha256(adapter_path.read_bytes()).hexdigest() != record["sha256"]:
                            raise ValueError("LoRA adapter changed after training")
                        lora_layers = _attach_lora(model, int(record["rank"]), float(record["alpha"]))
                        with np.load(adapter_path, allow_pickle=False) as saved:
                            expected = {name + suffix for name in lora_layers for suffix in (".a", ".b")}
                            if set(saved.files) != expected:
                                raise ValueError("LoRA checkpoint has missing or unexpected projections")
                            with torch.no_grad():
                                for name, layer in lora_layers.items():
                                    layer.lora_a.copy_(torch.as_tensor(saved[name + ".a"], device=device))
                                    layer.lora_b.copy_(torch.as_tensor(saved[name + ".b"], device=device))
                        for layer in lora_layers.values():
                            layer.lora_a.requires_grad_(False); layer.lora_b.requires_grad_(False)
                    ids = torch.tensor([tokenizer.pad_token_id] + [x[0] for x in tokens], device=device)
                    embedding = model.get_input_embeddings()(ids).detach()
                    eos = model.get_input_embeddings()(torch.tensor(tokenizer.eos_token_id, device=device)).detach()
                    pad = embedding[0]
                    result = {"parameters": sum(p.numel() for p in model.parameters()),
                              "device": device, "dtype": str(dtype), "torch": str(torch.__version__),
                              "matmul_precision": torch.get_float32_matmul_precision()}
                elif operation == "stats":
                    result = {"peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0}
                elif operation == "train_lora":
                    if lora_layers:
                        raise ValueError("Worker already has LoRA projections")
                    lora_layers = _attach_lora(model, int(message["rank"]), float(message["alpha"]))
                    parameters = [p for layer in lora_layers.values() for p in (layer.lora_a, layer.lora_b)]
                    lora_optimizer = torch.optim.Adam(parameters, lr=float(message["learning_rate"]))
                    lora_training = True
                    result = {"trainable_parameters": sum(p.numel() for p in parameters), "layers": len(lora_layers)}
                elif operation == "lora_step":
                    if not lora_training:
                        raise ValueError("LoRA training is not enabled")
                    parameters = [p for layer in lora_layers.values() for p in (layer.lora_a, layer.lora_b)]
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                        raise RuntimeError("Missing or non-finite LoRA gradients")
                    for p in parameters:
                        p.grad.div_(1024.)
                    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
                    lora_optimizer.step(); lora_optimizer.zero_grad(set_to_none=True)
                    result = {"gradient_norm": float(norm)}
                elif operation == "save_lora":
                    arrays = {name + suffix: p.detach().cpu().numpy() for name, layer in lora_layers.items()
                              for suffix, p in ((".a", layer.lora_a), (".b", layer.lora_b))}
                    with Path(message["path"]).open("wb") as handle:
                        np.savez_compressed(handle, **arrays)
                    result = {"saved": len(arrays)}
                elif operation in {"forward", "vjp"}:
                    values = np.asarray(message["probabilities"], np.float32)
                    lengths = np.asarray(message["lengths"], np.int32)
                    if values.ndim != 3 or values.shape[1:] != (40, 21) or lengths.shape != (len(values),):
                        raise ValueError("Expected amino-acid probabilities [N,40,21] and lengths [N]")
                    if not np.isfinite(values).all() or (lengths < 1).any() or (lengths > 40).any():
                        raise ValueError("Invalid ProtT5 values or lengths")
                    count = len(values)
                    result = np.empty((count, 40, 21) if operation == "vjp" else (count, 40, 1024), np.float32)
                    microbatch = int(settings.get("microbatch", 8))
                    if microbatch < 1:
                        raise ValueError("ProtT5 microbatch must be positive")
                    for start in range(0, count, microbatch):
                        stop = min(start + microbatch, count)
                        p = torch.tensor(values[start:stop], device=embedding.device, requires_grad=operation == "vjp")
                        sizes = torch.tensor(lengths[start:stop], device=embedding.device)
                        valid = torch.arange(40, device=embedding.device)[None, :] < sizes[:, None]
                        inputs = p.to(embedding.dtype) @ embedding
                        inputs = torch.where(valid[..., None], inputs, pad)
                        inputs = torch.cat((inputs, pad.expand(len(p), 1, -1)), dim=1)
                        positions = torch.arange(41, device=embedding.device)[None, :]
                        inputs = torch.where((positions == sizes[:, None])[..., None], eos, inputs)
                        attention = positions <= sizes[:, None]
                        with torch.set_grad_enabled(operation == "vjp"):
                            # Input construction above must also belong to the VJP graph.
                            output = model(inputs_embeds=inputs, attention_mask=attention).last_hidden_state[:, :40]
                            output = (output * valid[..., None]).float()
                            if operation == "vjp":
                                upstream = torch.tensor(message["upstream"][start:stop], device=embedding.device)
                                # Protect small TensorFlow upstreams from FP16 underflow.
                                if lora_training:
                                    torch.autograd.backward(output, grad_tensors=upstream * 1024)
                                    grad = p.grad / 1024
                                else:
                                    grad = torch.autograd.grad(output, p, grad_outputs=upstream * 1024)[0] / 1024
                                block = grad.detach().cpu().numpy()
                            else:
                                block = output.cpu().numpy()
                        if not np.isfinite(block).all():
                            raise RuntimeError("ProtT5 produced non-finite embeddings or gradients")
                        result[start:stop] = block
                else:
                    raise ValueError(f"Unknown ProtT5 operation: {operation}")
                _send(stream, {"result": result})
            except Exception:
                _send(stream, {"error": traceback.format_exc()})
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-fd", type=int, required=True)
    _serve(parser.parse_args().worker_fd)
