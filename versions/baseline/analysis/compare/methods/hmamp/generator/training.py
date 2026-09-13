"""Train and sample the HMAMP reimplementation in a PyTorch environment."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .model import (
    HMAMPDiscriminator,
    HMAMPGenerator,
    decode_sequences,
    encode_sequences,
)


@dataclass(frozen=True)
class ArchitectureConfig:
    """HMAMP generator and discriminator dimensions."""

    generator_embedding_size: int = 300
    generator_hidden_size: int = 1024
    generator_layer_count: int = 2
    discriminator_embedding_size: int = 100
    discriminator_hidden_size: int = 300
    discriminator_layer_count: int = 2
    discriminator_dropout: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    """Training settings with paper defaults exposed for reproducibility."""

    seed: int = 0
    device: str = "cuda:0"
    maximum_length: int = 60
    pretrain_epochs: int = 10
    pretrain_batch_size: int = 64
    discriminator_pretrain_epochs: int = 15
    adversarial_epochs: int = 50
    generator_steps_per_epoch: int = 1000
    discriminator_steps_per_epoch: int = 20
    policy_batch_size: int = 32
    discriminator_batch_size: int = 64
    generator_learning_rate: float = 1e-5
    discriminator_learning_rate: float = 1e-5
    temperature: float = 1.0
    reference_slack: float = 1.05
    gradient_clip_norm: float = 5.0


@dataclass(frozen=True)
class CheckpointPaths:
    """Files produced by HMAMP training."""

    generator: Path
    mic_discriminator: Path
    hemo_discriminator: Path
    history: Path
    metadata: Path


def _read_sequences(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"HMAMP training data was not found: {path}")
    sequences = [
        line.strip().upper()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    sequences = [sequence for sequence in sequences if sequence]
    if not sequences:
        raise ValueError(f"HMAMP training data contains no sequences: {path}")
    return sequences


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"HMAMP requested {name}, but CUDA is not available.")
    return device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _build_models(
    architecture: ArchitectureConfig,
    device: torch.device,
) -> tuple[HMAMPGenerator, HMAMPDiscriminator, HMAMPDiscriminator]:
    generator = HMAMPGenerator(
        embedding_size=architecture.generator_embedding_size,
        hidden_size=architecture.generator_hidden_size,
        layer_count=architecture.generator_layer_count,
    ).to(device)
    discriminator_arguments = {
        "embedding_size": architecture.discriminator_embedding_size,
        "hidden_size": architecture.discriminator_hidden_size,
        "layer_count": architecture.discriminator_layer_count,
        "dropout": architecture.discriminator_dropout,
    }
    mic_discriminator = HMAMPDiscriminator(**discriminator_arguments).to(device)
    hemo_discriminator = HMAMPDiscriminator(**discriminator_arguments).to(device)
    return generator, mic_discriminator, hemo_discriminator


def _batch_indices(count: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(count))
    rng.shuffle(indices)
    return [
        indices[start : start + batch_size]
        for start in range(0, count, batch_size)
    ]


def _pretrain_generator(
    generator: HMAMPGenerator,
    sequences: Sequence[str],
    config: TrainingConfig,
    device: torch.device,
) -> list[float]:
    optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=config.generator_learning_rate,
        weight_decay=1e-5,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    rng = random.Random(config.seed)
    losses: list[float] = []
    generator.train()
    for _ in range(config.pretrain_epochs):
        epoch_losses: list[float] = []
        for indices in _batch_indices(len(sequences), config.pretrain_batch_size, rng):
            batch = [sequences[index] for index in indices]
            tokens, _ = encode_sequences(
                batch,
                device=device,
                include_boundaries=True,
            )
            inputs = tokens[:, :-1]
            targets = tokens[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            logits = generator(inputs)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), config.gradient_clip_norm)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)))
    return losses


def _sample_nonempty(
    generator: HMAMPGenerator,
    *,
    count: int,
    config: TrainingConfig,
    device: torch.device,
) -> list[str]:
    sequences: list[str] = []
    generator.eval()
    with torch.no_grad():
        while len(sequences) < count:
            batch = generator.sample(
                batch_size=min(config.policy_batch_size, count - len(sequences)),
                maximum_length=config.maximum_length,
                temperature=config.temperature,
                device=device,
            )
            sequences.extend(
                sequence
                for sequence in decode_sequences(batch.tokens, batch.lengths)
                if sequence
            )
    return sequences[:count]


def _train_discriminator_steps(
    discriminator: HMAMPDiscriminator,
    generator: HMAMPGenerator,
    positives: Sequence[str],
    *,
    steps: int,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    device: torch.device,
    rng: random.Random,
) -> float:
    criterion = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    discriminator.train()
    for _ in range(steps):
        positive_batch = [
            positives[rng.randrange(len(positives))]
            for _ in range(config.discriminator_batch_size)
        ]
        negative_batch = _sample_nonempty(
            generator,
            count=config.discriminator_batch_size,
            config=config,
            device=device,
        )
        sequences = [*positive_batch, *negative_batch]
        tokens, lengths = encode_sequences(
            sequences,
            device=device,
            include_boundaries=False,
        )
        targets = torch.cat(
            (
                torch.ones(len(positive_batch), device=device),
                torch.zeros(len(negative_batch), device=device),
            )
        )
        optimizer.zero_grad(set_to_none=True)
        logits = discriminator(tokens, lengths)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(discriminator.parameters(), config.gradient_clip_norm)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _policy_step(
    generator: HMAMPGenerator,
    mic_discriminator: HMAMPDiscriminator,
    hemo_discriminator: HMAMPDiscriminator,
    optimizer: torch.optim.Optimizer,
    *,
    config: TrainingConfig,
    device: torch.device,
) -> tuple[float, float, float, float]:
    generator.train()
    mic_discriminator.eval()
    hemo_discriminator.eval()
    batch = generator.sample(
        batch_size=config.policy_batch_size,
        maximum_length=config.maximum_length,
        temperature=config.temperature,
        device=device,
    )
    lengths = batch.lengths.clamp(min=1, max=batch.tokens.shape[1])
    with torch.no_grad():
        mic_logits = mic_discriminator(batch.tokens, lengths)
        hemo_logits = hemo_discriminator(batch.tokens, lengths)
        objective_losses = torch.stack(
            (
                nn.functional.softplus(-mic_logits),
                nn.functional.softplus(-hemo_logits),
            ),
            dim=1,
        )
        reference = (
            objective_losses.amax(dim=0) * config.reference_slack + 1e-6
        )
        margins = (reference[None, :] - objective_losses).clamp_min(1e-8)
        log_hypervolume = torch.log(margins).sum(dim=1)
        centered_reward = log_hypervolume - log_hypervolume.mean()
        reward_scale = centered_reward.std(unbiased=False).clamp_min(1e-6)
        normalized_reward = centered_reward / reward_scale
    optimizer.zero_grad(set_to_none=True)
    loss = -(normalized_reward * batch.log_probabilities).mean()
    loss.backward()
    nn.utils.clip_grad_norm_(generator.parameters(), config.gradient_clip_norm)
    optimizer.step()
    return (
        float(loss.detach().cpu()),
        float(objective_losses[:, 0].mean().cpu()),
        float(objective_losses[:, 1].mean().cpu()),
        float(log_hypervolume.mean().cpu()),
    )


def _checkpoint_paths(output_dir: Path) -> CheckpointPaths:
    return CheckpointPaths(
        generator=output_dir / "A_generator.pt",
        mic_discriminator=output_dir / "A_discriminator_mic.pt",
        hemo_discriminator=output_dir / "A_discriminator_hemo.pt",
        history=output_dir / "training_history.jsonl",
        metadata=output_dir / "training_metadata.json",
    )


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    architecture: ArchitectureConfig,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": asdict(architecture),
        },
        path,
    )


def train_hmamp(
    *,
    damp_path: Path,
    dmic_train_path: Path,
    dhemo_train_path: Path,
    checkpoint_dir: Path,
    architecture: ArchitectureConfig,
    config: TrainingConfig,
    overwrite: bool,
) -> CheckpointPaths:
    """Train the prior generator and hypervolume-driven two-objective HMAMP."""

    checkpoint_dir = checkpoint_dir.resolve()
    paths = _checkpoint_paths(checkpoint_dir)
    existing = [path for path in asdict(paths).values() if Path(path).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite HMAMP checkpoint: {existing[0]}")
    if config.reference_slack <= 1.0:
        raise ValueError("reference_slack must be greater than 1.")
    positive_integers = (
        config.maximum_length,
        config.pretrain_epochs,
        config.pretrain_batch_size,
        config.discriminator_pretrain_epochs,
        config.adversarial_epochs,
        config.generator_steps_per_epoch,
        config.discriminator_steps_per_epoch,
        config.policy_batch_size,
        config.discriminator_batch_size,
    )
    if any(value < 1 for value in positive_integers):
        raise ValueError("HMAMP training counts must be positive.")

    _set_seed(config.seed)
    device = _device(config.device)
    damp = _read_sequences(damp_path)
    dmic = _read_sequences(dmic_train_path)
    dhemo = _read_sequences(dhemo_train_path)
    generator, mic_discriminator, hemo_discriminator = _build_models(
        architecture,
        device,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_handle = paths.history.open("w", encoding="utf-8")
    try:
        pretrain_losses = _pretrain_generator(generator, damp, config, device)
        mic_optimizer = torch.optim.Adam(
            mic_discriminator.parameters(),
            lr=config.discriminator_learning_rate,
            weight_decay=1e-5,
        )
        hemo_optimizer = torch.optim.Adam(
            hemo_discriminator.parameters(),
            lr=config.discriminator_learning_rate,
            weight_decay=1e-5,
        )
        policy_optimizer = torch.optim.Adam(
            generator.parameters(),
            lr=config.generator_learning_rate,
            weight_decay=1e-5,
        )
        rng = random.Random(config.seed + 1)
        mic_pretrain_steps = config.discriminator_pretrain_epochs * math.ceil(
            len(dmic) / config.discriminator_batch_size
        )
        hemo_pretrain_steps = config.discriminator_pretrain_epochs * math.ceil(
            len(dhemo) / config.discriminator_batch_size
        )
        mic_pretrain_loss = _train_discriminator_steps(
            mic_discriminator,
            generator,
            dmic,
            steps=mic_pretrain_steps,
            optimizer=mic_optimizer,
            config=config,
            device=device,
            rng=rng,
        )
        hemo_pretrain_loss = _train_discriminator_steps(
            hemo_discriminator,
            generator,
            dhemo,
            steps=hemo_pretrain_steps,
            optimizer=hemo_optimizer,
            config=config,
            device=device,
            rng=rng,
        )
        history_handle.write(
            json.dumps(
                {
                    "stage": "pretraining",
                    "generator_epoch_losses": pretrain_losses,
                    "mic_discriminator_loss": mic_pretrain_loss,
                    "hemo_discriminator_loss": hemo_pretrain_loss,
                },
                allow_nan=False,
            )
            + "\n"
        )
        history_handle.flush()

        for epoch in range(config.adversarial_epochs):
            policy_metrics = [
                _policy_step(
                    generator,
                    mic_discriminator,
                    hemo_discriminator,
                    policy_optimizer,
                    config=config,
                    device=device,
                )
                for _ in range(config.generator_steps_per_epoch)
            ]
            mic_loss = _train_discriminator_steps(
                mic_discriminator,
                generator,
                dmic,
                steps=config.discriminator_steps_per_epoch,
                optimizer=mic_optimizer,
                config=config,
                device=device,
                rng=rng,
            )
            hemo_loss = _train_discriminator_steps(
                hemo_discriminator,
                generator,
                dhemo,
                steps=config.discriminator_steps_per_epoch,
                optimizer=hemo_optimizer,
                config=config,
                device=device,
                rng=rng,
            )
            means = np.mean(np.asarray(policy_metrics), axis=0)
            history_handle.write(
                json.dumps(
                    {
                        "stage": "adversarial",
                        "epoch": epoch + 1,
                        "policy_loss": float(means[0]),
                        "mean_mic_objective_loss": float(means[1]),
                        "mean_hemo_objective_loss": float(means[2]),
                        "mean_log_hypervolume": float(means[3]),
                        "mic_discriminator_loss": mic_loss,
                        "hemo_discriminator_loss": hemo_loss,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            history_handle.flush()
            _save_checkpoint(paths.generator, generator, architecture)
            _save_checkpoint(paths.mic_discriminator, mic_discriminator, architecture)
            _save_checkpoint(paths.hemo_discriminator, hemo_discriminator, architecture)
    finally:
        history_handle.close()

    metadata = {
        "method": "HMAMP",
        "implementation": (
            "Modern PyTorch reproduction of the released LSTM/BiGRU architecture "
            "and the paper's hypervolume-weighted policy-gradient objective."
        ),
        "architecture": asdict(architecture),
        "training": asdict(config),
        "data": {
            "damp": str(damp_path.resolve()),
            "dmic_train": str(dmic_train_path.resolve()),
            "dhemo_train": str(dhemo_train_path.resolve()),
        },
        "software": {
            "python_torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
        },
    }
    with paths.metadata.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return paths


def load_trained_models(
    checkpoint_dir: Path,
    *,
    device_name: str,
) -> tuple[HMAMPGenerator, HMAMPDiscriminator, HMAMPDiscriminator, torch.device]:
    """Load the three HMAMP checkpoints produced by :func:`train_hmamp`."""

    paths = _checkpoint_paths(checkpoint_dir.resolve())
    for path in (paths.generator, paths.mic_discriminator, paths.hemo_discriminator):
        if not path.is_file():
            raise FileNotFoundError(f"HMAMP checkpoint was not found: {path}")
    device = _device(device_name)
    generator_payload = torch.load(
        paths.generator,
        map_location=device,
        weights_only=True,
    )
    architecture = ArchitectureConfig(**generator_payload["architecture"])
    generator, mic_discriminator, hemo_discriminator = _build_models(
        architecture,
        device,
    )
    generator.load_state_dict(generator_payload["state_dict"])
    mic_payload = torch.load(
        paths.mic_discriminator,
        map_location=device,
        weights_only=True,
    )
    hemo_payload = torch.load(
        paths.hemo_discriminator,
        map_location=device,
        weights_only=True,
    )
    mic_discriminator.load_state_dict(mic_payload["state_dict"])
    hemo_discriminator.load_state_dict(hemo_payload["state_dict"])
    generator.eval()
    mic_discriminator.eval()
    hemo_discriminator.eval()
    return generator, mic_discriminator, hemo_discriminator, device


__all__ = [
    "ArchitectureConfig",
    "CheckpointPaths",
    "TrainingConfig",
    "load_trained_models",
    "train_hmamp",
]
