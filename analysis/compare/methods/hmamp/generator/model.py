"""Modern PyTorch implementation of the released HMAMP network architecture."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .alphabet import HMAMP_TRAINING_ALPHABET


AMINO_ACIDS = HMAMP_TRAINING_ALPHABET
PAD_INDEX = 0
BOS_INDEX = 1
EOS_INDEX = 2
TOKEN_TO_INDEX = {
    residue: index + 3 for index, residue in enumerate(AMINO_ACIDS)
}
INDEX_TO_TOKEN = {index: token for token, index in TOKEN_TO_INDEX.items()}
VOCABULARY_SIZE = len(TOKEN_TO_INDEX) + 3


@dataclass(frozen=True)
class SampleBatch:
    """A sampled token batch and its differentiable sequence log probabilities."""

    tokens: torch.Tensor
    lengths: torch.Tensor
    log_probabilities: torch.Tensor


def encode_sequences(
    sequences: Sequence[str],
    *,
    device: torch.device,
    include_boundaries: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode sequences from the released HMAMP alphabet as a padded tensor."""

    if not sequences:
        raise ValueError("sequences must not be empty.")
    encoded: list[list[int]] = []
    for sequence in sequences:
        try:
            indices = [TOKEN_TO_INDEX[residue] for residue in sequence]
        except KeyError as error:
            raise ValueError(
                f"Sequence contains a residue outside the HMAMP alphabet: {sequence}"
            ) from error
        if include_boundaries:
            indices = [BOS_INDEX, *indices, EOS_INDEX]
        encoded.append(indices)
    lengths = torch.tensor([len(row) for row in encoded], device=device)
    maximum = int(lengths.max().item())
    tokens = torch.full(
        (len(encoded), maximum),
        PAD_INDEX,
        dtype=torch.long,
        device=device,
    )
    for index, row in enumerate(encoded):
        tokens[index, : len(row)] = torch.tensor(row, device=device)
    return tokens, lengths


def decode_sequences(tokens: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    """Decode sampled residue tokens, stopping before EOS or padding."""

    decoded: list[str] = []
    for row, raw_length in zip(tokens.detach().cpu(), lengths.detach().cpu()):
        residues: list[str] = []
        for token in row[: int(raw_length.item())].tolist():
            if token in {PAD_INDEX, EOS_INDEX}:
                break
            residue = INDEX_TO_TOKEN.get(int(token))
            if residue is not None:
                residues.append(residue)
        decoded.append("".join(residues))
    return decoded


class HMAMPGenerator(nn.Module):
    """Character LSTM generator matching the architecture reported by HMAMP."""

    def __init__(
        self,
        *,
        embedding_size: int = 300,
        hidden_size: int = 1024,
        layer_count: int = 2,
    ) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.layer_count = layer_count
        self.embedding = nn.Embedding(
            VOCABULARY_SIZE,
            embedding_size,
            padding_idx=PAD_INDEX,
        )
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            num_layers=layer_count,
            batch_first=True,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_size // 2, VOCABULARY_SIZE),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens)
        output, _ = self.lstm(embedded)
        return self.decoder(output)

    def sample(
        self,
        *,
        batch_size: int,
        maximum_length: int,
        temperature: float,
        device: torch.device,
        stopping_rule: str = "eos",
    ) -> SampleBatch:
        """Sample a batch while retaining log probabilities for REINFORCE."""

        if batch_size < 1 or maximum_length < 1 or temperature <= 0.0:
            raise ValueError("Sampling parameters must be positive.")
        if stopping_rule not in {"eos", "author_random_residue"}:
            raise ValueError(f"Unknown HMAMP stopping rule: {stopping_rule!r}")
        if stopping_rule == "author_random_residue" and maximum_length < 2:
            raise ValueError("Author sampling requires maximum_length >= 2.")
        current = torch.full(
            (batch_size, 1),
            BOS_INDEX,
            dtype=torch.long,
            device=device,
        )
        hidden = None
        stop_tokens = None
        sampling_length = maximum_length
        if stopping_rule == "author_random_residue":
            # Upstream picks a random prime and stopping residue per sequence.
            # The prime is input only; the stopping residue remains in output.
            pairs = [
                (random.choice(AMINO_ACIDS), random.choice(AMINO_ACIDS))
                for _ in range(batch_size)
            ]
            current = torch.tensor(
                [[TOKEN_TO_INDEX[prime]] for prime, _ in pairs], device=device
            )
            stop_tokens = torch.tensor(
                [TOKEN_TO_INDEX[stop] for _, stop in pairs], device=device
            )
            sampling_length = maximum_length - 1
        ended = torch.zeros(batch_size, dtype=torch.bool, device=device)
        lengths = torch.full(
            (batch_size,),
            sampling_length,
            dtype=torch.long,
            device=device,
        )
        sampled_tokens: list[torch.Tensor] = []
        log_probabilities = torch.zeros(batch_size, device=device)
        for position in range(sampling_length):
            embedded = self.embedding(current[:, -1:])
            output, hidden = self.lstm(embedded, hidden)
            logits = self.decoder(output[:, -1, :]) / temperature
            logits[:, PAD_INDEX] = -torch.inf
            logits[:, BOS_INDEX] = -torch.inf
            if stop_tokens is not None:
                # Upstream samples its 26-letter residue vocabulary, without EOS.
                logits[:, EOS_INDEX] = -torch.inf
            distribution = torch.distributions.Categorical(logits=logits)
            sampled = distribution.sample()
            active = ~ended
            log_probabilities = (
                log_probabilities + distribution.log_prob(sampled) * active
            )
            if stop_tokens is None:
                newly_ended = active & (sampled == EOS_INDEX)
                lengths[newly_ended] = position
            else:
                newly_ended = active & (sampled == stop_tokens)
                lengths[newly_ended] = position + 1
            ended = ended | newly_ended
            sampled_tokens.append(sampled)
            current = torch.cat((current, sampled[:, None]), dim=1)
            if bool(torch.all(ended)):
                break
        tokens = torch.stack(sampled_tokens, dim=1)
        return SampleBatch(
            tokens=tokens,
            lengths=lengths.clamp_max(tokens.shape[1]),
            log_probabilities=log_probabilities,
        )


class HMAMPDiscriminator(nn.Module):
    """Two-layer bidirectional GRU attribute discriminator from HMAMP."""

    def __init__(
        self,
        *,
        embedding_size: int = 100,
        hidden_size: int = 300,
        layer_count: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_count = layer_count
        self.embedding = nn.Embedding(
            VOCABULARY_SIZE,
            embedding_size,
            padding_idx=PAD_INDEX,
        )
        self.gru = nn.GRU(
            embedding_size,
            hidden_size,
            num_layers=layer_count,
            bidirectional=True,
            dropout=dropout if layer_count > 1 else 0.0,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.Linear(2 * layer_count * hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if torch.any(lengths < 1):
            raise ValueError(
                "Discriminator sequences must contain at least one residue."
            )
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        hidden = hidden.permute(1, 0, 2).contiguous()
        return self.output(hidden.view(tokens.shape[0], -1)).squeeze(1)


__all__ = [
    "AMINO_ACIDS",
    "BOS_INDEX",
    "EOS_INDEX",
    "HMAMPDiscriminator",
    "HMAMPGenerator",
    "PAD_INDEX",
    "SampleBatch",
    "decode_sequences",
    "encode_sequences",
]
