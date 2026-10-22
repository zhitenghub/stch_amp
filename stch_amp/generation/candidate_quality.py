"""Quality rules for generated MIC/HC50 candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CandidateQualityConfig:
    """Broad two-property thresholds plus uncertainty and support checks."""

    max_robust_broad_log10_mic: float = math.log10(10.0)
    max_broad_log10_mic_uncertainty: float | None = None
    min_robust_hc50_um: float = 100.0
    max_mic_ood_penalty: float | None = 0.25
    max_hc50_ood_penalty: float | None = 0.25
    near_log10_mic_margin: float = 0.25
    near_log10_hc50_margin: float = 0.30

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_robust_broad_log10_mic):
            raise ValueError("MIC threshold must be finite.")
        if (
            not math.isfinite(self.min_robust_hc50_um)
            or self.min_robust_hc50_um <= 0.0
        ):
            raise ValueError("HC50 threshold must be positive and finite.")
        for name in ("near_log10_mic_margin", "near_log10_hc50_margin"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        uncertainty = self.max_broad_log10_mic_uncertainty
        if uncertainty is not None and (
            not math.isfinite(uncertainty) or uncertainty < 0.0
        ):
            raise ValueError(
                "MIC uncertainty threshold must be finite and non-negative."
            )
        for name in ("max_mic_ood_penalty", "max_hc50_ood_penalty"):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(value) or value < 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and non-negative when set."
                )


def _validated_objectives(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if not np.all(np.isfinite(array)):
        raise ValueError("objectives contain a non-finite value.")
    return array


def property_quality_mask(
    objectives: np.ndarray,
    config: CandidateQualityConfig | None = None,
    *,
    records: Sequence[Mapping[str, object]] | None = None,
) -> np.ndarray:
    """Accept one strict target plus both properties within broad margins."""

    config = config or CandidateQualityConfig()
    values = _validated_objectives(objectives)
    if records is not None:
        if len(records) != len(values):
            raise ValueError("records must have one entry per objective row.")
        robust_values: list[tuple[float, float]] = []
        for record in records:
            try:
                mic = float(record["robust_broad_log10_mic"])
                negative_hc50 = -float(record["robust_log10_hc50"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Quality records require robust MIC and HC50 predictions."
                ) from exc
            robust_values.append((mic, negative_hc50))
        values = _validated_objectives(
            np.asarray(robust_values, dtype=np.float64)
        )
    thresholds = np.asarray(
        [
            config.max_robust_broad_log10_mic,
            -math.log10(config.min_robust_hc50_um),
        ],
        dtype=np.float64,
    )
    margins = np.asarray(
        [config.near_log10_mic_margin, config.near_log10_hc50_margin],
        dtype=np.float64,
    )
    passed = values <= thresholds
    passed[:, 1] = values[:, 1] < thresholds[1]
    near = values <= thresholds + margins
    return np.all(near, axis=1) & np.any(passed, axis=1)


def mic_uncertainty_quality_mask(
    records: Sequence[Mapping[str, object]],
    config: CandidateQualityConfig | None = None,
) -> np.ndarray:
    """Check MIC ensemble uncertainty without making it a third objective."""

    config = config or CandidateQualityConfig()
    threshold = config.max_broad_log10_mic_uncertainty
    if threshold is None:
        return np.ones(len(records), dtype=bool)
    mask = np.zeros(len(records), dtype=bool)
    for index, record in enumerate(records):
        try:
            uncertainty = float(record["broad_log10_mic_uncertainty"])
        except (KeyError, TypeError, ValueError):
            continue
        mask[index] = bool(
            math.isfinite(uncertainty)
            and 0.0 <= uncertainty <= threshold
        )
    return mask


def ood_quality_mask(
    records: Sequence[Mapping[str, object]],
    config: CandidateQualityConfig | None = None,
) -> np.ndarray:
    """Check distance penalties from MIC and HC50 labeled support regions."""

    config = config or CandidateQualityConfig()
    thresholds = (
        ("mic_ood_penalty", config.max_mic_ood_penalty),
        ("hc50_ood_penalty", config.max_hc50_ood_penalty),
    )
    mask = np.ones(len(records), dtype=bool)
    for field_name, threshold in thresholds:
        if threshold is None:
            continue
        property_mask = np.zeros(len(records), dtype=bool)
        for index, record in enumerate(records):
            try:
                penalty = float(record[field_name])
            except (KeyError, TypeError, ValueError):
                continue
            property_mask[index] = bool(
                math.isfinite(penalty)
                and 0.0 <= penalty <= threshold
            )
        mask &= property_mask
    return mask


def candidate_quality_mask(
    objectives: np.ndarray,
    records: Sequence[Mapping[str, object]] | None = None,
    config: CandidateQualityConfig | None = None,
) -> np.ndarray:
    """Combine properties, uncertainty and labeled-support checks."""

    config = config or CandidateQualityConfig()
    values = _validated_objectives(objectives)
    aligned_records: Sequence[Mapping[str, object]] = (
        tuple({} for _ in range(len(values))) if records is None else records
    )
    if len(aligned_records) != len(values):
        raise ValueError("records must have one entry per objective row.")
    mask = property_quality_mask(
        values,
        config,
        records=aligned_records if records is not None else None,
    )
    mask &= mic_uncertainty_quality_mask(aligned_records, config)
    if records is not None:
        mask &= ood_quality_mask(aligned_records, config)
    return mask


def summarize_proposal_quality(
    objectives: np.ndarray,
    feasible: Sequence[bool] | np.ndarray,
    config: CandidateQualityConfig | None = None,
    *,
    records: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, float | int]:
    """Summarize quality while skipping unpredicted infeasible records."""

    values = _validated_objectives(objectives)
    feasible_mask = np.asarray(feasible, dtype=bool)
    if feasible_mask.shape != (len(values),):
        raise ValueError("feasible must have one value per objective row.")
    if records is not None and len(records) != len(values):
        raise ValueError("records must have one entry per objective row.")
    target = np.zeros(len(values), dtype=bool)
    if np.any(feasible_mask):
        feasible_records = (
            None
            if records is None
            else tuple(
                record
                for index, record in enumerate(records)
                if feasible_mask[index]
            )
        )
        target[feasible_mask] = candidate_quality_mask(
            values[feasible_mask],
            feasible_records,
            config,
        )
    target_count = int(np.count_nonzero(target))
    return {
        "proposal_count": len(values),
        "feasible_count": int(np.count_nonzero(feasible_mask)),
        "target_quality_count": target_count,
        "target_quality_fraction": (
            float(target_count / len(values)) if len(values) else 0.0
        ),
    }


__all__ = [
    "CandidateQualityConfig",
    "candidate_quality_mask",
    "mic_uncertainty_quality_mask",
    "ood_quality_mask",
    "property_quality_mask",
    "summarize_proposal_quality",
]
