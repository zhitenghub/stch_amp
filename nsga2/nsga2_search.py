"""Dependency-free NSGA-II over discrete peptide sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from ..sequence.sequence_constraints import (
    ConstraintConfig,
    evaluate_sequence,
    random_feasible_sequence,
    repair_sequence,
)


class SequenceEvaluator(Protocol):
    """External frozen-property evaluator required by :class:`DiscreteNSGA2`."""

    def evaluate(
        self, sequences: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, Sequence[Any]]:
        """Return objectives[N,3], constraint_violation[N], and records[N]."""


@dataclass(frozen=True)
class NSGA2Config:
    population_size: int = 128
    generations: int = 10
    crossover_probability: float = 0.90
    mutation_probability: float = 0.85
    substitution_probability: float = 0.05
    insertion_probability: float = 0.25
    deletion_probability: float = 0.25
    seed: int = 2025
    constraint_tolerance: float = 1e-12
    offspring_attempts_per_candidate: int = 80
    archive_max_size: int | None = None
    show_progress: bool = False
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4.")
        if self.generations < 0:
            raise ValueError("generations cannot be negative.")
        for name in (
            "crossover_probability",
            "mutation_probability",
            "substitution_probability",
            "insertion_probability",
            "deletion_probability",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        if self.constraint_tolerance < 0.0:
            raise ValueError("constraint_tolerance cannot be negative.")
        if self.offspring_attempts_per_candidate <= 0:
            raise ValueError("offspring_attempts_per_candidate must be positive.")
        if self.archive_max_size is not None and self.archive_max_size <= 0:
            raise ValueError("archive_max_size must be positive when provided.")


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    population_size: int
    unique_count: int
    feasible_count: int
    pareto_size: int
    archive_size: int
    evaluations: int
    mean_constraint_violation: float
    objective_min: tuple[float, float, float]
    objective_median: tuple[float, float, float]


@dataclass(frozen=True)
class NSGA2Result:
    population: tuple[str, ...]
    objectives: np.ndarray
    constraint_violation: np.ndarray
    records: tuple[Any, ...]
    initial_population: tuple[str, ...]
    initial_objectives: np.ndarray
    initial_constraint_violation: np.ndarray
    initial_records: tuple[Any, ...]
    ranks: np.ndarray
    crowding_distance: np.ndarray
    pareto_sequences: tuple[str, ...]
    pareto_objectives: np.ndarray
    pareto_records: tuple[Any, ...]
    history: tuple[GenerationStats, ...]
    generations_completed: int
    evaluation_count: int
    evaluated_sequences: tuple[str, ...] = ()
    evaluated_objectives: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float64)
    )
    evaluated_constraint_violation: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    evaluated_records: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _CachedEvaluation:
    objectives: np.ndarray
    constraint_violation: float
    record: Any


def _dominates(
    left: int,
    right: int,
    objectives: np.ndarray,
    constraint_violation: np.ndarray,
    tolerance: float,
) -> bool:
    left_cv = float(constraint_violation[left])
    right_cv = float(constraint_violation[right])
    left_feasible = left_cv <= tolerance
    right_feasible = right_cv <= tolerance
    if left_feasible != right_feasible:
        return left_feasible
    if not left_feasible:
        return left_cv < right_cv - tolerance
    return bool(
        np.all(objectives[left] <= objectives[right])
        and np.any(objectives[left] < objectives[right])
    )


def fast_non_dominated_sort(
    objectives: np.ndarray,
    constraint_violation: np.ndarray | None = None,
    *,
    tolerance: float = 1e-12,
) -> list[np.ndarray]:
    """Return Deb-constrained non-dominated fronts for minimization."""

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("objectives must be a two-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives contain a non-finite value.")
    size = values.shape[0]
    if constraint_violation is None:
        violations = np.zeros(size, dtype=np.float64)
    else:
        violations = np.asarray(constraint_violation, dtype=np.float64).reshape(-1)
    if violations.shape != (size,):
        raise ValueError("constraint_violation must have one value per objective row.")
    if not np.all(np.isfinite(violations)):
        raise ValueError("constraint_violation contains a non-finite value.")
    violations = np.maximum(violations, 0.0)

    dominates_set: list[list[int]] = [[] for _ in range(size)]
    domination_count = np.zeros(size, dtype=np.int64)
    first_front: list[int] = []
    for left in range(size):
        for right in range(left + 1, size):
            if _dominates(left, right, values, violations, tolerance):
                dominates_set[left].append(right)
                domination_count[right] += 1
            elif _dominates(right, left, values, violations, tolerance):
                dominates_set[right].append(left)
                domination_count[left] += 1
        if domination_count[left] == 0:
            first_front.append(left)

    fronts: list[np.ndarray] = []
    current = first_front
    while current:
        fronts.append(np.asarray(current, dtype=np.int64))
        following: list[int] = []
        for left in current:
            for right in dominates_set[left]:
                domination_count[right] -= 1
                if domination_count[right] == 0:
                    following.append(right)
        current = following
    return fronts


def crowding_distance(objectives: np.ndarray, front: Sequence[int]) -> np.ndarray:
    """Return crowding distances aligned with indices in ``front``."""

    values = np.asarray(objectives, dtype=np.float64)
    indices = np.asarray(front, dtype=np.int64)
    count = len(indices)
    distances = np.zeros(count, dtype=np.float64)
    if count == 0:
        return distances
    if count <= 2:
        distances.fill(np.inf)
        return distances

    front_values = values[indices]
    for objective_index in range(values.shape[1]):
        order = np.argsort(front_values[:, objective_index], kind="mergesort")
        minimum = float(front_values[order[0], objective_index])
        maximum = float(front_values[order[-1], objective_index])
        if maximum - minimum <= 1e-15:
            continue
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        scale = maximum - minimum
        for position in range(1, count - 1):
            if np.isinf(distances[order[position]]):
                continue
            previous_value = front_values[order[position - 1], objective_index]
            following_value = front_values[order[position + 1], objective_index]
            distances[order[position]] += (following_value - previous_value) / scale
    return distances


def rank_and_crowding(
    objectives: np.ndarray,
    constraint_violation: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    fronts = fast_non_dominated_sort(
        objectives, constraint_violation, tolerance=tolerance
    )
    ranks = np.empty(len(objectives), dtype=np.int64)
    crowding = np.zeros(len(objectives), dtype=np.float64)
    for rank, front in enumerate(fronts):
        ranks[front] = rank
        crowding[front] = crowding_distance(objectives, front)
    return ranks, crowding, fronts


def segment_crossover(
    first: str, second: str, rng: np.random.Generator
) -> tuple[str, str]:
    """Exchange independently selected contiguous fragments between parents."""

    if not first or not second:
        return first, second
    first_start = int(rng.integers(0, len(first)))
    first_end = int(rng.integers(first_start + 1, len(first) + 1))
    second_start = int(rng.integers(0, len(second)))
    second_end = int(rng.integers(second_start + 1, len(second) + 1))
    child_one = first[:first_start] + second[second_start:second_end] + first[first_end:]
    child_two = second[:second_start] + first[first_start:first_end] + second[second_end:]
    return child_one, child_two


def mutate_sequence(
    sequence: str,
    rng: np.random.Generator,
    config: NSGA2Config,
    *,
    force_change: bool = False,
) -> str:
    """Apply residue replacement plus optional insertion and deletion."""

    residues = list(sequence)
    alphabet = tuple(config.constraints.alphabet)
    changed = False
    for index, residue in enumerate(tuple(residues)):
        if rng.random() < config.substitution_probability:
            alternatives = [candidate for candidate in alphabet if candidate != residue]
            residues[index] = str(rng.choice(alternatives))
            changed = True

    if rng.random() < config.insertion_probability:
        position = int(rng.integers(0, len(residues) + 1))
        residues.insert(position, str(rng.choice(alphabet)))
        changed = True
    if residues and rng.random() < config.deletion_probability:
        position = int(rng.integers(0, len(residues)))
        residues.pop(position)
        changed = True

    if force_change and not changed and residues:
        position = int(rng.integers(0, len(residues)))
        alternatives = [candidate for candidate in alphabet if candidate != residues[position]]
        residues[position] = str(rng.choice(alternatives))
    return "".join(residues)


class DiscreteNSGA2:
    """NSGA-II optimizer operating directly on amino-acid strings."""

    def __init__(
        self,
        evaluator: SequenceEvaluator,
        config: NSGA2Config | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config or NSGA2Config()
        self.rng = np.random.default_rng(self.config.seed)
        self._cache: dict[str, _CachedEvaluation] = {}

    def _feasible_candidate(self, sequence: str) -> str:
        repaired = repair_sequence(sequence, self.config.constraints, self.rng)
        if evaluate_sequence(repaired, self.config.constraints).feasible:
            return repaired
        return random_feasible_sequence(self.config.constraints, self.rng)

    def _parse_external_evaluation(
        self, result: Any, expected_size: int
    ) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...]]:
        if isinstance(result, Mapping):
            objectives = result["objectives"]
            violations = result["constraint_violation"]
            records = result["records"]
        elif all(
            hasattr(result, name)
            for name in ("objectives", "constraint_violation", "records")
        ):
            objectives = result.objectives
            violations = result.constraint_violation
            records = result.records
        else:
            try:
                objectives, violations, records = result
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "evaluator.evaluate must return objectives, "
                    "constraint_violation, and records."
                ) from exc

        objective_array = np.asarray(objectives, dtype=np.float64)
        if expected_size == 1 and objective_array.shape == (3,):
            objective_array = objective_array.reshape(1, 3)
        if objective_array.shape != (expected_size, 3):
            raise ValueError(
                "Evaluator objectives must have shape "
                f"({expected_size}, 3), got {objective_array.shape}."
            )
        violation_array = np.asarray(violations, dtype=np.float64).reshape(-1)
        if violation_array.shape != (expected_size,):
            raise ValueError(
                "Evaluator constraint_violation must have shape "
                f"({expected_size},), got {violation_array.shape}."
            )
        if not np.all(np.isfinite(objective_array)):
            raise ValueError("Evaluator returned non-finite objectives.")
        if not np.all(np.isfinite(violation_array)):
            raise ValueError("Evaluator returned non-finite constraint violations.")
        record_tuple = tuple(records)
        if len(record_tuple) != expected_size:
            raise ValueError("Evaluator returned the wrong number of records.")
        return objective_array, np.maximum(violation_array, 0.0), record_tuple

    def _evaluate(
        self, sequences: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...]]:
        if not sequences:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                (),
            )
        missing = list(
            dict.fromkeys(
                sequence for sequence in sequences if sequence not in self._cache
            )
        )
        if missing:
            result = self.evaluator.evaluate(missing)
            objectives, external_cv, records = self._parse_external_evaluation(
                result, len(missing)
            )
            for index, sequence in enumerate(missing):
                internal = evaluate_sequence(sequence, self.config.constraints)
                total_cv = float(external_cv[index] + internal.violation)
                self._cache[sequence] = _CachedEvaluation(
                    objectives=objectives[index].copy(),
                    constraint_violation=total_cv,
                    record=records[index],
                )

        objective_rows = np.stack(
            [self._cache[sequence].objectives for sequence in sequences]
        ).astype(np.float64)
        violations = np.asarray(
            [self._cache[sequence].constraint_violation for sequence in sequences],
            dtype=np.float64,
        )
        records = tuple(self._cache[sequence].record for sequence in sequences)
        return objective_rows, violations, records

    def _environmental_selection(
        self,
        sequences: Sequence[str],
        objectives: np.ndarray,
        violations: np.ndarray,
        target_size: int,
    ) -> np.ndarray:
        _, crowding, fronts = rank_and_crowding(
            objectives,
            violations,
            tolerance=self.config.constraint_tolerance,
        )
        chosen: list[int] = []
        for front in fronts:
            if len(chosen) + len(front) <= target_size:
                chosen.extend(front.tolist())
                continue
            required = target_size - len(chosen)
            tie_break = self.rng.random(len(front))
            order = sorted(
                range(len(front)),
                key=lambda position: (-crowding[front[position]], tie_break[position]),
            )
            chosen.extend(front[order[position]] for position in range(required))
            break
        return np.asarray(chosen, dtype=np.int64)

    def _tournament(
        self,
        ranks: np.ndarray,
        crowding: np.ndarray,
        violations: np.ndarray,
    ) -> int:
        left, right = self.rng.integers(0, len(ranks), size=2)
        left = int(left)
        right = int(right)
        tolerance = self.config.constraint_tolerance
        left_feasible = violations[left] <= tolerance
        right_feasible = violations[right] <= tolerance
        if left_feasible != right_feasible:
            return left if left_feasible else right
        if not left_feasible and violations[left] != violations[right]:
            return left if violations[left] < violations[right] else right
        if ranks[left] != ranks[right]:
            return left if ranks[left] < ranks[right] else right
        if crowding[left] != crowding[right]:
            return left if crowding[left] > crowding[right] else right
        return left if self.rng.random() < 0.5 else right

    def _offspring(
        self,
        population: Sequence[str],
        objectives: np.ndarray,
        violations: np.ndarray,
    ) -> list[str]:
        ranks, crowding, _ = rank_and_crowding(
            objectives,
            violations,
            tolerance=self.config.constraint_tolerance,
        )
        offspring: list[str] = []
        seen = set(population)
        attempts = 0
        maximum_attempts = (
            self.config.population_size
            * self.config.offspring_attempts_per_candidate
        )
        while len(offspring) < self.config.population_size and attempts < maximum_attempts:
            attempts += 1
            first = population[self._tournament(ranks, crowding, violations)]
            second = population[self._tournament(ranks, crowding, violations)]
            if self.rng.random() < self.config.crossover_probability:
                children = segment_crossover(first, second, self.rng)
            else:
                children = (first, second)
            for child in children:
                if self.rng.random() < self.config.mutation_probability:
                    child = mutate_sequence(child, self.rng, self.config)
                child = self._feasible_candidate(child)
                if child in seen:
                    child = mutate_sequence(
                        child, self.rng, self.config, force_change=True
                    )
                    child = self._feasible_candidate(child)
                if child in seen:
                    continue
                seen.add(child)
                offspring.append(child)
                if len(offspring) == self.config.population_size:
                    break

        while len(offspring) < self.config.population_size:
            candidate = random_feasible_sequence(self.config.constraints, self.rng)
            if candidate not in seen:
                seen.add(candidate)
                offspring.append(candidate)
        return offspring

    def _update_archive(
        self,
        archive: Sequence[str],
        candidates: Sequence[str],
    ) -> list[str]:
        combined = list(dict.fromkeys([*archive, *candidates]))
        objectives, violations, _ = self._evaluate(combined)
        feasible_indices = np.flatnonzero(
            violations <= self.config.constraint_tolerance
        )
        if not len(feasible_indices):
            return []
        feasible_objectives = objectives[feasible_indices]
        front = fast_non_dominated_sort(feasible_objectives)[0]
        selected = feasible_indices[front]
        if (
            self.config.archive_max_size is not None
            and len(selected) > self.config.archive_max_size
        ):
            distances = crowding_distance(objectives, selected)
            order = np.argsort(-distances, kind="mergesort")
            selected = selected[order[: self.config.archive_max_size]]
        return [combined[index] for index in selected]

    def _stats(
        self,
        generation: int,
        population: Sequence[str],
        objectives: np.ndarray,
        violations: np.ndarray,
        archive: Sequence[str],
    ) -> GenerationStats:
        feasible = violations <= self.config.constraint_tolerance
        values = objectives[feasible] if np.any(feasible) else objectives
        _, _, fronts = rank_and_crowding(
            objectives,
            violations,
            tolerance=self.config.constraint_tolerance,
        )
        pareto_size = int(
            sum(violations[index] <= self.config.constraint_tolerance for index in fronts[0])
        )
        return GenerationStats(
            generation=generation,
            population_size=len(population),
            unique_count=len(set(population)),
            feasible_count=int(np.sum(feasible)),
            pareto_size=pareto_size,
            archive_size=len(archive),
            evaluations=len(self._cache),
            mean_constraint_violation=float(np.mean(violations)),
            objective_min=tuple(float(value) for value in np.min(values, axis=0)),
            objective_median=tuple(float(value) for value in np.median(values, axis=0)),
        )

    def run(self, initial_sequences: Sequence[str]) -> NSGA2Result:
        """Run the configured number of NSGA-II generations (default: 10)."""

        prepared: list[str] = []
        seen: set[str] = set()
        for sequence in initial_sequences:
            candidate = self._feasible_candidate(sequence)
            if candidate not in seen:
                prepared.append(candidate)
                seen.add(candidate)
        while len(prepared) < self.config.population_size:
            candidate = random_feasible_sequence(self.config.constraints, self.rng)
            if candidate not in seen:
                prepared.append(candidate)
                seen.add(candidate)

        initial_objectives, initial_violations, _ = self._evaluate(prepared)
        if len(prepared) > self.config.population_size:
            selection = self._environmental_selection(
                prepared,
                initial_objectives,
                initial_violations,
                self.config.population_size,
            )
            population = [prepared[index] for index in selection]
        else:
            population = prepared

        objectives, violations, records = self._evaluate(population)
        initial_population = tuple(population)
        initial_objectives = objectives.copy()
        initial_constraint_violation = violations.copy()
        initial_records = tuple(records)
        # Generation zero is the environmentally selected population. Do not
        # seed the archive with discarded oversampling candidates: otherwise a
        # candidate that never entered generation zero could later be counted
        # as improvement produced by the evolutionary search.
        archive = self._update_archive([], population)
        history = [
            self._stats(0, population, objectives, violations, archive)
        ]

        generations = range(1, self.config.generations + 1)
        if self.config.show_progress:
            try:
                from tqdm.auto import tqdm
            except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
                raise ModuleNotFoundError(
                    "tqdm is required when nsga2.show_progress is enabled."
                ) from exc
            generations = tqdm(
                generations,
                total=self.config.generations,
                desc="NSGA-II generations",
                unit="generation",
                leave=False,
            )

        for generation in generations:
            offspring = self._offspring(population, objectives, violations)
            offspring_objectives, offspring_violations, _ = self._evaluate(offspring)
            combined = [*population, *offspring]
            combined_objectives = np.concatenate(
                [objectives, offspring_objectives], axis=0
            )
            combined_violations = np.concatenate(
                [violations, offspring_violations], axis=0
            )
            selection = self._environmental_selection(
                combined,
                combined_objectives,
                combined_violations,
                self.config.population_size,
            )
            population = [combined[index] for index in selection]
            objectives, violations, records = self._evaluate(population)
            archive = self._update_archive(archive, offspring)
            history.append(
                self._stats(
                    generation,
                    population,
                    objectives,
                    violations,
                    archive,
                )
            )

        ranks, crowding, _ = rank_and_crowding(
            objectives,
            violations,
            tolerance=self.config.constraint_tolerance,
        )
        archive_objectives, _, archive_records = self._evaluate(archive)
        evaluated_sequences = tuple(self._cache)
        evaluated_objectives, evaluated_violations, evaluated_records = self._evaluate(
            evaluated_sequences
        )
        return NSGA2Result(
            population=tuple(population),
            objectives=objectives,
            constraint_violation=violations,
            records=records,
            initial_population=initial_population,
            initial_objectives=initial_objectives,
            initial_constraint_violation=initial_constraint_violation,
            initial_records=initial_records,
            ranks=ranks,
            crowding_distance=crowding,
            pareto_sequences=tuple(archive),
            pareto_objectives=archive_objectives,
            pareto_records=archive_records,
            history=tuple(history),
            generations_completed=self.config.generations,
            evaluation_count=len(self._cache),
            evaluated_sequences=evaluated_sequences,
            evaluated_objectives=evaluated_objectives,
            evaluated_constraint_violation=evaluated_violations,
            evaluated_records=evaluated_records,
        )


def run_nsga2(
    initial_sequences: Sequence[str],
    evaluator: SequenceEvaluator,
    config: NSGA2Config | None = None,
) -> NSGA2Result:
    """Convenience wrapper around :class:`DiscreteNSGA2`."""

    return DiscreteNSGA2(evaluator=evaluator, config=config).run(initial_sequences)


__all__ = [
    "DiscreteNSGA2",
    "GenerationStats",
    "NSGA2Config",
    "NSGA2Result",
    "SequenceEvaluator",
    "crowding_distance",
    "fast_non_dominated_sort",
    "mutate_sequence",
    "rank_and_crowding",
    "run_nsga2",
    "segment_crossover",
]
