from dataclasses import dataclass

import numpy as np
import pytest

from amp_iterative_gen.nsga2.nsga2_search import (
    NSGA2Config,
    crowding_distance,
    fast_non_dominated_sort,
    mutate_sequence,
    run_nsga2,
    segment_crossover,
)
from amp_iterative_gen.sequence.sequence_constraints import (
    ConstraintConfig,
    evaluate_sequence,
    net_charge,
    repair_sequence,
)


class ToyEvaluator:
    def __init__(self):
        self.calls = 0

    def evaluate(self, sequences):
        self.calls += 1
        objectives = []
        records = []
        for sequence in sequences:
            charge = (
                sequence.count("K")
                + sequence.count("R")
                - sequence.count("D")
                - sequence.count("E")
            )
            hydrophobic = sum(residue in "AILMFWYV" for residue in sequence) / len(sequence)
            objectives.append([-charge, abs(hydrophobic - 0.45)])
            records.append({"sequence": sequence, "charge": charge})
        return (
            np.asarray(objectives, dtype=np.float64),
            np.zeros(len(sequences), dtype=np.float64),
            records,
        )


class AlwaysInfeasibleEvaluator(ToyEvaluator):
    def evaluate(self, sequences):
        objectives, _, records = super().evaluate(sequences)
        return objectives, np.ones(len(sequences), dtype=np.float64), records


@dataclass
class EvaluationBatch:
    objectives: np.ndarray
    constraint_violation: np.ndarray
    records: list


class AttributeEvaluator(ToyEvaluator):
    def evaluate(self, sequences):
        objectives, violations, records = super().evaluate(sequences)
        return EvaluationBatch(objectives, violations, records)


def test_constraint_evaluation_reports_metrics_and_reasons():
    config = ConstraintConfig()
    good = evaluate_sequence("GIGAVLKVLTTGLPALISWIKRKRQQ", config)
    bad = evaluate_sequence("KKKKKKKKKKKKKKKKKKK", config)

    assert good.feasible
    assert good.violation == 0.0
    assert good.metrics["length"] == 26
    assert not bad.feasible
    assert bad.violation > 0.0
    assert "too_few_unique_residues" in bad.reasons
    assert "homopolymer_run" in bad.reasons


def test_net_charge_uses_the_same_estimate_as_sequence_constraints():
    assert net_charge("KKHDE") == pytest.approx(0.1)


def test_repair_produces_a_feasible_canonical_sequence():
    config = ConstraintConfig()
    repaired = repair_sequence(
        "xxKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK",
        config,
        np.random.default_rng(91),
    )
    result = evaluate_sequence(repaired, config)

    assert config.min_length <= len(repaired) <= config.max_length
    assert result.feasible, (repaired, result.reasons, result.metrics)


def test_constrained_non_dominated_sort_and_crowding_are_correct():
    objectives = np.asarray(
        [
            [0.0, 2.0],
            [1.0, 1.0],
            [2.0, 0.0],
            [3.0, 3.0],
            [-10.0, -10.0],
        ]
    )
    violations = np.asarray([0.0, 0.0, 0.0, 0.0, 1.0])
    fronts = fast_non_dominated_sort(objectives, violations)

    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3}
    assert set(fronts[2]) == {4}
    distances = crowding_distance(objectives, fronts[0])
    assert np.count_nonzero(np.isinf(distances)) == 2
    assert np.count_nonzero(np.isfinite(distances)) == 1


def test_discrete_operators_support_fragments_replacement_insertion_and_deletion():
    constraints = ConstraintConfig()
    config = NSGA2Config(
        population_size=8,
        generations=1,
        substitution_probability=1.0,
        insertion_probability=1.0,
        deletion_probability=1.0,
        constraints=constraints,
    )
    rng = np.random.default_rng(7)
    first = "ARNDCQEGHILKMFPSTWYV"
    second = "VYWTSRQPNMLKIHGFEDCA"
    children = segment_crossover(first, second, rng)
    mutated = mutate_sequence(children[0], rng, config, force_change=True)

    assert children != (first, second)
    assert mutated != children[0]
    assert set(mutated).issubset(set(constraints.alphabet))


def _initial_sequences():
    base = "ARNDCQEGHILKMFPSTWYV"
    return [base[index:] + base[:index] for index in range(12)] + [
        "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    ]


def test_nsga2_runs_exactly_ten_generations_with_unique_feasible_population():
    evaluator = ToyEvaluator()
    config = NSGA2Config(population_size=20, seed=123)
    result = run_nsga2(_initial_sequences(), evaluator, config)

    assert result.generations_completed == 10
    assert len(result.history) == 11  # Generation zero plus ten evolved generations.
    assert [row.generation for row in result.history] == list(range(11))
    assert len(result.population) == config.population_size
    assert len(set(result.population)) == config.population_size
    assert result.objectives.shape == (config.population_size, 2)
    assert result.constraint_violation.shape == (config.population_size,)
    assert len(result.records) == config.population_size
    assert len(result.initial_population) == config.population_size
    assert result.initial_objectives.shape == (config.population_size, 2)
    assert result.initial_constraint_violation.shape == (config.population_size,)
    assert len(result.initial_records) == config.population_size
    assert len(set(result.initial_population)) == config.population_size
    assert evaluator.calls > 0
    assert result.evaluation_count >= config.population_size
    assert len(result.evaluated_sequences) == result.evaluation_count
    assert result.evaluated_objectives.shape == (result.evaluation_count, 2)
    assert result.evaluated_constraint_violation.shape == (result.evaluation_count,)
    assert len(result.evaluated_records) == result.evaluation_count
    assert all(
        evaluate_sequence(sequence, config.constraints).feasible
        for sequence in result.population
    )
    assert len(result.pareto_sequences) >= 1


def test_pareto_archive_is_feasible_unique_and_non_dominated():
    result = run_nsga2(
        _initial_sequences(),
        ToyEvaluator(),
        NSGA2Config(population_size=16, generations=4, seed=44),
    )

    assert len(result.pareto_sequences) == len(set(result.pareto_sequences))
    assert all(evaluate_sequence(sequence).feasible for sequence in result.pareto_sequences)
    fronts = fast_non_dominated_sort(result.pareto_objectives)
    assert len(fronts) == 1
    assert set(fronts[0]) == set(range(len(result.pareto_sequences)))


def test_seed_makes_the_complete_search_reproducible():
    config = NSGA2Config(population_size=12, generations=3, seed=808)
    first = run_nsga2(_initial_sequences(), ToyEvaluator(), config)
    second = run_nsga2(_initial_sequences(), ToyEvaluator(), config)

    assert first.population == second.population
    assert first.pareto_sequences == second.pareto_sequences
    np.testing.assert_allclose(first.objectives, second.objectives)
    assert first.history == second.history


def test_all_external_constraints_infeasible_returns_empty_archive_cleanly():
    result = run_nsga2(
        _initial_sequences(),
        AlwaysInfeasibleEvaluator(),
        NSGA2Config(population_size=8, generations=2, seed=19),
    )

    assert result.pareto_sequences == ()
    assert result.pareto_objectives.shape == (0, 2)
    assert result.pareto_records == ()
    assert np.all(result.constraint_violation > 0.0)
    assert all(row.feasible_count == 0 for row in result.history)


def test_evaluator_result_with_named_attributes_is_supported():
    result = run_nsga2(
        _initial_sequences(),
        AttributeEvaluator(),
        NSGA2Config(population_size=8, generations=1, seed=27),
    )

    assert result.objectives.shape == (8, 2)
    assert len(result.records) == 8
    assert result.generations_completed == 1


def test_initial_generation_is_an_independent_environmental_selection_snapshot():
    evaluator = ToyEvaluator()
    config = NSGA2Config(population_size=8, generations=2, seed=71)
    result = run_nsga2(_initial_sequences(), evaluator, config)

    expected_objectives, expected_violation, expected_records = evaluator.evaluate(
        result.initial_population
    )
    np.testing.assert_allclose(result.initial_objectives, expected_objectives)
    np.testing.assert_allclose(
        result.initial_constraint_violation, expected_violation
    )
    assert result.initial_records == tuple(expected_records)
    assert not np.shares_memory(result.initial_objectives, result.objectives)
    assert not np.shares_memory(
        result.initial_constraint_violation, result.constraint_violation
    )


def test_generation_zero_archive_excludes_discarded_oversampling_candidates():
    result = run_nsga2(
        _initial_sequences(),
        ToyEvaluator(),
        NSGA2Config(population_size=8, generations=0, seed=71),
    )

    assert set(result.pareto_sequences).issubset(result.initial_population)
