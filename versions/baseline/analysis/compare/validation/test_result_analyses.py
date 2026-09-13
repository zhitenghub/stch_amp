"""Regression tests for physicochemical and UMAP result analyses."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from versions.baseline.analysis.compare.results.physicochemical.analysis.run import (
    METHOD_ORDER,
    _build_method_summary,
    _figure_method_order as physicochemical_figure_method_order,
    load_dbaasp_sequences as load_physicochemical_dbaasp,
    _load_method_cohorts,
    _load_ourmethod_reference_sequences,
    load_real_amp_sequences,
    _sequence_values,
)
from versions.baseline.analysis.compare.results.mic_hc50.analysis.figures import (
    METHOD_ORDER as MIC_HC50_METHOD_ORDER,
    _figure_method_order as mic_hc50_figure_method_order,
)
from versions.baseline.analysis.compare.results.sequence_novelty.analysis.run import (
    _figure_method_order as novelty_figure_method_order,
)
from versions.baseline.analysis.picture.F3.umap.analysis.run import (
    _load_reference_sequences as load_umap_reference,
    _read_dbaasp_sequences as load_umap_dbaasp,
)


def _write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_softprompt_is_retained_in_inputs_but_hidden_from_default_figures() -> None:
    results_root = Path(__file__).parents[1] / "results"
    config_loaders = (
        (
            results_root / "mic_hc50" / "analysis" / "config.json",
            mic_hc50_figure_method_order,
            MIC_HC50_METHOD_ORDER,
        ),
        (
            results_root / "physicochemical" / "analysis" / "config.json",
            physicochemical_figure_method_order,
            METHOD_ORDER,
        ),
        (
            results_root / "sequence_novelty" / "analysis" / "config.json",
            novelty_figure_method_order,
            METHOD_ORDER,
        ),
    )
    for config_path, load_figure_methods, method_order in config_loaders:
        expected_visible_methods = tuple(
            method for method in method_order if method != "SoftPrompt-MCLAMP"
        )
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        configured_methods = (
            str(config["our_method"]["method"]),
            *(str(item["method"]) for item in config["baselines"]),
        )
        assert set(configured_methods) == set(method_order)
        assert "SoftPrompt-MCLAMP" in configured_methods
        assert load_figure_methods(config) == expected_visible_methods


def test_generated_method_cohorts_rank_ourmethod_and_keep_long_sequences(
    tmp_path: Path,
) -> None:
    own_path = tmp_path / "ourmethod.csv"
    _write_csv(
        own_path,
        ("sequence", "score"),
        (
            {"sequence": "AAAA", "score": "0.3"},
            {"sequence": "CCCC", "score": "0.1"},
            {"sequence": "DDDD", "score": "0.2"},
        ),
    )
    baseline_methods = tuple(method for method in METHOD_ORDER if method != "OurMethod")
    baselines = []
    for index, method in enumerate(baseline_methods):
        path = tmp_path / f"baseline_{index}.csv"
        first_sequence = "A" * 41 if method == "PepGAN" else "ACDEFG"
        _write_csv(
            path,
            ("sequence",),
            ({"sequence": first_sequence}, {"sequence": "HIKLMN"}),
        )
        baselines.append({"method": method, "path": str(path)})
    config = {
        "comparison_count": 2,
        "our_method": {
            "method": "OurMethod",
            "path_template": str(own_path),
            "sequence_column": "sequence",
            "ranking_column": "score",
        },
        "baselines": baselines,
    }

    cohorts, reports, returned_own_path = _load_method_cohorts(
        config,
        root=tmp_path,
        experiment="experiment_15",
    )

    assert tuple(cohorts) == METHOD_ORDER
    assert cohorts["OurMethod"] == ["CCCC", "DDDD"]
    assert len(cohorts["PepGAN"][0]) == 41
    assert returned_own_path == own_path
    assert all(report["n_sequences"] == 2 for report in reports)
    pepgan_report = next(report for report in reports if report["method"] == "PepGAN")
    assert pepgan_report["maximum_length"] == 41


def test_generated_method_summary_covers_all_methods_and_metrics() -> None:
    value_rows = [
        _sequence_values(method, sequence)
        for method in METHOD_ORDER
        for sequence in ("ACDEFG", "HIKLMN")
    ]

    summary = _build_method_summary(value_rows)

    assert len(summary) == len(METHOD_ORDER) * 24
    length_row = next(
        row
        for row in summary
        if row["method"] == "OurMethod" and row["metric"] == "length"
    )
    assert length_row["n"] == 2
    assert length_row["center"] == 6.0


def test_dbaasp_reference_uses_every_raw_ourmethod_candidate(tmp_path: Path) -> None:
    raw_path = tmp_path / "all_candidates.csv"
    _write_csv(
        raw_path,
        ("sequence", "score"),
        (
            {"sequence": "ACDEFG", "score": "0.3"},
            {"sequence": "HIKLMN", "score": "0.1"},
            {"sequence": "PQRSTV", "score": "0.2"},
        ),
    )
    config = {
        "our_method": {
            "reference_path_template": str(raw_path),
            "sequence_column": "sequence",
        }
    }

    returned_path, sequences = _load_ourmethod_reference_sequences(
        config,
        root=tmp_path,
        experiment="experiment_16",
    )

    assert returned_path == raw_path
    assert sequences == ["ACDEFG", "HIKLMN", "PQRSTV"]


def test_real_amp_merges_sources_and_deduplicates_across_sources(tmp_path: Path) -> None:
    dbaasp_path = tmp_path / "dbaasp.json"
    with dbaasp_path.open("w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "sequence": "ACDEFGHIKLM",
                    "nterminal": None,
                    "cterminal": None,
                    "bonds": [],
                },
                {
                    "sequence": "PQRSTVWYACD",
                    "nterminal": "MOD",
                    "cterminal": None,
                    "bonds": [],
                },
            ],
            handle,
        )
    fasta_path = tmp_path / "reference.fasta"
    fasta_path.write_text(
        ">one\nACDEFGHIKLM\n>two\nLMNPQRSTVWY\n>invalid\nACD*EFGHIJK\n",
        encoding="utf-8",
    )
    config = {
        "real_amp": {
            "minimum_length": 11,
            "maximum_length": 11,
            "sources": [
                {
                    "name": "DBAASP",
                    "format": "dbaasp_json",
                    "path": str(dbaasp_path),
                    "sequence_field": "sequence",
                    "snapshot_revision": "test",
                },
                {
                    "name": "FASTA",
                    "format": "fasta",
                    "path": str(fasta_path),
                    "snapshot_revision": "test",
                },
            ],
        }
    }

    sequences, reports = load_real_amp_sequences(config, root=tmp_path)

    assert sequences == ["ACDEFGHIKLM", "LMNPQRSTVWY"]
    assert reports[0]["duplicates_already_seen"] == 0
    assert reports[1]["duplicates_already_seen"] == 1
    assert reports[1]["filter_report"]["rejection_reasons"] == {
        "nonstandard_residue": 1
    }


def test_umap_real_amp_reference_reuses_physicochemical_configuration(
    tmp_path: Path,
) -> None:
    fasta_path = tmp_path / "reference.fasta"
    fasta_path.write_text(
        ">one\nACDEFGHIKLM\n>two\nLMNPQRSTVWY\n",
        encoding="utf-8",
    )
    physicochemical_config_path = tmp_path / "physicochemical_config.json"
    physicochemical_config_path.write_text(
        json.dumps(
            {
                "real_amp": {
                    "minimum_length": 11,
                    "maximum_length": 11,
                    "sources": [
                        {
                            "name": "FASTA",
                            "format": "fasta",
                            "path": str(fasta_path),
                            "snapshot_revision": "test",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    label, sequences, metadata = load_umap_reference(
        {"real_amp_config_path": str(physicochemical_config_path)},
        root=tmp_path,
        reference_kind="real_amp",
    )

    assert label == "real-AMP"
    assert sequences == ["ACDEFGHIKLM", "LMNPQRSTVWY"]
    assert metadata["n_sequences"] == 2
    assert metadata["sources"][0]["name"] == "FASTA"


def test_dbaasp_filters_are_consistent_for_properties_and_umap(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dbaasp.json"
    records = [
        {
            "sequence": "ACDEFG",
            "nterminal": None,
            "cterminal": None,
            "bonds": [],
        },
        {
            "sequence": "HIKLMN",
            "nterminal": "MOD",
            "cterminal": None,
            "bonds": [],
        },
        {
            "sequence": "PQRSTV",
            "nterminal": None,
            "cterminal": "AMD",
            "bonds": [],
        },
        {
            "sequence": "WYACDE",
            "nterminal": None,
            "cterminal": None,
            "bonds": [[1, 4]],
        },
    ]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle)

    physicochemical_sequences, physicochemical_report = load_physicochemical_dbaasp(
        path,
        sequence_field="sequence",
        minimum_length=5,
        maximum_length=40,
    )
    umap_sequences, umap_report = load_umap_dbaasp(
        path,
        sequence_field="sequence",
        minimum_length=5,
        maximum_length=40,
    )

    assert physicochemical_sequences == ["ACDEFG"]
    assert umap_sequences == physicochemical_sequences
    assert umap_report["rejection_reasons"] == {
        "bonded_or_invalid_bonds": 1,
        "cterminal_modification": 1,
        "nterminal_modification": 1,
    }
    assert physicochemical_report["rejection_reasons"] == umap_report["rejection_reasons"]
