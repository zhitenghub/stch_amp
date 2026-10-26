from __future__ import annotations

import json
import sys

import pytest

from stch_amp.config_io import (
    derive_generator_seeds, file_digest, load_config, prepare_predictor_run, resolve_path,
    validate_feedback_config,
)


def test_json_conversion_preserves_record_and_cache_policies():
    from dataclasses import dataclass
    import numpy as np
    from stch_amp.gen_iter import _jsonable
    from stch_amp.generation.candidate_evaluator import _to_jsonable
    from stch_amp.vae.vae_update import _json_safe

    @dataclass
    class Record:
        values: object

    values = {7: (np.array([np.nan, np.inf, 2.]), np.float64(-np.inf))}
    expected = {"7": [[None, None, 2.], None]}
    assert _jsonable(Record(values)) == {"values": expected}
    assert _json_safe(values) == expected
    assert _json_safe(Record(values)).values is values
    assert json.dumps(_to_jsonable(Record(values)), sort_keys=True) == (
        '{"values": {"7": [[NaN, Infinity, 2.0], -Infinity]}}'
    )


def test_feedback_config_accepts_consistent_custom_quotas():
    generation = {
        "target_selected": 1200, "historical_feedback_count": 400,
        "high_performance_feedback_count": 800,
        "species_resolved_high_performance": True, "feedback_composition_limits": True,
        "min_feasible_before_selection": 6000, "max_proposals": 24000,
    }
    update = {
        "fixed_feedback_count": 1200,
        "historical_candidate_fraction": 1 / 3,
    }
    validate_feedback_config(generation, update)


@pytest.mark.parametrize(("section", "key", "value", "message"), [
    ("generation", "max_proposals", 1999, "max_proposals"),
    ("generation", "min_feasible_before_selection", 50001, "max_proposals"),
    ("generation", "target_selected", True, "target_selected"),
    ("generation", "historical_feedback_count", 2000, "quotas"),
    ("generation", "high_performance_feedback_count", 1001, "quotas"),
    ("generation", "species_resolved_high_performance", False, "species-resolved"),
    ("generation", "feedback_composition_limits", False, "constrained feedback"),
    ("generation", "feedback_composition_limits", 1, "boolean"),
    ("vae_update", "fixed_feedback_count", 1000, "fixed_feedback_count"),
    ("vae_update", "fixed_feedback_count", None, "fixed_feedback_count"),
    ("vae_update", "historical_candidate_fraction", 0.25, "historical fraction"),
    ("vae_update", "historical_candidate_fraction", float("nan"), "historical fraction"),
])
def test_feedback_config_rejects_inconsistent_quotas(section, key, value, message):
    from pathlib import Path

    config = json.loads((Path(__file__).parents[1] / "configs/iterative_generation.json").read_text())
    # These cases describe the legacy budget/strict-quota contract.
    config["generation"].pop("fixed_candidate_count", None)
    config["generation"]["high_performance_feedback_count"] = 1000
    config[section][key] = value
    with pytest.raises((ValueError, TypeError), match=message):
        validate_feedback_config(config["generation"], config["vae_update"])


def test_project_root_is_resolved_relative_to_config_file(tmp_path):
    project = tmp_path / "project"
    config_dir = project / "configs" / "full_repro"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "example.json"
    config_path.write_text(
        json.dumps({"project_root": "../..", "data": {"path": "data/input.csv"}}),
        encoding="utf-8",
    )

    config, base_dir = load_config(config_path)

    assert config["project_root"] == "../.."
    assert base_dir == project.resolve()
    assert resolve_path(base_dir, config["data"]["path"]) == (
        project / "data" / "input.csv"
    ).resolve()


def test_config_without_project_root_keeps_legacy_resolution(tmp_path):
    config_path = tmp_path / "example.json"
    config_path.write_text("{}", encoding="utf-8")

    _, base_dir = load_config(config_path)

    assert base_dir == tmp_path.resolve()


@pytest.mark.parametrize(("old", "new"), [
    ("data/property_predictor/qmap/dbaasp.json", "data/dbaasp.json"),
    ("data/property_predictor/labels_esampmic/mic.csv", "data/property_predictor/labels/mic.csv"),
    ("data/property_predictor/splits_esampmic/mic_official_split.csv", "data/property_predictor/labels/mic_official_split.csv"),
])
def test_saved_input_paths_follow_data_migration(tmp_path, old, new):
    destination = tmp_path / new
    destination.parent.mkdir(parents=True)
    destination.write_text("original input\n")
    assert resolve_path(tmp_path, old) == destination
    assert resolve_path(tmp_path, tmp_path / old) == destination
    # A still-present historical source takes precedence over relocation.
    original = tmp_path / old
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text("historical input\n")
    assert resolve_path(tmp_path, old) == original


@pytest.mark.parametrize("value", ["", "   ", 3])
def test_invalid_explicit_project_root_is_rejected(tmp_path, value):
    config_path = tmp_path / "example.json"
    config_path.write_text(json.dumps({"project_root": value}), encoding="utf-8")

    with pytest.raises(ValueError, match="project_root"):
        load_config(config_path)


def test_output_root_variable_is_resolved_from_environment(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs" / "experiment_03"
    monkeypatch.setenv("AMP_OUTPUT_ROOT", str(output_root))

    resolved = resolve_path(tmp_path, "${AMP_OUTPUT_ROOT}/training/vae")

    assert resolved == output_root / "training" / "vae"


def test_output_root_variable_requires_environment_value(tmp_path, monkeypatch):
    monkeypatch.delenv("AMP_OUTPUT_ROOT", raising=False)

    with pytest.raises(ValueError, match="AMP_OUTPUT_ROOT must be set"):
        resolve_path(tmp_path, "${AMP_OUTPUT_ROOT}/training/vae")


@pytest.fixture
def completed_predictor(tmp_path):
    """Small on-disk artifacts; the source deliberately has no VAE weights."""
    run = tmp_path / "predictor"
    source = tmp_path / "old_experiment"
    run.mkdir()
    properties = source / "training/properties"
    properties.mkdir(parents=True)
    for name in ("mic_split_manifest.csv", "hc50_split_manifest.csv"):
        (properties / name).write_text("Sequence,Split\nACDE,train\n")
    for name in ("mic.keras", "hc50.keras", "support.npz", "adapter.npz", "pytorch_model.bin"):
        (run / name).write_bytes(name.encode())
    mic = {
        "target_kind": "measured_label",
        "prott5": {
            "model_path": str(run), "python_executable": sys.executable,
            "lora": {"path": str(run / "adapter.npz"),
                     "sha256": file_digest(run / "adapter.npz")},
        },
    }
    (run / "mic_metadata.json").write_text(json.dumps(mic))
    (run / "hc50_metadata.json").write_text("{}")
    summary = {
        "source_experiment": str(source),
        "mic_metadata": str(run / "mic_metadata.json"),
        "hc50_metadata": str(run / "hc50_metadata.json"),
        "mic_models": [str(run / "mic.keras")],
        "hc50_models": [str(run / "hc50.keras")],
        "support_artifact": str(run / "support.npz"),
    }
    (run / "training_summary.json").write_text(json.dumps(summary))
    (run / "generation_config.json").write_text(json.dumps({
        "project_root": str(tmp_path), "predictor": {"prott5_microbatch": 32},
        "vae": {"encoder_path": str(source / "training/vae/encoder.keras")},
    }))
    config = tmp_path / "generation.json"
    config.write_text(json.dumps({
        "project_root": str(tmp_path),
        "vae": {"encoder_path": "old_encoder.keras", "decoder_path": "old_decoder.keras"},
        "pipeline": {"output_dir": "${AMP_OUTPUT_ROOT}/generation"},
        "predictor": {"objective_calibration": {}},
        "generation": {"seed": 2029}, "tchebycheff": {"seed": 57},
        "vae_update": {"seed": 27}, "stopping": {"monitor_seed": 31},
    }))
    return run, tmp_path / "new_experiment", config


def test_predictor_preflight_does_not_require_or_copy_old_vae(completed_predictor):
    run, output, config = completed_predictor
    result = prepare_predictor_run(run, output, config)
    assert result["vae_reused"] is False
    assert not output.exists()


def test_predictor_bundle_has_independent_manifests_and_checksums(completed_predictor):
    run, output, config = completed_predictor
    summary_path = run / "training_summary.json"
    summary = json.loads(summary_path.read_text())
    for kind in ("mic", "hc50"):
        manifest = run / f"{kind}_split_manifest.csv"
        manifest.write_text("Sequence,Split\nACDE,train\n")
        summary[f"{kind}_split_manifest"] = str(manifest)
    summary["source_experiment"] = str(run / "unavailable_original_experiment")
    summary_path.write_text(json.dumps(summary))
    manifest_path = run / "manifest.json"
    manifest_path.write_text(json.dumps({
        "protocol": "internal_predictor_bundle_v1", "shared_files": {},
        "files": {p.name: {"sha256": file_digest(p)} for p in run.iterdir() if p.is_file()},
    }))
    vae = config.parent / "vae.json"
    vae.write_text(json.dumps({"project_root": ".", "training": {"seed": 7}}))
    prepare_predictor_run(run, output, config, write=True, master_seed=1688, vae_config=vae)
    assert (output / "training/properties/mic_split_manifest.csv").read_bytes() == (
        run / "mic_split_manifest.csv").read_bytes()
    assert not (output / "intermediate/reproducibility/input_configs/measured_activity.json").exists()
    (run / "adapter.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_predictor_run(run, output, config)


@pytest.mark.parametrize("microbatch", [None, 8])
def test_predictor_setup_binds_fresh_vae_and_copies_independent_manifests(
    completed_predictor, monkeypatch, microbatch,
):
    run, output, config = completed_predictor
    if microbatch is not None:
        template = json.loads(config.read_text())
        template["predictor"]["prott5_microbatch"] = microbatch
        config.write_text(json.dumps(template))
    monkeypatch.setenv("AMP_OUTPUT_ROOT", "/wrong/caller/experiment")
    original = file_digest(run / "training_summary.json")
    result = prepare_predictor_run(run, output, config, write=True)
    prepared, base = load_config(result["generation_config"])
    assert base == config.parent
    assert prepared["vae"]["encoder_path"] == str(output / "training/vae/encoder.keras")
    assert prepared["vae"]["decoder_path"] == str(output / "training/vae/decoder.keras")
    assert not (output / "training/vae").exists()
    assert prepared["pipeline"]["output_dir"] == str(output / "generation")
    predictor = prepared["predictor"]
    assert predictor["mic_model_paths"] == [str(run / "mic.keras")]
    assert predictor["prott5_dtype"] == "float32"
    assert predictor["prott5_matmul_precision"] == "highest"
    assert predictor["prott5_microbatch"] == 8
    assert (output / "training/properties/mic_split_manifest.csv").is_file()
    assert predictor["objective_calibration"]["mic_manifest_path"] == str(
        output / "training/properties/mic_split_manifest.csv"
    )
    assert file_digest(run / "training_summary.json") == original
    with pytest.raises(FileExistsError, match="fresh"):
        prepare_predictor_run(run, output, config, write=True)


def test_predictor_setup_rejects_frozen_only_baseline(completed_predictor):
    run, output, config = completed_predictor
    path = run / "mic_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["prott5"].pop("lora")
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="ProtT5-LoRA"):
        prepare_predictor_run(run, output, config)
    assert not output.exists()


def test_predictor_setup_rejects_modified_adapter(completed_predictor):
    run, output, config = completed_predictor
    (run / "adapter.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        prepare_predictor_run(run, output, config)
    assert not output.exists()


def test_generator_seed_derivation_is_stable_and_handles_boundaries():
    seeds = derive_generator_seeds(20261015)
    assert list(seeds.values()) == list(range(20261015, 20261025))
    assert seeds == derive_generator_seeds(20261015)
    assert all(value != derive_generator_seeds(20261016)[name] for name, value in seeds.items())
    assert derive_generator_seeds(0)["final_sampling"] == 9
    assert derive_generator_seeds(2**31 - 1)["vae_training"] == 2**31 - 1
    assert derive_generator_seeds(2**31 - 1)["final_sampling"] == 8


def test_iteration_seeds_do_not_require_unused_final_sampling_seeds():
    seeds = derive_generator_seeds(3192, include_activity=False)
    assert list(seeds) == ["vae_training", "generation", "tchebycheff", "vae_update", "monitor"]
    assert list(seeds.values()) == list(range(3192, 3197))


@pytest.mark.parametrize("seed", [True, 1.5, "42", -1, 2**31, 3192, 3193, 3194])
def test_generator_seed_derivation_rejects_invalid_or_reserved_seed(seed):
    with pytest.raises(ValueError):
        derive_generator_seeds(seed)


@pytest.mark.parametrize("master_seed", [None, 20261015, 20261016])
def test_full_setup_uses_seeded_snapshots_and_preserves_source_inputs(
    completed_predictor, master_seed,
):
    run, output, config = completed_predictor
    vae = config.parent / "vae.json"
    activity = config.parent / "activity.json"
    vae.write_text(json.dumps({"project_root": ".", "training": {
        "seed": 7, "output_dir": "${AMP_OUTPUT_ROOT}/training/vae"}}))
    activity.write_text(json.dumps({"project_root": ".", "experiment": {"activity_fraction": 1.}}))
    original_paths = [config, vae, activity, *run.iterdir()]
    before = {path: file_digest(path) for path in original_paths}
    kwargs = {"master_seed": master_seed, "vae_config": vae, "activity_config": activity}
    result = prepare_predictor_run(run, output, config, **kwargs)
    assert not output.exists()
    assert result["predictor_training_repeated"] is False
    prepare_predictor_run(run, output, config, write=True, **kwargs)
    snapshot = output / "intermediate/reproducibility/input_configs"
    generation = json.loads((snapshot / "iterative_generation.json").read_text())
    prepared_vae = json.loads((snapshot / "pretrain_vae.json").read_text())
    prepared_activity = json.loads((snapshot / "measured_activity.json").read_text())
    record = output / "intermediate/reproducibility/generator_seeds.json"
    assert prepared_vae["project_root"] == str(config.parent)
    assert prepared_vae["training"]["output_dir"] == str(output / "training/vae")
    fields = [("generation", "seed"), ("tchebycheff", "seed"),
              ("vae_update", "seed"), ("stopping", "monitor_seed")]
    if master_seed is None:
        assert [generation[section][field] for section, field in fields] == [2029, 57, 27, 31]
        assert prepared_vae["training"]["seed"] == 7
        assert "generator_seed" not in prepared_activity["experiment"]
        assert not record.exists()
        assert result["final_seed"] == 194297
    else:
        seeds = derive_generator_seeds(master_seed)
        assert [generation[section][field] for section, field in fields] == [
            seeds[name] for name in ("generation", "tchebycheff", "vae_update", "monitor")]
        assert prepared_vae["training"]["seed"] == seeds["vae_training"]
        assert prepared_activity["experiment"]["generator_seed"] == master_seed
        saved = json.loads(record.read_text())
        assert saved["stage_seeds"] == seeds
        assert saved["python_hash_seed"] == master_seed
        assert saved["predictor_training_seeds_changed"] is False
        assert result["final_seed"] == seeds["final_sampling"]
    assert {path: file_digest(path) for path in original_paths} == before


def test_seeded_setup_requires_vae_template(completed_predictor):
    run, output, config = completed_predictor
    with pytest.raises(ValueError, match="VAE config template"):
        prepare_predictor_run(run, output, config, master_seed=42)
    assert not output.exists()


@pytest.mark.parametrize("recreate_original", [False, True])
def test_archived_predictor_paths_are_rebased_without_modifying_archives(
    completed_predictor, recreate_original,
):
    run, output, config = completed_predictor
    base = config.parent
    old_run = base / "outputs/predictor"
    old_source = base / "outputs/old_experiment"
    old_run.parent.mkdir()
    run.rename(old_run)
    (base / "old_experiment").rename(old_source)
    # Model metadata and summary retain absolute paths from before archival.
    for path in old_run.glob("*.json"):
        text = path.read_text().replace(str(run), str(old_run))
        text = text.replace(str(base / "old_experiment"), str(old_source))
        path.write_text(text)
    archive = base / "backup"
    archive.mkdir()
    archived_run = archive / "predictor"
    old_run.rename(archived_run)
    old_source.rename(archive / "old_experiment")
    if recreate_original:
        old_run.mkdir()
        old_source.mkdir()
        for path in archived_run.iterdir():
            (old_run / path.name).write_bytes(b"unrelated new output")
    before = {path: file_digest(path) for path in archived_run.iterdir()}
    result = prepare_predictor_run(archived_run, output, config, write=True)
    prepared = json.loads((output / "training/properties/mic_metadata.json").read_text())
    assert prepared["prott5"]["lora"]["path"] == str(archived_run / "adapter.npz")
    assert prepared["prott5"]["model_path"] == str(archived_run)
    generated, _ = load_config(result["generation_config"])
    assert generated["predictor"]["mic_model_paths"] == [str(archived_run / "mic.keras")]
    assert result["source_experiment"] == str(archive / "old_experiment")
    assert result["relocated_paths"][str(old_run / "adapter.npz")] == str(archived_run / "adapter.npz")
    assert {path: file_digest(path) for path in archived_run.iterdir()} == before


def test_predictor_setup_checks_recorded_model_checksums(completed_predictor):
    run, output, config = completed_predictor
    path = run / "mic_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["training"] = {"members": [{"model_sha256": file_digest(run / "mic.keras")} ]}
    path.write_text(json.dumps(metadata))
    (run / "mic.keras").write_bytes(b"wrong head weights")
    with pytest.raises(ValueError, match="checksum"):
        prepare_predictor_run(run, output, config)
    assert not output.exists()


@pytest.mark.parametrize("availability", ["both", "source_missing", "copy_missing"])
def test_copied_predictor_uses_local_artifacts_and_preserves_source_records(
    completed_predictor, availability,
):
    import shutil

    run, _, config = completed_predictor
    base = config.parent
    copied = base / "copied_project"
    copied_run = copied / "predictor"
    shutil.copytree(run, copied_run)
    shutil.copytree(base / "old_experiment", copied / "old_experiment")
    template = json.loads(config.read_text())
    template["project_root"] = str(copied)
    copied_config = copied / "generation.json"
    copied_config.write_text(json.dumps(template))
    if availability == "source_missing":
        run = run.rename(base / "unavailable_predictor")
        (base / "old_experiment").rename(base / "unavailable_experiment")
    elif availability == "copy_missing":
        (copied_run / "hc50.keras").unlink()
    before = {path: file_digest(path) for directory in (run, copied_run)
              for path in directory.iterdir() if path.is_file()}
    output = copied / "new_experiment"
    if availability == "copy_missing":
        with pytest.raises(FileNotFoundError, match="Missing predictor inputs"):
            prepare_predictor_run(copied_run, output, copied_config)
        assert not output.exists()
    else:
        result = prepare_predictor_run(copied_run, output, copied_config)
        assert not output.exists()
        assert result["source_experiment"] == str(copied / "old_experiment")
        assert result["relocated_paths"][str(base / "predictor/mic.keras")] == str(copied_run / "mic.keras")
        prepare_predictor_run(copied_run, output, copied_config, write=True)
        generation, _ = load_config(result["generation_config"])
        assert generation["predictor"]["mic_model_paths"] == [str(copied_run / "mic.keras")]
        metadata = json.loads((output / "training/properties/mic_metadata.json").read_text())
        assert metadata["prott5"]["model_path"] == str(copied_run)
        assert metadata["prott5"]["lora"]["path"] == str(copied_run / "adapter.npz")
        assert metadata["prott5"]["python_executable"] == sys.executable
    assert {path: file_digest(path) for path in before} == before


def test_fresh_predictor_setup_needs_no_historical_models_and_keeps_training_seeds(tmp_path, monkeypatch):
    from pathlib import Path
    import stch_amp.config_io as config_io

    configs = Path(__file__).parents[1] / "configs"
    conda = tmp_path / "conda"
    executable = conda / "envs/mic_hc50/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"test python")
    monkeypatch.setenv("CONDA_EXE", str(conda / "bin/conda"))
    weights = tmp_path / "external/esampmic/prot_t5_xl_half_uniref50_enc/pytorch_model.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"pretrained weights")
    templates = {}
    for name in ("iterative_generation", "pretrain_vae", "measured_activity", "property_model"):
        value = json.loads((configs / f"{name}.json").read_text())
        value["project_root"] = str(tmp_path)
        templates[name] = tmp_path / f"{name}.json"
        templates[name].write_text(json.dumps(value))
    original_training = json.loads(templates["property_model"].read_text())["training"]
    before = {p: file_digest(p) for p in templates.values()}
    output = tmp_path / "outputs/experiment_01"
    # Fresh setup must never read a historical training summary or metadata file.
    monkeypatch.setattr(config_io, "read_json", lambda path: pytest.fail(f"Read old artifact: {path}"))
    kwargs = dict(master_seed=20261015, vae_config=templates["pretrain_vae"],
                  activity_config=templates["measured_activity"], property_config=templates["property_model"])
    result = prepare_predictor_run(None, output, templates["iterative_generation"], **kwargs)
    assert result["predictors_reused"] is False
    assert result["predictor_training_repeated"] is True
    assert not output.exists()
    prepare_predictor_run(None, output, templates["iterative_generation"], write=True, **kwargs)
    snapshots = output / "intermediate/reproducibility/input_configs"
    prop = json.loads((snapshots / "property_model.json").read_text())
    assert prop["project_root"] == str(tmp_path)
    for name in ("seed", "mic_ensemble_seeds", "hc50_ensemble_seeds", "support_seed"):
        assert prop["training"][name] == original_training[name]
    assert prop["training"]["output_dir"] == str(output / "training/properties")
    generation = json.loads((snapshots / "iterative_generation.json").read_text())
    assert generation["generation"]["seed"] == 20261016
    assert generation["predictor"]["prott5_microbatch"] == 8
    assert all("prott5_baseline" in path for path in generation["predictor"]["mic_model_paths"])
    assert not (output / "training/properties").exists()
    assert json.loads((output / "intermediate/reproducibility/predictor_training.json").read_text())["predictor_run"] is None
    assert {p: file_digest(p) for p in templates.values()} == before
    with pytest.raises(FileExistsError):
        prepare_predictor_run(None, output, templates["iterative_generation"], write=True, **kwargs)


def test_fresh_predictor_setup_requires_property_config_and_missing_resources_fail_early(completed_predictor):
    run, output, config = completed_predictor
    with pytest.raises(ValueError, match="property config"):
        prepare_predictor_run(None, output, config)
    prop = config.parent / "property.json"
    prop.write_text(json.dumps({"project_root": ".", "model": {"max_length": 40}, "data": {},
        "training": {"mic_ensemble_seeds": [29], "hc50_ensemble_seeds": [31]}}))
    with pytest.raises(FileNotFoundError, match="ProtT5 training inputs"):
        prepare_predictor_run(None, output, config, property_config=prop)
    assert not output.exists()
