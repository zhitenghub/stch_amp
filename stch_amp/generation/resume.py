"""Checked cycle-boundary recovery, including legacy ordered prediction caches."""

from __future__ import annotations

import gzip
import importlib.machinery
import importlib.util
import json
import os
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ..config_io import file_digest, load_config, read_json, resolve_path, to_jsonable, write_json
from .candidate_selection import CandidateArchive, CandidatePool, CandidateSelection, _DiversityIndex, _four_target_feedback_scores
from .candidate_io import read_candidate_frame


def load_historical_kernel(config_path: str | Path, report: dict) -> type | None:
    """Load a verified original kernel only for replaying legacy cache hits."""
    directory = Path(report['intermediate_dir']) / 'resume'
    manifest = directory / 'historical_kernel.json'
    if not manifest.is_file():
        return None
    saved = read_json(manifest)
    data = directory / saved['filename']
    if (saved['python_cache_tag'] != sys.implementation.cache_tag
        or saved['config_sha256'] != file_digest(Path(config_path))
        or saved['evaluator_key'] != report['cache_key']
        or saved['sha256'] != file_digest(data)):
        raise ValueError('Historical replay kernel or its experiment inputs changed.')
    name = 'stch_amp.vae._resume_historical_tchebycheff'
    loader = importlib.machinery.SourcelessFileLoader(name, str(data))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module.LatentGuidanceKernel


def inspect_resume(config_path: str | Path) -> dict:
    """Read-only validation of configuration, completed cycles and cache availability."""
    config, base = load_config(config_path)
    fixed_mode = config.get('generation', {}).get('fixed_candidate_count') is not None
    intermediate = resolve_path(base, config['pipeline']['intermediate_dir'])
    output = resolve_path(base, config['pipeline']['output_dir'])
    if (output / 'run_summary.json').exists():
        raise ValueError('Generation already completed; resume is unnecessary.')
    saved = read_json(intermediate / 'resolved_config.json')
    calibration = read_json(intermediate / 'objective_calibration.json')
    saved_objectives = saved['predictor']['robust_objectives']
    calibrated_objectives = calibration.get('objectives', {})
    if 'mic_reference_log10' in saved_objectives or 'mic_reference_log10' in calibrated_objectives:
        if saved_objectives != calibrated_objectives:
            raise ValueError('Saved objective reference/scales disagree with the calibrated run.')
    incoming = json.loads(json.dumps(config))
    for value in (saved, incoming):
        for name in ('mic_scale', 'hc50_scale', 'mic_reference_log10'):
            value['predictor']['robust_objectives'].pop(name, None)
    if incoming != saved:
        raise ValueError('Resume requires the original generation configuration.')
    cycles_dir = intermediate / 'cycles'
    summaries = []
    incomplete = []
    for folder in sorted(cycles_dir.glob('cycle_*')):
        if not folder.is_dir() or not folder.name[6:].isdigit():
            continue
        number = int(folder.name[6:])
        if (folder / 'summary.json').exists():
            summary = read_json(folder / 'summary.json')
            if fixed_mode:
                committed = (intermediate / 'resume' / f'cycle_{number:03d}.json').is_file()
                if committed and summary.get('status') != 'complete':
                    raise ValueError(f'Committed cycle has an incomplete summary: {folder}')
                if not committed:
                    incomplete.append(number)
                    continue
            if number != len(summaries) or summary['cycle'] != number:
                raise ValueError('Completed resume cycles must be consecutive from cycle_000.')
            summaries.append(summary)
        else:
            incomplete.append(number)
    if (not summaries and not fixed_mode) or incomplete not in ([], [len(summaries)]):
        raise ValueError('Resume needs completed cycles followed by at most one incomplete cycle.')
    if any(s['stopping']['should_stop'] for s in summaries[:-1]):
        raise ValueError('Saved cycles continue past an earlier stopping decision.')
    if summaries:
        for name in ('active_encoder_after_cycle', 'active_decoder_after_cycle'):
            if not Path(summaries[-1][name]).is_file():
                raise FileNotFoundError(summaries[-1][name])
    if not isinstance(calibration.get('predictor_signature'), dict):
        raise ValueError('Saved objective calibration lacks its predictor signature.')
    cache_path = resolve_path(base, config['pipeline']['prediction_cache'])
    with closing(sqlite3.connect(f'file:{cache_path}?mode=ro', uri=True)) as connection:
        namespaces = connection.execute('SELECT evaluator_key, COUNT(*) FROM predictions GROUP BY evaluator_key').fetchall()
    if len(namespaces) != 1:
        raise ValueError('Resume requires one unambiguous saved prediction-cache namespace.')
    pending = [s for s in summaries if not (intermediate / 'resume' / f"cycle_{s['cycle']:03d}.json").is_file()]
    restored = len(summaries) - len(pending)
    batches = [b for s in pending for b in s['candidate_collection']['batches']]
    return {
        'status': 'ready_for_checked_recovery', 'cycles_completed': len(summaries),
        'next_cycle': len(summaries), 'archive_count': summaries[-1]['cross_cycle_candidate_count'] if summaries else 0,
        'checkpoint_cycles': restored, 'legacy_cycles': len(summaries) - restored,
        'legacy_batches_requiring_replay': sum(bool(b['raw_prediction_cache'].get('cache_hits', 0)) for b in batches),
        'cache_key': namespaces[0][0], 'cache_rows': namespaces[0][1],
        'incomplete_cycles': incomplete, 'intermediate_dir': str(intermediate),
    }


def save_resume_cycle(intermediate: Path, config_path: str | Path, summary: dict,
                      selection: CandidateSelection, evaluator_key: str, cache_rowid: int) -> None:
    """Commit the full cycle selection; the existing top-10000 CSV is insufficient."""
    directory = intermediate / 'resume'
    directory.mkdir(parents=True, exist_ok=True)
    number = int(summary['cycle'])
    data = directory / f'cycle_{number:03d}.jsonl.gz'
    manifest = directory / f'cycle_{number:03d}.json'
    if manifest.exists():
        raise FileExistsError(f'Resume checkpoint already committed: {manifest}')
    if summary.get('status') == 'complete':
        from .pipeline import _cycle_feedback_path
        folder = intermediate / 'cycles' / f'cycle_{number:03d}'
        files = [folder / 'summary.json', folder / 'candidates_10000.csv',
                 folder / 'feedback_1000.csv', _cycle_feedback_path(folder)]
        models = [summary[name] for name in ('active_encoder_after_cycle', 'active_decoder_after_cycle')]
        models += [summary[name] for name in ('input_encoder', 'input_decoder') if name in summary]
        update_result = summary.get('vae_update_result', {})
        models += [update_result[name] for name in ('encoder_path', 'decoder_path') if name in update_result]
        payload = {
            'schema_version': 2, 'cycle': number, 'candidate_count': len(selection.sequences),
            'config_sha256': file_digest(Path(config_path)), 'evaluator_key': evaluator_key,
            'cache_rowid': cache_rowid,
            'code_sha256': {str(Path(__file__).with_name(name)): file_digest(Path(__file__).with_name(name))
                            for name in ('candidate_io.py', 'candidate_selection.py', 'pipeline.py', 'resume.py')},
            'files': {str(p.relative_to(intermediate)): file_digest(p) for p in files},
            'model_sha256': {str(p): file_digest(Path(p)) for p in models},
            'input_sha256': {name: file_digest(intermediate / name) for name in
                ('resolved_config.json', 'objective_calibration.json', 'composition_cluster_reference.json')
                if (intermediate / name).is_file()},
        }
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.manifest_', delete=False) as temporary:
            temporary_manifest = Path(temporary.name)
        write_json(temporary_manifest, payload)
        os.replace(temporary_manifest, manifest)
        return
    if data.exists():
        # Preserve an interrupted, uncommitted write rather than deleting it.
        data.rename(data.with_name(data.name + f'.uncommitted.{os.getpid()}'))
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.resume_', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with gzip.open(temporary_path, 'wt', encoding='utf-8', compresslevel=1) as handle:
            for sequence, objectives, record, preference, score in zip(
                selection.sequences, selection.objectives, selection.records,
                selection.preference_indices, selection.scores, strict=True,
            ):
                row = [sequence, objectives, record, preference, score]
                handle.write(json.dumps(to_jsonable(row), separators=(',', ':'), allow_nan=False) + '\n')
        os.replace(temporary_path, data)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    models = {summary[name]: file_digest(Path(summary[name])) for name in
              ('active_encoder_after_cycle', 'active_decoder_after_cycle')}
    payload = {
        'schema_version': 1, 'cycle': number, 'candidate_count': len(selection.sequences),
        'data_sha256': file_digest(data), 'config_sha256': file_digest(Path(config_path)),
        'summary_sha256': file_digest(intermediate / 'cycles' / f'cycle_{number:03d}' / 'summary.json'),
        'model_sha256': models, 'evaluator_key': evaluator_key, 'cache_rowid': cache_rowid,
        'input_sha256': {name: file_digest(intermediate / name) for name in
                        ('resolved_config.json', 'objective_calibration.json', 'composition_cluster_reference.json')
                        if (intermediate / name).is_file()},
    }
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.manifest_', delete=False) as temporary:
        temporary_manifest = Path(temporary.name)
    try:
        write_json(temporary_manifest, payload)
        os.replace(temporary_manifest, manifest)
    except BaseException:
        temporary_manifest.unlink(missing_ok=True)
        raise


def _load_selection(data: Path) -> CandidateSelection:
    with gzip.open(data, 'rt', encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    return CandidateSelection(
        tuple(row[0] for row in rows), np.asarray([row[1] for row in rows], np.float64).reshape(-1, 2),
        tuple(row[2] for row in rows), np.asarray([row[3] for row in rows], np.int32),
        np.asarray([row[4] for row in rows], np.float64), {},
    )


def _load_checked_legacy_selection(manifest: dict, manifest_path: Path, folder: Path,
                                   intermediate: Path, config_path: str | Path,
                                   evaluator_key: str) -> CandidateSelection:
    """Retain version-one checkpoint validation without rewriting old artifacts."""
    data = manifest_path.with_suffix('.jsonl.gz')
    if (manifest['config_sha256'] != file_digest(Path(config_path))
        or manifest['summary_sha256'] != file_digest(folder / 'summary.json')
        or manifest['evaluator_key'] != evaluator_key
        or manifest['data_sha256'] != file_digest(data)
        or any(file_digest(intermediate / p) != digest for p, digest in manifest.get('input_sha256', {}).items())
        or any(file_digest(Path(p)) != digest for p, digest in manifest['model_sha256'].items())):
        raise ValueError(f'Resume checkpoint inputs changed: {manifest_path}')
    return _load_selection(data)


def _feedback(folder: Path) -> CandidateSelection:
    from .pipeline import _cycle_feedback_path
    frame = read_candidate_frame(_cycle_feedback_path(folder))
    return CandidateSelection(
        tuple(frame.sequence), frame[['F1', 'F2']].to_numpy(), tuple(frame.to_dict('records')),
        frame.tchebycheff_preference_index.to_numpy(), frame.tchebycheff_score.to_numpy(), {},
    )


def restore_history(config_path: str | Path, config: dict, report: dict, guidance: object,
                    generation: object, quality: object, update: object,
                    fixed_samples: Callable[..., Sequence[str]],
                    replay: Callable[..., object]) -> dict:
    """Restore full ordered history, refusing any legacy cache/replay mismatch."""
    from .pipeline import _annotate_selection, _choose_latent_centres, _generated_validation_candidates

    intermediate = Path(report['intermediate_dir'])
    cycles_dir = intermediate / 'cycles'
    _, base = load_config(config_path)
    cache_path = resolve_path(base, config['pipeline']['prediction_cache'])
    connection = sqlite3.connect(f'file:{cache_path}?mode=ro', uri=True)
    archive = CandidateArchive()
    recent = []
    validation = set()
    feedback_uses = {}
    centres, origins = (), ()
    encoder = resolve_path(base, config['vae']['encoder_path'])
    decoder = resolve_path(base, config['vae']['decoder_path'])
    active_cycle = None
    summaries = []
    seen = set()
    cursor_rowid = 0
    cache_iterator = None

    if getattr(generation, 'fixed_candidate_count', None) is not None:
        # A started but uncommitted attempt is consumed even if its model is never adopted.
        folders = list((intermediate / 'resume').glob('failed_cycle_*'))
        folders += [cycles_dir / f'cycle_{n:03d}' for n in report.get('incomplete_cycles', [])]
        from .pipeline import _cycle_feedback_path
        for folder in folders:
            state_path = folder / 'summary.json'
            if not state_path.is_file():
                continue
            state = read_json(state_path)
            if not state.get('training_started'):
                continue
            feedback_path = _cycle_feedback_path(folder)
            if not state.get('feedback_sha256') or file_digest(feedback_path) != state['feedback_sha256']:
                raise ValueError(f'Interrupted feedback record changed: {folder}')
            for sequence in pd.read_csv(feedback_path, usecols=['sequence']).sequence:
                feedback_uses[sequence] = feedback_uses.get(sequence, 0) + 1
            validation.update(state.get('validation_sequences', []))

    def advance() -> tuple[str, dict]:
        nonlocal cursor_rowid, cache_iterator
        if cache_iterator is None:
            cache_iterator = iter(connection.execute(
                'SELECT rowid,sequence,payload FROM predictions WHERE evaluator_key=? AND rowid>? ORDER BY rowid',
                (report['cache_key'], cursor_rowid),
            ))
        row = next(cache_iterator, None)
        if row is None:
            raise ValueError('Legacy cache ended before the recorded history was recovered.')
        cursor_rowid, sequence, payload = row
        if sequence in seen:
            raise ValueError('Legacy cache has replaced/reordered entries; exact recovery is unsafe.')
        seen.add(sequence)
        return sequence, json.loads(payload)

    def consume_known(sequences: Sequence[str]) -> None:
        for sequence in dict.fromkeys(sequences):
            if sequence not in seen:
                actual, _ = advance()
                if sequence != actual:
                    raise ValueError(f'Legacy cache order mismatch at rowid {cursor_rowid}; recovery stopped.')

    try:
        for number in range(report['cycles_completed']):
            folder = cycles_dir / f'cycle_{number:03d}'
            summary = read_json(folder / 'summary.json')
            manifest_path = intermediate / 'resume' / f'cycle_{number:03d}.json'
            feedback = _feedback(folder)
            legacy = not manifest_path.exists()
            if not legacy:
                manifest = read_json(manifest_path)
                if manifest.get('schema_version') == 2:
                    if (manifest['config_sha256'] != file_digest(Path(config_path))
                        or manifest['evaluator_key'] != report['cache_key']
                        or any(file_digest(intermediate / p) != digest for p, digest in manifest['files'].items())
                        or any(file_digest(intermediate / p) != digest for p, digest in manifest['input_sha256'].items())
                        or any(file_digest(Path(p)) != digest for p, digest in manifest.get('code_sha256', {}).items())
                        or any(file_digest(Path(p)) != digest for p, digest in manifest['model_sha256'].items())):
                        raise ValueError(f'Resume checkpoint inputs changed: {manifest_path}')
                    frame = read_candidate_frame(folder / 'candidates_10000.csv', cache_path=cache_path,
                                                 evaluator_key=report['cache_key'])
                    selection = CandidateSelection(tuple(frame.sequence), frame[['F1', 'F2']].to_numpy(),
                        tuple(frame.to_dict('records')), frame.tchebycheff_preference_index.to_numpy(),
                        frame.tchebycheff_score.to_numpy(), {})
                    cursor_rowid = manifest['cache_rowid']
                    cache_iterator = None
                else:
                    selection = _load_checked_legacy_selection(manifest, manifest_path, folder, intermediate,
                                                               config_path, report['cache_key'])
                    cursor_rowid = manifest['cache_rowid']
                    cache_iterator = None
            else:
                if cache_iterator is None and cursor_rowid:
                    seen.update(row[0] for row in connection.execute(
                        'SELECT sequence FROM predictions WHERE evaluator_key=? AND rowid<=?',
                        (report['cache_key'], cursor_rowid),
                    ))
                consume_known(fixed_samples(decoder))
                pool = CandidatePool()
                batches = summary['candidate_collection']['batches']
                needs_diversity = any(b.get('pool_rejected_similarity_count', 0) for b in batches)
                diversity = _DiversityIndex(generation.diversity_identity_threshold) if needs_diversity else None
                if diversity is not None:
                    for cohort in recent[-generation.recent_feedback_cycles:]:
                        for sequence in cohort:
                            diversity.add(sequence)
                decoded = 0
                for batch in batches:
                    count = int(batch['decoded_count'])
                    raw_stats = batch['raw_prediction_cache']
                    if (raw_stats['unique_count'] != count
                        or batch['optimized_prediction_cache']['cache_misses']):
                        raise ValueError('Legacy recovery requires recorded unique proposals and cached optimized predictions.')
                    if raw_stats['cache_hits']:
                        print(f'Recovery: replay cycle={number:03d} batch={batch["batch"]} to recover cache-hit positions.', flush=True)
                        generated = replay(number, batch['batch'], decoded, encoder, decoder, centres, origins, count)
                        sequences = tuple(generated.sequences)
                        if len(sequences) != count or len(set(sequences)) != count:
                            raise ValueError('Legacy replay proposal count differs from the saved batch.')
                        before = len(seen)
                        consume_known(sequences)
                        if len(seen) - before != raw_stats['cache_misses']:
                            raise ValueError('Legacy replay cache-hit count differs from the saved batch.')
                        values = []
                        for start in range(0, len(sequences), 800):
                            chunk = sequences[start:start + 800]
                            values.extend(connection.execute(
                                'SELECT sequence,payload FROM predictions WHERE evaluator_key=? AND sequence IN ('
                                + ','.join('?' for _ in chunk) + ')', (report['cache_key'], *chunk),
                            ).fetchall())
                        by_sequence = {s: json.loads(payload) for s, payload in values}
                        records = [by_sequence[s] for s in sequences]
                    else:
                        rows = [advance() for _ in range(count)]
                        sequences = tuple(row[0] for row in rows)
                        records = [row[1] for row in rows]
                    admitted = []
                    check_similarity = batch.get('pool_rejected_similarity_count', 0) > 0
                    for index, (sequence, record) in enumerate(zip(sequences, records, strict=True)):
                        if record['basic_feasible'] and (not check_similarity or diversity.accepts(sequence)):
                            if diversity is not None:
                                diversity.add(sequence)
                            admitted.append(index)
                    if len(admitted) != batch['pool_admitted_count']:
                        raise ValueError(f'Legacy admission mismatch: cycle {number}, batch {batch["batch"]}.')
                    preferences = (np.arange(count) + decoded) % len(guidance.preference_vectors)
                    pool.add(tuple(sequences[i] for i in admitted),
                             np.asarray([[records[i]['F1'], records[i]['F2']] for i in admitted]).reshape(-1, 2),
                             tuple(records[i] for i in admitted), preferences[admitted], guidance)
                    decoded += count
                    if (batch['batch'] + 1) % 10 == 0:
                        print(f'Recovery: cycle={number:03d} verified batches={batch["batch"] + 1}/{len(batches)}.', flush=True)
                sequences, objectives, records, preferences, scores = pool.arrays()
                selection = _annotate_selection(CandidateSelection(sequences, objectives, records, preferences, scores, {}),
                                                cycle=number, preferences=guidance.preference_vectors, selected_for_vae_update=False)
                if len(sequences) != summary['basic_candidate_count']:
                    raise ValueError(f'Legacy pool size mismatch: cycle {number}.')
                ranking = _four_target_feedback_scores(selection.records, quality)
                order = sorted(range(len(sequences)), key=lambda i: (float(ranking[i]), sequences[i]))[:10000]
                exported = pd.read_csv(folder / 'candidates_10000.csv')
                if tuple(sequences[i] for i in order) != tuple(exported.sequence):
                    raise ValueError(f'Legacy ranked-candidate mismatch: cycle {number}.')
                metadata_path = folder / 'vae_update/update_metadata.json'
                metadata = read_json(metadata_path) if metadata_path.exists() else {}
                recorded_validation = summary.get('validation_sequences', metadata.get('metrics', {}).get('validation_sequences'))
                if recorded_validation is None:
                    raise ValueError(f'Legacy validation state was not saved: cycle {number}.')
                actual_validation = _generated_validation_candidates(
                    pool, excluded_sequences=set(archive.arrays()[0]) | set(feedback.sequences) | validation,
                    count=max(1, round(generation.target_selected * update.validation_fraction)), seed=update.seed + number,
                )
                if tuple(recorded_validation) != actual_validation:
                    raise ValueError(f'Legacy held-out validation mismatch: cycle {number}.')
                if 'post_update_fixed_metrics' in summary['vae_update_result']:
                    consume_known(fixed_samples(Path(summary['vae_update_result']['decoder_path']), True))

            if len(selection.sequences) != summary['basic_candidate_count']:
                raise ValueError(f'Saved full selection size mismatch: cycle {number}.')
            archive.add_selection(selection)
            if len(archive) != summary['cross_cycle_candidate_count']:
                raise ValueError(f'Recovered archive size mismatch: cycle {number}.')
            if legacy:
                save_resume_cycle(intermediate, config_path, summary, selection, report['cache_key'], cursor_rowid)
            metadata_path = folder / 'vae_update/update_metadata.json'
            metadata = read_json(metadata_path) if metadata_path.exists() else {}
            held_out = summary.get('validation_sequences', metadata.get('metrics', {}).get('validation_sequences', []))
            validation.update(held_out)
            if summary.get('training_started', False) or 'trainer_accepted' in summary['vae_update_result']:
                for sequence in feedback.sequences:
                    feedback_uses[sequence] = feedback_uses.get(sequence, 0) + 1
            recent.append(feedback.sequences)
            recent = recent[-generation.recent_feedback_cycles:]
            if summary['vae_updated']:
                centres, origins = _choose_latent_centres(feedback, cycle=number,
                    count=int(config['vae'].get('latent_center_count', 256)), preference_count=len(guidance.preference_vectors))
                active_cycle = number
            encoder = Path(summary['active_encoder_after_cycle'])
            decoder = Path(summary['active_decoder_after_cycle'])
            summaries.append(summary)
            print(f'Recovery verified cycle={number:03d} archive={len(archive)}.', flush=True)
    finally:
        connection.close()
    return {'archive': archive, 'validation_archive': validation, 'feedback_use_counts': feedback_uses,
            'recent_feedback': recent, 'latent_centres': centres, 'latent_centre_origins': origins,
            'active_weights_training_cycle': active_cycle, 'cycle_summaries': summaries,
            'current_encoder': encoder, 'current_decoder': decoder}
