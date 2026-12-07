"""Validate exported cascade correctness evidence."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np

IDS = ('WDD', 'BHT', 'XLD', 'XJB', 'THR')
VECTOR_FIELDS = ('storage_start', 'storage_end', 'levels_start', 'levels_end',
    'external', 'inflow', 'release', 'low', 'high', 'controls', 'power', 'energy',
    'turbine', 'spill', 'net_head_m', 'local_generation_rewards',
    'local_reward_penalties', 'local_rewards', 'mixed_rewards')
SCALAR_REWARDS = ('reward', 'generation_reward', 'reward_penalty', 'global_reward', 'system_reward')
QUANTILES = ('min', 'median', 'p95', 'max')
EVIDENCE_SCHEMAS = ('cascade_correctness_v3', 'cascade_correctness_v2')
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _provenance_identity(payload):
    """Reject evidence whose declared identity does not match its configuration."""
    provenance, run_id = payload.get('provenance'), payload.get('run_id')
    if not isinstance(provenance, dict) or provenance.get('schema') != 'cascade_run_provenance_v1':
        raise ValueError('Evidence requires cascade_run_provenance_v1 provenance')
    if not isinstance(run_id, str) or len(run_id) != 64 or provenance.get('run_id') != run_id:
        raise ValueError('Evidence run_id must match its provenance identity')
    configuration = payload.get('configuration')
    if not isinstance(configuration, dict):
        raise ValueError('Evidence requires its original configuration')
    configured_provenance = configuration.get('provenance')
    if isinstance(configured_provenance, dict):
        configured_provenance = {key:value for key, value in configured_provenance.items()
            if key not in ('artifact_manifest', 'artifact_inventory', 'continuation_provenance',
                           'completion_record', 'artifact_manifest_integrity')}
    if (configuration.get('run_id') != run_id or
            configured_provenance != provenance):
        raise ValueError('Evidence provenance disagrees with its configuration')
    if payload.get('source_code_hashes') != provenance.get('source_code_hashes'):
        raise ValueError('Evidence source hashes disagree with provenance')
    if payload.get('data_hashes') != provenance.get('data_hashes'):
        raise ValueError('Evidence data hashes disagree with provenance')
    return provenance


def validate_evidence_manifest(evidence_path):
    """Verify the exclusive manifest that accompanies one evidence file."""
    path = Path(evidence_path)
    manifest_path = path.with_name('manifest.json')
    if not manifest_path.is_file():
        raise ValueError('Correctness evidence requires manifest.json beside it')
    from examples.train_cascade_parallel import verify_artifact_manifest
    manifest = verify_artifact_manifest(manifest_path)
    evidence = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('run_id') != evidence.get('run_id'):
        raise ValueError('Correctness manifest and evidence belong to different runs')
    return manifest


def _array(value, shape, name):
    try:
        result = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(name+' must be a finite array with shape '+str(shape)) from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite array with shape '+str(shape))
    return result


def _finite_tree(value, name='evidence'):
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, name+'.'+str(key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_tree(item, name)
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError(name+' contains a non-finite value')


def validate_payload(payload):
    """Validate observational evidence without changing source values."""
    if not isinstance(payload, dict) or payload.get('schema') not in EVIDENCE_SCHEMAS:
        raise ValueError('Expected evidence schema cascade_correctness_v3 (or readable v2)')
    if payload['schema'] == 'cascade_correctness_v3':
        _provenance_identity(payload)
        completion = payload.get('completion_status')
        if completion not in ('complete', 'failed', 'partial'):
            raise ValueError('Evidence completion_status must be complete, failed or partial')
        if completion == 'complete' and not isinstance(payload.get('completion'), dict):
            raise ValueError('Completed evidence requires its completion record')
        if payload.get('learning_objective') is None:
            raise ValueError('Evidence requires an explicit learning objective')
    _finite_tree(payload)
    runs = payload.get('runs')
    if not isinstance(runs, list) or not runs:
        raise ValueError('Evidence must contain a nonempty runs list')
    seeds = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError('Every run must be an evidence object')
        seed = run.get('seed')
        if isinstance(seed, bool) or not isinstance(seed, int) or seed in seeds:
            raise ValueError('Every run requires a distinct integer seed')
        seeds.add(seed)
        trajectory = run.get('trajectory')
        if not isinstance(trajectory, dict) or trajectory.get('seed') != seed:
            raise ValueError('Each run requires trajectory evidence with the same seed')
        steps = trajectory.get('steps')
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError('trajectory.steps must be a nonnegative integer')
        if trajectory.get('reservoir_ids') != list(IDS):
            raise ValueError('Trajectory reservoir_ids must be WDD/BHT/XLD/XJB/THR')
        physical = trajectory['physical']
        if not isinstance(physical, dict):
            raise ValueError('trajectory.physical must be an evidence object')
        for key in ('power_cap_mw', 'release_cap_m3s', 'turbine_cap_m3s',
                    'storage_min_m3', 'storage_max_m3', 'ecological_flow_m3s'):
            _array(physical[key], (5,), 'physical.'+key)
        if steps:
            series, independent = trajectory['series'], trajectory['independent']
            if len(series['date']) != steps:
                raise ValueError('series.date length must equal trajectory.steps')
            for key in VECTOR_FIELDS:
                _array(series[key], (steps, 5), 'series.'+key)
            for key in SCALAR_REWARDS:
                _array(series[key], (steps,), 'series.'+key)
            for key in ('mass_balance_residual_m3', 'mass_balance_tolerance_m3'):
                _array(independent[key], (steps, 5), 'independent.'+key)
            for key in ('cascade_mass_balance_residual_m3', 'cascade_mass_balance_tolerance_m3'):
                _array(independent[key], (steps,), 'independent.'+key)
            if (np.asarray(independent['mass_balance_tolerance_m3']) <= 0).any():
                raise ValueError('Independent mass-balance tolerances must be positive')
            if (np.asarray(independent['cascade_mass_balance_tolerance_m3']) <= 0).any():
                raise ValueError('Independent whole-cascade mass-balance tolerances must be positive')
            for key in SCALAR_REWARDS:
                _array(independent[key], (steps,), 'independent.'+key)
                _array(trajectory['reward_differences'][key], (steps,), 'reward_differences.'+key)
            for key in ('local_generation_rewards', 'local_reward_penalties', 'local_rewards', 'mixed_rewards'):
                _array(independent[key], (steps, 5), 'independent.'+key)
                _array(trajectory['reward_differences'][key], (steps, 5), 'reward_differences.'+key)
            for key in ('next_state_level_lower_m', 'next_state_level_upper_m',
                        'physical_low_m3s', 'physical_high_m3s'):
                rows = series.get(key)
                if rows is not None and any(row is not None for row in rows):
                    _array(rows, (steps, 5), 'series.'+key)
        for record in run.get('storage_records', []):
            if record.get('available', False):
                for key in ('initial_storage_m3', 'final_storage_m3', 'storage_change_m3'):
                    _array(record[key], (5,), 'storage_records.'+key)
        previous = 0
        for record in run.get('update_records', []):
            number = record['update']
            if isinstance(number, bool) or not isinstance(number, int) or number <= previous:
                raise ValueError('HAPPO update numbers must be positive and strictly increasing')
            previous = number
            actors = record['actors']
            if sorted(actor['agent_id'] for actor in actors) != list(range(5)):
                raise ValueError('Each HAPPO update requires five distinct actor summaries')
            for actor in actors:
                for key in ('used_factor', 'expected_factor', 'final_sampled_ratio'):
                    stats = actor[key]
                    if stats.get('count', 0):
                        _array([stats[q] for q in QUANTILES], (4,), key)
                for key in ('factor_max_abs_error', 'factor_max_relative_error'):
                    _array(actor[key], (), key)
        quality_scopes = [run.get('critic_quality')]
        quality_scopes.extend(record.get('critic_quality')
                              for record in run.get('update_records', []))
        for critic_quality in quality_scopes:
            if critic_quality is None:
                continue
            if not isinstance(critic_quality, dict) or not isinstance(critic_quality.get('channels', []), list):
                raise ValueError('critic_quality must be an evidence object with a channels list')
            previous_channel = -1
            for channel in critic_quality.get('channels', []):
                number = channel.get('value_channel') if isinstance(channel, dict) else None
                if (isinstance(number, bool) or not isinstance(number, int) or number < 0 or
                        number <= previous_channel):
                    raise ValueError('Critic value channels must be distinct nonnegative integers')
                previous_channel = number
                for name in ('critic_mc_pre', 'critic_mc_post'):
                    metrics = channel.get(name)
                    if metrics is not None:
                        if not isinstance(metrics, dict):
                            raise ValueError(name+' must be a metrics object')
                        for key, value in metrics.items():
                            if value is not None:
                                _array(value, (), name+'.'+key)
        previous_round = -1
        for record in run.get('evaluation_records', []):
            if not isinstance(record, dict):
                raise ValueError('Every evaluation record must be an object')
            number = record.get('evaluation_round')
            if (isinstance(number, bool) or not isinstance(number, int) or
                    number < 0 or number <= previous_round):
                raise ValueError('Evaluation rounds must be strictly increasing nonnegative integers')
            previous_round = number
            for key in ('training_steps', 'completed_window_count', 'successful_window_count', 'window_count'):
                value = record.get(key)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                    raise ValueError('evaluation_records.'+key+' must be a nonnegative integer or null')
            for key in ('evaluator_return', 'system_evaluator_return',
                        'learning_evaluator_return', 'ecological_flow_violation_rate'):
                value = record.get(key)
                if value is not None:
                    _array(value, (), 'evaluation_records.'+key)
            mixed = record.get('mixed_evaluator_returns')
            if mixed is not None:
                _array(mixed, (5,), 'evaluation_records.mixed_evaluator_returns')
        if run.get('operation_trajectory') is not None:
            _validate_operation_series(run)
    return runs


def _validate_operation_series(run):
    """Validate the full-calendar operation evidence and allow an executed prefix."""
    trajectory = run.get('operation_trajectory')
    if trajectory is None:
        trajectory = run['trajectory']
    if not isinstance(trajectory, dict):
        raise ValueError('operation_trajectory must be an evidence object')
    count = trajectory.get('steps', 0)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError('operation_trajectory.steps must be a nonnegative integer')
    series = trajectory.get('series', {})
    raw_dates = series.get('date', [])
    if len(raw_dates) != count:
        raise ValueError('Operation dates must match the recorded step count')
    try:
        dates = [date.fromisoformat(value) for value in raw_dates]
    except (TypeError, ValueError) as exc:
        raise ValueError('Operation dates must use the YYYY-MM-DD calendar format') from exc
    years = list(trajectory.get('source_years', []))
    if not years and dates:
        years = list(dict.fromkeys(day.year for day in dates))
    if (len(years) > 5 or len(set(years)) != len(years) or
            any(isinstance(year, bool) or not isinstance(year, int) or
                not 1 <= year <= 9999 for year in years)):
        raise ValueError('Operation source_years must contain at most five distinct calendar years')
    if any(day.year not in years for day in dates):
        raise ValueError('An operation date falls outside the recorded source years')
    if dates:
        for previous, current in zip(dates, dates[1:]):
            same_year = current.year == previous.year
            joined_year = (years.index(current.year) == years.index(previous.year)+1 and
                           (previous.month, previous.day) == (12, 31) and
                           (current.month, current.day) == (1, 1))
            # Historical outputs may include February 29; new runs skip it.
            february_join = (previous.month, previous.day, current.month, current.day) == (2, 28, 3, 1)
            if not ((same_year and ((current-previous).days == 1 or february_join)) or joined_year):
                raise ValueError('Operation dates must be daily and ordered within annual segments')
        for name in ('levels_end', 'levels_start', 'release'):
            _array(series[name], (count, 5), 'operation '+name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        validate_payload(json.loads(args.input.read_text(encoding='utf-8')))
        if (args.input.parent/'manifest.json').is_file():
            validate_evidence_manifest(args.input)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print('Validated '+str(args.input.resolve()))


if __name__ == '__main__':
    main()
