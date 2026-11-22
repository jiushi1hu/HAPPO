"""Render learning, performance, operation trajectories and water allocation."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import plot_cascade_parallel as log_reader


FIGURE_CATEGORIES = ('learning', 'performance', 'trajectories', 'water_allocation')
IDS = ('WDD', 'BHT', 'XLD', 'XJB', 'THR')
HAPPO_COLOR = '#c0392b'


def _make_learning(run, histories, grids):
    import matplotlib.pyplot as plt

    grid = np.unique(np.concatenate(grids))
    aligned = np.full((len(histories), len(grid)), np.nan)
    for index, (rounds, rows) in enumerate(zip(grids, histories)):
        aligned[index, np.searchsorted(grid, rounds)] = [
            log_reader._finite_return(row['system_evaluator_return'], 'system_evaluator_return')
            if row['status'] == 'ok' else np.nan for row in rows]
    configured = run.get('configured_seeds', run['seeds'])
    valid = np.isfinite(aligned).all(axis=0) & (len(histories) == len(configured))
    mean = np.full(len(grid), np.nan)
    mean[valid] = aligned[:, valid].mean(axis=0)
    figure, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(grid, mean, color=HAPPO_COLOR, lw=2, marker='.', label='HAPPO mean')
    if len(histories) > 1:
        sd = np.full(len(grid), np.nan)
        sd[valid] = aligned[:, valid].std(axis=0, ddof=1)
        ax.fill_between(grid, mean-sd, mean+sd, color=HAPPO_COLOR, alpha=.18, label='HAPPO ±1 SD')
    if (~valid).any():
        ax.scatter(grid[~valid], np.full((~valid).sum(), .03), transform=ax.get_xaxis_transform(),
                   color=HAPPO_COLOR, marker='x', label='Incomplete round')
    ax.set(xlabel='Evaluation round', ylabel='Discounted system return',
           title='System return on three fixed training windows')
    ax.grid(alpha=.2)
    ax.legend()
    return figure


def _held_out(run):
    rows = [row for row in run.get('final_evaluations', [])
            if row.get('completed') and row.get('physical_feasible')]
    if not rows:
        raise ValueError('No completed held-out HAPPO evaluation')
    return sorted(rows, key=lambda row: row['seed'])


def _make_performance(run):
    import matplotlib.pyplot as plt

    metrics = (
        ('hydropower_generation_TWh', 1., 'Hydropower generation (TWh)'),
        ('ecological_violation_rate', 100., 'Ecological violation rate (%)'),
        ('ecological_deficit_volume_m3', 1e-9, 'Cumulative ecological deficit (billion m³)'),
    )
    rows = _held_out(run)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, (key, scale, label) in zip(axes, metrics):
        seeds = [row['seed'] for row in rows if row[key] is not None]
        values = [row[key]*scale for row in rows if row[key] is not None]
        ax.scatter(seeds, values, color=HAPPO_COLOR, label='HAPPO')
        ax.set(xlabel='Seed', ylabel=label)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=.2)
    axes[0].legend()
    figure.suptitle('Held-out operational performance · {} days'.format(run['episode_horizon_days']))
    return figure


def _make_water_allocation(run):
    import matplotlib.pyplot as plt

    rows = _held_out(run)
    change = np.asarray([row['storage_change_m3'] for row in rows], dtype=float)/1e9
    if change.shape != (len(rows), len(IDS)) or not np.isfinite(change).all():
        raise ValueError('Storage change must contain five finite reservoir values per seed')
    figure, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    positions = np.arange(len(IDS))
    ax.bar(positions, change.mean(axis=0), width=.32, color=HAPPO_COLOR, alpha=.7, label='HAPPO mean')
    ax.scatter(np.broadcast_to(positions, change.shape), change,
               color=HAPPO_COLOR, edgecolor='white', linewidth=.5, s=20, zorder=3)
    ax.axhline(0, color='0.3', lw=.8)
    ax.set(xticks=positions, xticklabels=IDS, ylabel='Final − initial storage (billion m³)',
           title='Held-out water allocation by reservoir')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    return figure


def _make_trajectories(run, seed):
    from examples.plot_daily_change_diagnostics import load_daily_change_csv, make_operation_figure

    if seed is None:
        seed = run.get('configured_seeds', run['seeds'])[0]
    row = next((row for row in _held_out(run) if row['seed'] == seed), None)
    if row is None:
        raise ValueError('No completed held-out trajectory for seed '+str(seed))
    trajectory = run.get('figure_trajectory')
    if trajectory is not None:
        dates = [date.fromisoformat(day) for day in trajectory['dates']]
        series = dict(trajectory, dates=dates, years=[day.year for day in dates],
                      levels=np.asarray(trajectory['levels_end']),
                      releases=np.asarray(trajectory['release']))
    else:
        files = run.get('daily_change_diagnostics', {}).get('files', {}).get(str(seed), {})
        if not files.get('csv'):
            raise ValueError('Run does not record a held-out daily CSV for seed '+str(seed))
        path = Path(files['csv'])
        if not path.is_file() and run.get('log_directory'):
            path = Path(run['log_directory'])/path.name
        series = load_daily_change_csv(path)
    dates = series['dates']
    if (series['seed'] != seed or len(dates) != row['episode_horizon_days'] or
            dates[0].isoformat() != row['start_date'] or dates[-1].isoformat() != row['end_date'] or
            list(dict.fromkeys(series['years'])) != row['source_years']):
        raise ValueError('Daily trajectory disagrees with the recorded held-out evaluation')
    return make_operation_figure({'HAPPO seed '+str(seed): series})


def make_figures(run, categories=FIGURE_CATEGORIES, trajectory_seed=None):
    import matplotlib.pyplot as plt

    algorithm = run.get('algorithm', run.get('algorithm_name', 'happo'))
    if not isinstance(algorithm, str) or algorithm.lower() != 'happo':
        raise ValueError('Expected a HAPPO run')
    _, histories, grids = log_reader.periodic_histories(run)
    if not log_reader.violation_metrics_available(run):
        raise ValueError('Plotting requires actual periodic violation counts')

    builders = dict(learning=lambda: _make_learning(run, histories, grids),
                    performance=lambda: _make_performance(run),
                    trajectories=lambda: _make_trajectories(run, trajectory_seed),
                    water_allocation=lambda: _make_water_allocation(run))
    figures = {}
    try:
        for name in categories:
            figures[name] = builders[name]()
    except Exception:
        for figure in figures.values():
            plt.close(figure)
        raise
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode-log', type=Path, help='Read a saved JSONL run instead of standard input')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--output-dir', type=Path)
    destination.add_argument('--output-stem', type=Path)
    parser.add_argument('--categories', nargs='+', choices=FIGURE_CATEGORIES,
                        default=FIGURE_CATEGORIES)
    parser.add_argument('--trajectory-seed', type=int)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    categories = tuple(dict.fromkeys(args.categories))
    paths = {name: (args.output_dir/(name+'.png') if args.output_dir is not None else
                    args.output_stem.with_name(args.output_stem.stem+'_'+name+'.png'))
             for name in categories}
    try:
        for path in paths.values():
            if path.exists():
                raise ValueError('Output already exists: '+str(path))
        if args.episode_log is None:
            run = json.load(sys.stdin)
        else:
            run = log_reader.load_episode_log(args.episode_log)
            run['log_directory'] = str(args.episode_log.resolve().parent)
        figures = make_figures(run, categories, args.trajectory_seed)
        try:
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as stream:
                    figures[name].savefig(stream, format='png', dpi=160)
                print(str(path.resolve()))
        finally:
            for figure in figures.values():
                plt.close(figure)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
