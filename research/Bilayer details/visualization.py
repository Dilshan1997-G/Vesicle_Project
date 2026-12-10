from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_results(rows, run_dir):
    stages = list(dict.fromkeys(row['stage'] for row in rows))
    fig, axes = plt.subplots(len(stages), 1, figsize=(13, 2.4 * len(stages)), squeeze=False)
    for ax, stage in zip(axes[:, 0], stages):
        selected = [r for r in rows if r['stage'] == stage]
        x = [r['frame'] for r in selected]
        for key, color in [('inner', '#2463a6'), ('outer', '#c35625'), ('uncertain', '#777777')]:
            ax.plot(x, [r[key] for r in selected], label=key.capitalize(), color=color, linewidth=.8)
        ax.axhline(selected[0]['total_lipids'], label='Total', color='#348454', linestyle='--', linewidth=.8)
        ax.set(title=stage, xlabel='Local saved-frame index', ylabel='Lipids', ylim=(-50, 3700))
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=4, loc='upper right')
    fig.suptitle('Original MD: leaflet counts with uncertain lipids retained', y=1.002)
    fig.tight_layout()
    fig.savefig(Path(run_dir) / 'plots' / 'leaflet_counts_by_stage.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    x = np.arange(len(rows))
    for key, color in [('inner', '#2463a6'), ('outer', '#c35625')]:
        axes[0].plot(x, [r[key] for r in rows], label=key.capitalize(), color=color, linewidth=.6)
    axes[1].plot(x, [r['uncertain'] for r in rows], color='#777777', linewidth=.6)
    start = 0
    for stage in stages:
        count = sum(r['stage'] == stage for r in rows)
        for ax in axes:
            ax.axvline(start, linestyle='--', color='black', alpha=.25, linewidth=.5)
        start += count
    axes[0].set(ylabel='Confident leaflet counts', title='Stage-ordered snapshots (not continuous physical time)')
    axes[0].legend()
    axes[1].set(xlabel='Global saved-snapshot index; includes minimization and repeated endpoints', ylabel='Uncertain lipids')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(Path(run_dir) / 'plots' / 'leaflet_counts_overview.png', dpi=170)
    plt.close(fig)
