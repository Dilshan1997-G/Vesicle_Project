"""Compare the saved 45- and 1,000-epoch FeaStNet thickness runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def history_column(rows, field):
    return np.array([float(row[field]) for row in rows])


def compare(short, long):
    model_names = ('thickness_only', 'joint')
    display_names = ('Thickness only', 'Joint model')
    short_output, long_output = short / 'outputs', long / 'outputs'
    assert (short / 'inputs/frame_thickness_and_splits.csv').read_bytes() == (
        long / 'inputs/frame_thickness_and_splits.csv').read_bytes()
    lines = ['# Thickness trial at 45 and 1,000 epochs', '',
             'Both runs used the same 475 pore meshes, intact-MD labels, and temporal split. '
             'Each joint model starts from the best thickness-only checkpoint of its own run.', '',
             '| Model | Epochs run | Best epoch | Test half-thickness RMSE (nm) | Test half-thickness MAE (nm) | Test R² |',
             '|---|---:|---:|---:|---:|---:|']
    metrics = {}
    for model, label in zip(model_names, display_names):
        for folder, epochs in ((short_output, 45), (long_output, 1000)):
            data = json.loads((folder / model / 'metrics.json').read_text(encoding='utf-8'))
            metrics[model, epochs] = data
            assert data['epochs_completed'] == epochs
            test = data['test']
            lines.append(f'| {label} | {epochs} | {data["best_epoch"]} | {test["thickness_rmse_nm"]:.5f} | '
                         f'{test["thickness_mae_nm"]:.5f} | {test["thickness_r2"]:.4f} |')
    lines += ['', '## Joint-model reconstruction', '',
              '| Epochs run | Position RMSE (nm) | Pore-rim RMSE (nm) | Decoded vs. intact half-thickness RMSE (nm) | Decoded vs. z₁ half-thickness RMSE (nm) |',
              '|---|---:|---:|---:|---:|']
    for epochs in (45, 1000):
        joint = metrics['joint', epochs]['test']
        lines.append(f'| {epochs} | {joint["position_rmse_nm"]:.4f} | {joint["rim_rmse_nm"]:.4f} | '
                     f'{joint["decoded_vs_intact_rmse_nm"]:.5f} | {joint["decoded_vs_z1_rmse_nm"]:.5f} |')
    lines += ['', '[Validation curves and selected checkpoints](outputs/figures/convergence_45_vs_1000.png)',
              '', '[All 1,000-epoch results and figures](README.md)']
    (long / 'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for i, (model, label) in enumerate(zip(model_names, display_names)):
        for j, (field, ylabel) in enumerate((('loss', 'Validation objective'),
                                            ('thickness_rmse_nm', 'Validation half-thickness RMSE (nm)'))):
            ax = axes[i, j]
            for folder, epochs, color in ((long_output, 1000, '#28799e'), (short_output, 45, '#c46b2b')):
                rows = read_csv(folder / model / 'history.csv')
                epochs_data = history_column(rows, 'epoch')
                values = history_column(rows, f'validation_{field}')
                ax.plot(epochs_data, values, linewidth=1, color=color, label=f'{epochs:,}-epoch run')
                best = metrics[model, epochs]['best_epoch']
                ax.scatter(best, values[best - 1], color=color, edgecolor='white', linewidth=.7, s=40, zorder=3)
            ax.set(title=label, xlabel='Epoch', ylabel=ylabel, xscale='log', yscale='log')
            ax.grid(alpha=.2, which='both')
            ax.legend(frameon=False)
    fig.suptitle('Validation during training · Dots mark selected checkpoints')
    fig.savefig(long_output / 'figures/convergence_45_vs_1000.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('short', type=Path)
    parser.add_argument('long', type=Path)
    args = parser.parse_args()
    compare(args.short, args.long)
