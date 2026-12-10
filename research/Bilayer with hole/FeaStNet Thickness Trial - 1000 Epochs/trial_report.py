import math

import matplotlib.pyplot as plt
import numpy as np

from utils.dataset import csv_rows, write_csv


def column(rows, field):
    return np.array([float(row[field]) for row in rows])


def save(fig, path):
    fig.savefig(path, dpi=160)
    plt.close(fig)


def additional_figures(output, figures, test):
    rows = csv_rows(output / 'joint' / 'history.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, field, title in zip(axes, ('thickness_loss', 'xyz_loss'),
                                ('Half-thickness loss', 'Reconstruction loss')):
        for split, label, color in (('train', 'Training', '#28799e'),
                                     ('validation', 'Validation', '#c46b2b')):
            ax.plot(column(rows, 'epoch'), column(rows, f'{split}_{field}'), label=label, color=color)
        ax.set(xlabel='Joint training epoch', ylabel='Normalized mean squared error', title=title)
        ax.set_yscale('log')
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    save(fig, figures / 'joint_loss_components.png')

    rows = test['joint']
    intact = column(rows, 'reference_half_thickness_nm')
    predicted = column(rows, 'predicted_half_thickness_nm')
    decoded = column(rows, 'decoded_half_thickness_nm')
    pore = column(rows, 'pore_half_thickness_nm')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    lo, hi = min(intact.min(), predicted.min(), decoded.min()), max(intact.max(), predicted.max(), decoded.max())
    for ax, x, title in ((axes[0], intact, 'Decoded mesh vs. intact MD'),
                         (axes[1], predicted, 'Decoded mesh vs. latent prediction')):
        ax.plot([lo, hi], [lo, hi], '--', color='#576273', linewidth=1)
        ax.scatter(x, decoded, color='#28799e', alpha=.72, s=18)
        ax.set(xlabel='Reference half-thickness (nm)' if ax is axes[0] else 'Half-thickness from $z_1$ (nm)',
               ylabel='Half-thickness from decoded mesh (nm)', title=title)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.2)
    save(fig, figures / 'decoded_thickness_agreement.png')

    stages = list(dict.fromkeys(row['stage'] for row in rows))
    stage_metrics = []
    for stage in stages:
        mask = np.array([row['stage'] == stage for row in rows])
        stage_metrics.append(dict(stage=stage, frames=int(mask.sum()), **{
            f'{name}_rmse_nm': float(np.sqrt(np.mean((values[mask] - intact[mask])**2)))
            for name, values in (('thickness_only', column(test['thickness_only'], 'predicted_half_thickness_nm')),
                                 ('joint', predicted), ('decoded', decoded), ('input_pore', pore))}))
    write_csv(output / 'test_metrics_by_stage.csv', stage_metrics)
    fig, ax = plt.subplots(figsize=(9, 4.4), layout='constrained')
    x = np.arange(len(stages))
    for offset, name, label, color in ((-.27, 'thickness_only', 'Thickness-only model', '#28799e'),
                                      (-.09, 'joint', 'Joint model', '#a45166'),
                                      (.09, 'decoded', 'Decoded mesh', '#8073ae'),
                                      (.27, 'input_pore', 'Direct from input pore mesh', '#78915b')):
        ax.bar(x + offset, column(stage_metrics, f'{name}_rmse_nm'), .17, label=label, color=color)
    ax.set(xticks=x, xticklabels=[f'Step {stage[4:7]}' for stage in stages],
           xlabel='Equilibration stage', ylabel='Test half-thickness RMSE (nm)')
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis='y', alpha=.2)
    save(fig, figures / 'thickness_error_by_stage.png')


def report(root, output, metrics, test, qc):
    rows = csv_rows(root / 'inputs' / 'frame_thickness_and_splits.csv')
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation', 'test', 'excluded_gap')}
    lines = ['# FeaStNet thickness trial', '',
             f'**{len(rows)} equilibration frames** from Step 6.2 frame 30 through Step 6.6. The split used '
             f'{counts["train"]} training, {counts["validation"]} validation, {counts["test"]} test, and '
             f'{counts["excluded_gap"]} gap frames. The test blocks come from the same MD trajectory.', '',
             'The encoder reads the whole-vesicle mesh with the 50-node pore. The target is one half-thickness '
             'per intact frame, calculated as half the difference between the mean outer and inner PO4 radii. '
             'Training-set statistics standardize the target for z₁. The decoder uses both latent values and '
             'the supplied mesh connectivity to reconstruct lipid coordinates.', '',
             '## Held-out half-thickness', '',
             '| Model | Selected epoch | Epochs run | RMSE (nm) | MAE (nm) | R² |',
             '|---|---:|---:|---:|---:|---:|']
    for key, label in (('thickness_only', 'Thickness only'), ('joint', 'Thickness and reconstruction')):
        result = metrics[key]
        m = result['test']
        lines.append(f'| {label} | {result["best_epoch"]} | {result["epochs_completed"]} | '
                     f'{m["thickness_rmse_nm"]:.5f} | {m["thickness_mae_nm"]:.5f} | {m["thickness_r2"]:.4f} |')
    joint = metrics['joint']['test']
    lines += ['', f'The training-mean baseline has RMSE **{joint["training_mean_baseline_rmse_nm"]:.5f} nm**. '
              f'Measuring the input pore mesh directly gives RMSE **{joint["pore_radius_formula_baseline_rmse_nm"]:.5f} nm**.',
              '', '## Convergence', '',
              '| Model | Training objective, first → last | Validation objective, first → selected → last |',
              '|---|---:|---:|']
    for key, label in (('thickness_only', 'Thickness only'), ('joint', 'Joint')):
        history = csv_rows(output / key / 'history.csv')
        first, last = history[0], history[-1]
        best = history[metrics[key]['best_epoch'] - 1]
        lines.append(f'| {label} | {float(first["train_loss"]):.4f} → {float(last["train_loss"]):.4f} | '
                     f'{float(first["validation_loss"]):.4f} → {float(best["validation_loss"]):.4f} → '
                     f'{float(last["validation_loss"]):.4f} |')
    contacts = sum(any(row[k] for k in ('interleaflet_contacts', 'pore_patch_contacts', 'same_leaflet_contacts'))
                   for row in qc)
    lines += ['', 'The two runs have different objectives. Compare each curve within its own run. '
              'The joint model starts from the selected thickness-only checkpoint and uses a reconstruction weight of 1.',
              '', '## Held-out reconstruction', '',
              f'The position RMSE is **{joint["position_rmse_nm"]:.3f} nm** overall and '
              f'**{joint["rim_rmse_nm"]:.3f} nm** at the pore rim. The geometric screen found triangle contacts '
              f'in **{contacts} of {len(qc)}** decoded meshes.', '',
              f'Half-thickness measured on the decoded mesh has RMSE **{joint["decoded_vs_intact_rmse_nm"]:.5f} nm** '
              f'from the intact MD target and **{joint["decoded_vs_z1_rmse_nm"]:.5f} nm** from the z₁ prediction. '
              'These are separate measurements. The loss supervises the latent prediction and the lipid positions.', '',
              '## Figures', '']
    for name, title in (('learning_curves', 'Training and validation learning curves'),
                        ('joint_loss_components', 'Joint loss components'),
                        ('held_out_thickness', 'Thickness trace, parity plot, residuals, and residual histogram'),
                        ('thickness_error_by_stage', 'Thickness RMSE by equilibration stage'),
                        ('decoded_thickness_agreement', 'Thickness of the decoded mesh'),
                        ('reconstruction_examples', 'Example reconstructions and position error maps'),
                        ('reconstruction_errors', 'Position errors by mesh region')):
        lines.append(f'- [{title}](outputs/figures/{name}.png)')
    lines += ['', '## Saved run files', '',
              '- `inputs/frame_thickness_and_splits.csv` contains all reference labels and split assignments.',
              '- Each model folder contains settings, per-epoch losses, best and final checkpoints, predictions, and metrics.',
              '- `outputs/joint/reconstructed_ply` contains the test meshes. The triangle-contact screen is in `outputs/joint/reconstruction_geometry_qc.csv`.',
              '- `outputs/test_metrics_by_stage.csv` contains the held-out stage results.']
    (root / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
