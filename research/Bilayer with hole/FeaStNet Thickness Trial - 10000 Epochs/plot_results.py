import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


root = Path(__file__).resolve().parent
source = root / 'outputs'
output = root / '10000 Epoch Results and Graphs'
output.mkdir(exist_ok=True)
blue, orange, green, violet, ink = '#236589', '#ad4c27', '#3f774e', '#7557a1', '#233041'
plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'bold', 'axes.spines.top': False,
                     'axes.spines.right': False, 'text.color': ink, 'axes.labelcolor': ink,
                     'axes.titlepad': 13, 'legend.frameon': False})


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def col(rows, key):
    return np.array([float(row[key]) for row in rows])


models = ('thickness_only', 'joint')
metrics = {m: json.loads((source / m / 'metrics.json').read_text()) for m in models}
history = {m: read_csv(source / m / 'history.csv') for m in models}
test = {m: [r for r in read_csv(source / m / 'predictions.csv') if r['split'] == 'test'] for m in models}
assert all(metrics[m]['epochs_completed'] == len(history[m]) == 10000 for m in models)
assert [r['row'] for r in test['joint']] == [r['row'] for r in test['thickness_only']]
assert len(test['joint']) == 79
rows = test['joint']
intact = col(rows, 'reference_half_thickness_nm')
pred = col(rows, 'predicted_half_thickness_nm')
decoded = col(rows, 'decoded_half_thickness_nm')
pore = col(rows, 'pore_half_thickness_nm')
only = col(test['thickness_only'], 'predicted_half_thickness_nm')
j = metrics['joint']['test']
e = metrics['thickness_only']['test']


def chart(title, x, y, width=8.4):
    fig, ax = plt.subplots(figsize=(width, 4.8), layout='constrained')
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    return fig, ax


guide = []


def save(fig, name, title, explanation):
    fig.savefig(output / name, dpi=175, facecolor='white')
    plt.close(fig)
    guide.append((name, title, explanation))


def learning(model, field, title, ylabel, name, description):
    fig, ax = chart(title, 'Training epoch (log scale)', ylabel)
    h = history[model]
    epochs = col(h, 'epoch')
    for split, label, color in (('train', 'Training frames', blue), ('validation', 'Validation frames', orange)):
        ax.plot(epochs, col(h, f'{split}_{field}'), color=color, lw=1.3, label=label)
    best = metrics[model]['best_epoch']
    ax.axvline(best, lw=1.3, color=ink, linestyle='--', label=f'Selected checkpoint (epoch {best})')
    ax.set(xscale='log', xticks=[1, 10, 100, 1000, 10000], xlim=(1, 10500))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.legend(loc='upper right')
    save(fig, name, title, description)


learning('thickness_only', 'thickness_rmse_nm', 'Thickness-only model learning curve',
         'Half-thickness RMSE (nm)', '01_thickness_only_learning.png',
         'The dashed line marks the epoch selected by validation error.')
learning('joint', 'loss', 'Joint model learning curve', 'Combined training objective (unitless)',
         '02_joint_model_learning.png',
         'The objective combines thickness and reconstruction errors. Validation loss improved quickly, then more slowly.')
learning('joint', 'position_rmse_nm', 'How reconstruction error changed during training', 'Lipid position RMSE (nm)',
         '03_reconstruction_learning.png', 'Lower values mean the reconstructed lipid positions are closer to the input mesh.')
learning('joint', 'thickness_rmse_nm', 'How thickness error changed during joint training', 'Half-thickness RMSE (nm)',
         '04_joint_thickness_learning.png', 'The dashed line marks the checkpoint selected using the combined validation objective.')

fig, ax = chart('Half-thickness on held-out MD frames', 'Held-out frame sequence (grouped by MD step)', 'Half-thickness (nm)', 9.2)
start = 0
stages = list(dict.fromkeys(r['stage'] for r in rows))
for stage in stages:
    count = sum(r['stage'] == stage for r in rows)
    stop = start + count
    x = np.arange(start + 1, stop + 1)
    for values, label, color, line in ((intact, 'Reference from intact MD', ink, '-'),
                                        (pred, 'Joint model prediction', blue, '--'),
                                        (only, 'Thickness-only prediction', orange, ':')):
        ax.plot(x, values[start:stop], color=color, ls=line, lw=1.65, label=label if start == 0 else None)
    ax.axvline(start + .5, color='#ccd4db', lw=.8)
    ax.text((start + stop + 1)/2, .96, f'Step {stage[4:7]}', ha='center', va='top', transform=ax.get_xaxis_transform())
    start = stop
ax.margins(y=.14)
ax.legend(loc='lower right')
save(fig, '05_thickness_by_test_frame.png', 'Half-thickness by test frame', 'Each group shows the held-out frames from one equilibration step.')

fig, ax = chart('Predicted vs. reference half-thickness', 'Reference half-thickness from intact MD (nm)', 'Predicted half-thickness (nm)', 7.3)
low, high = min(intact.min(), pred.min(), only.min()), max(intact.max(), pred.max(), only.max())
ax.plot([low, high], [low, high], color=ink, ls='--', lw=1, label='Perfect agreement')
ax.scatter(intact, only, s=26, color=orange, alpha=.65, label='Thickness-only model')
ax.scatter(intact, pred, s=26, color=blue, alpha=.65, label='Joint model')
ax.set_aspect('equal', adjustable='datalim')
ax.legend(loc='upper left')
save(fig, '06_predicted_vs_reference.png', 'Predicted vs. reference half-thickness', 'Points closer to the dashed line have smaller prediction errors.')

fig, ax = chart('Distribution of thickness prediction errors', 'Predicted minus reference half-thickness (nm)', 'Number of held-out frames')
errors = [only - intact, pred - intact]
extent = max(np.abs(err).max() for err in errors)
for err, color, label in zip(errors, (orange, blue), ('Thickness-only model', 'Joint model')):
    ax.hist(err, bins=np.linspace(-extent, extent, 17), histtype='step', linewidth=2, color=color, label=label)
ax.axvline(0, color=ink, ls='--', lw=1, label='Zero error')
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend()
save(fig, '07_thickness_error_distribution.png', 'Thickness error distribution', 'Values below zero mean the model predicted too little thickness.')

fig, ax = chart('Half-thickness accuracy on the same 79 test frames', 'Method', 'Half-thickness RMSE vs. intact MD (nm)', 9.2)
labels = ['Thickness-only\nprediction', 'Joint model\nprediction', 'Measured on\nreconstructed mesh', 'Measured directly on\ninput pore mesh']
bars = ax.bar(labels, [np.sqrt(np.mean((a - intact)**2)) for a in (only, pred, decoded, pore)], color=[orange, blue, violet, green])
ax.bar_label(bars, fmt='%.4f', padding=4)
ax.margins(y=.22)
save(fig, '08_test_thickness_accuracy.png', 'Test thickness accuracy', 'Lower bars mean closer agreement with the intact MD reference.')

fig, ax = chart('Reconstructed thickness vs. joint model prediction', 'Half-thickness predicted by z₁ (nm)', 'Half-thickness measured on reconstructed mesh (nm)', 7.3)
lo, hi = min(pred.min(), decoded.min()), max(pred.max(), decoded.max())
ax.plot([lo, hi], [lo, hi], color=ink, ls='--', lw=1, label='Perfect agreement')
ax.scatter(pred, decoded, s=28, color=violet, alpha=.7, label='Held-out frame')
ax.set_aspect('equal', adjustable='datalim')
ax.legend(loc='upper left')
save(fig, '09_reconstructed_thickness_agreement.png', 'Reconstructed thickness agreement', 'Shows whether the rebuilt vesicle has the thickness predicted by z₁.')

fig, ax = chart('Where the reconstructed shape had the largest error', 'Mesh region', 'Lipid position RMSE on test frames (nm)')
bars = ax.bar(['All lipids', 'Inner leaflet\naway from rim', 'Outer leaflet\naway from rim', 'Pore rim'],
              [j[k] for k in ('position_rmse_nm', 'inner_rmse_nm', 'outer_rmse_nm', 'rim_rmse_nm')],
              color=[blue, blue, blue, orange])
ax.bar_label(bars, fmt='%.3f', padding=4)
ax.margins(y=.2)
save(fig, '10_reconstruction_error_by_region.png', 'Reconstruction error by mesh region', 'The pore rim had the largest position error.')

with (output / 'held_out_frame_results.csv').open('w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(['stage', 'frame', 'intact_half_thickness_nm', 'thickness_only_prediction_nm',
                     'joint_prediction_nm', 'decoded_half_thickness_nm', 'input_pore_half_thickness_nm',
                     'joint_lipid_position_rmse_nm', 'joint_pore_rim_position_rmse_nm'])
    writer.writerows(zip((r['stage'] for r in rows), (r['frame'] for r in rows), intact, only, pred,
                         decoded, pore, col(rows, 'position_rmse_nm'), col(rows, 'rim_rmse_nm')))

qc = read_csv(source / 'joint/reconstruction_geometry_qc.csv')
contacts = sum(any(int(r[k]) for k in ('interleaflet_contacts', 'pore_patch_contacts', 'same_leaflet_contacts')) for r in qc)
notes = ['# FeaStNet thickness results · 10,000 epochs', '',
         'Both models trained for 10,000 epochs on the same 475-frame equilibration dataset. '
         'The split used 279 training frames, 65 validation frames, 79 test frames, and 52 frames as gaps. '
         'All test results below use the selected validation checkpoints.', '',
         'The target is membrane **half-thickness**, h. Full thickness is 2h. '
         'RMSE is the typical size of the error, with extra weight on large errors. Lower is better.', '',
         '| Method | Selected epoch | Test half-thickness RMSE (nm) | Test half-thickness MAE (nm) | R² |',
         '|---|---:|---:|---:|---:|',
         f'| Thickness-only model | {metrics["thickness_only"]["best_epoch"]} | {e["thickness_rmse_nm"]:.5f} | {e["thickness_mae_nm"]:.5f} | {e["thickness_r2"]:.4f} |',
         f'| Joint thickness and reconstruction model | {metrics["joint"]["best_epoch"]} | {j["thickness_rmse_nm"]:.5f} | {j["thickness_mae_nm"]:.5f} | {j["thickness_r2"]:.4f} |',
         f'| Measured on the reconstructed mesh | {metrics["joint"]["best_epoch"]} | {j["decoded_vs_intact_rmse_nm"]:.5f} | {np.abs(decoded-intact).mean():.5f} | — |',
         f'| Measured directly on the input pore mesh | — | {j["pore_radius_formula_baseline_rmse_nm"]:.5f} | {np.abs(pore-intact).mean():.5f} | — |', '',
         'The table lists the checkpoints selected by validation loss. The joint model’s combined validation loss dropped quickly and improved more slowly later.', '',
         f'The reconstructed mesh had **{j["position_rmse_nm"]:.3f} nm** position RMSE overall and **{j["rim_rmse_nm"]:.3f} nm** at the pore rim. '
         f'The reconstructed half-thickness differed from the z₁ prediction by **{j["decoded_vs_z1_rmse_nm"]:.4f} nm RMSE**. '
         f'Triangle contacts were detected in **{contacts} of {len(qc)}** test reconstructions.', '',
         '[Per-frame test results](held_out_frame_results.csv)', '', '## Graphs', '']
notes += [f'- {explanation} [{title}]({name})' for name, title, explanation in guide]
(output / 'RESULTS.md').write_text('\n'.join(notes) + '\n', encoding='utf-8')
print(f'Saved {len(guide)} labeled figures, results, and {len(rows)} test rows to {output}')
