import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    with (run / 'histogram_settings.csv').open(encoding='utf-8') as stream:
        settings = list(csv.DictReader(stream))
    diagnostics = []
    for row in rows:
        key = '{}_{:05d}'.format(row['stage'], int(row['frame']))
        with np.load(run / 'assignments' / (key + '.npz')) as data:
            for prefix, center, threshold_key, radius_key in [
                    ('po4_cog', 'po4_cog', 'po4_thresholds_nm', 'po4_radii_nm'),
                    ('lipid_com', 'lipid_com', 'com_thresholds_nm', 'com_radii_nm')]:
                threshold = data[threshold_key]
                valid_count = len(threshold)
                if row[prefix+'_clear_valley'] == 'True':
                    reason = 'accepted_under_current_rules'
                elif valid_count < 4:
                    reasons = sorted({r['reason'] for r in settings if r['stage'] == row['stage'] and r['frame'] == row['frame'] and r['center'] == center and r['accepted'] == 'False'})
                    reason = 'too_few_clear_settings: ' + ', '.join(reasons)
                else:
                    reason = 'numerical_threshold_spread_above_0.30nm'
                disagree = int(((data[radius_key] >= threshold.min()) & (data[radius_key] < threshold.max())).sum()) if valid_count else 0
                diagnostics.append({'stage': row['stage'], 'frame': row['frame'],
                                    'center': center, 'accepted': row[prefix+'_clear_valley'],
                                    'valid_histogram_settings': valid_count,
                                    'raw_radial_assignments_disagree_across_valid_thresholds': disagree,
                                    'reason': reason})
    with (run / 'acceptance_diagnostics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    counts = [sum(r[prefix+'_clear_valley'] == 'True' for r in rows) for prefix in ['po4_cog', 'lipid_com']]
    special = next(r for r in diagnostics if r['stage'] == 'step7_production' and r['frame'] == '101' and r['center'] == 'po4_cog')
    text = ['# Center and radius findings', '',
            '**The two proposed centers are very close in these 42 snapshots, but a clear radial separation does not exist in every frame.**', '',
            '- PO4 center: {} of 42 frames pass the chosen valley-stability criteria.'.format(counts[0]),
            '- Lipid mass center: {} of 42 frames pass.'.format(counts[1]),
            '- Maximum center difference: {:.6f} nm. These are two closely related averaging definitions, not proof that either is the exact geometric center.'.format(max(float(r['center_difference_nm']) for r in rows)), '',
            '## Difficult step 6.2 frame 26', '',
            'Both centers give broad, overlapping radius distributions. With light smoothing, the valley is about 80% of the smaller peak height rather than a deep gap. With stronger smoothing, two prominent peaks may not remain. None of the six primary-center settings passes the clear-valley criteria. The center difference is about 0.004 nm.', '',
            'Therefore a single radius threshold cannot be assumed to separate this frame cleanly. The all-undefined radial result is a refusal by this specific method, not a loss of the physical membrane or a replacement of the earlier exploratory direction/surface candidates.', '',
            '## Clearer production example', '',
            'Initial production frame 100 has an accepted primary-center valley around 9.5 nm. Combining the accepted threshold range with lipid direction yields 1,417 inner, 2,129 outer and 3 undefined. This is a provisional geometric classification, not independent physical ground truth.', '',
            '## A screening artifact worth separating from genuine overlap', '',
            'Production frame 101 has six individually accepted primary-center histogram settings, but the thresholds span 0.325 nm and the aggregate cutoff is 0.30 nm. It is therefore marked all-undefined by the numerical stability screen. The number of raw radial labels that actually differ across those thresholds is {}. This failure must not be described as proof of overlapping physical leaflets.'.format(special['raw_radial_assignments_disagree_across_valid_thresholds']), '',
            'acceptance_diagnostics.csv distinguishes insufficient/overlapping peaks from a threshold-spread screening failure. The latter may merit a future rule based on per-lipid agreement or an admissible empty-gap interval; it has not been silently relaxed in this study.', '',
            'The six +/-0.1 nm center perturbations and alternative-center outputs expose this kind of threshold sensitivity. Agreement between centers alone is insufficient to validate the classifications.', '',
            '## Next scientific use', '',
            'Use the raw distribution to decide whether a radial split is justified for each frame. Keep supported radial/directional candidates where separation is clear; use local membrane geometry and the preserved direction/surface analysis where radial overlap remains. A threshold should not be chosen just to reproduce expected counts. Preserve unresolved cases and inspect them before creating a pore or new energy labels.',
    ]
    (run / 'FINDINGS.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, key, title in [(axes[0], 'step6.2_equilibration_00026', 'Early equilibration: frame 26 — overlapping radii'),
                           (axes[1], 'step7_production_00100', 'Initial production: frame 100 — clear separation')]:
        with np.load(run / 'assignments' / (key + '_po4_cog_hist_2.npz')) as h:
            ax.bar(h['centers'], h['counts'], width=.15, alpha=.6, color='#a9c9dd', label='Raw lipid counts')
            ax.plot(h['centers'], h['smooth'], color='#2463a6', label='Light smoothing')
        if 'production' in key:
            row = next(r for r in rows if r['stage'] == 'step7_production' and r['frame'] == '100')
            ax.axvline(float(row['po4_cog_valley_threshold_nm']), color='#9d258f', ls='--', label='Accepted valley ~9.5 nm')
        ax.set(title=title, xlabel='PO4 radius from primary center (nm)', ylabel='Lipids per 0.15 nm bin')
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('A radius threshold is useful only when the distribution supports separation')
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(run / 'figures' / 'overlap_vs_clear_valley.png', dpi=150)
    plt.close(fig)
    print('\n'.join(text[:7]))
