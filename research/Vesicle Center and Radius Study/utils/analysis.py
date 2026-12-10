import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import scipy

from .samples import prepare
from .radius import analyze_center, BIN_WIDTHS, SMOOTH_WIDTHS


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def counts(labels):
    return [int((labels == value).sum()) for value in [0, 1, -1]]


def run(args):
    started = time.time()
    output = Path(args.output_dir) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['tables', 'assignments', 'figures', 'validation']:
        (output / folder).mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), 'primary_center': 'PBC-reconstructed PO4 center of geometry',
                'alternative_center': 'PBC-reconstructed center of mass of all DLPC beads only',
                'bin_widths_nm': BIN_WIDTHS, 'smoothing_widths_nm': SMOOTH_WIDTHS,
                'peak_prominence_fraction_of_max': .1, 'peak_min_spacing_nm': 1.,
                'valley_ratio_max': .5, 'third_peak_relative_prominence_max': .5,
                'usable_settings_min': 4, 'threshold_spread_max_nm': .3,
                'radial_uncertainty_margin_nm': .15, 'cosine_margin': .2,
                'center_perturbation_nm': .1,
                'MDAnalysis': mda.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                'note': 'Explicit geometric heuristics, not physical constants or calibrated probabilities.'}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    from check_results import method_checks
    checks = method_checks()
    (output / 'validation' / 'method_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    paths = prepare(args)
    summaries, all_settings, shifts = [], [], []
    from visualization import plot_frame, plot_summary
    print('Saving to ' + str(output), flush=True)
    for path in paths:
        with np.load(path) as archive:
            sample = {k: archive[k].copy() for k in archive.files}
        name, frame = str(sample['stage']), int(sample['frame'])
        key = '{}_{:05d}'.format(name, frame)
        heads, directions = sample['head_nm'], sample['direction_nm']
        cog = analyze_center(heads, directions, sample['po4_center_nm'])
        com = analyze_center(heads, directions, sample['lipid_com_nm'])
        center_delta = sample['lipid_com_nm'] - sample['po4_center_nm']
        center_shift = float(np.linalg.norm(center_delta))
        row = {'stage': name, 'frame': frame, 'time_ps': float(sample['time_ps']), 'total': len(heads),
               'center_difference_nm': center_shift,
               **{'po4_center_' + axis + '_global_nm': float(sample['center_reference_global_nm'][i] + sample['po4_center_nm'][i]) for i, axis in enumerate('xyz')},
               **{'lipid_com_' + axis + '_global_nm': float(sample['center_reference_global_nm'][i] + sample['lipid_com_nm'][i]) for i, axis in enumerate('xyz')},
               'original_midpoint_threshold_nm': float(sample['old_midpoint_threshold_nm']),
               'original_uncertain': int((sample['original_labels'] < 0).sum())}
        for center_name, result in [('po4_cog', cog), ('lipid_com', com)]:
            row[center_name + '_clear_valley'] = result['usable']
            row[center_name + '_valid_settings'] = result['valid_settings']
            row[center_name + '_valley_threshold_nm'] = result['threshold']
            row[center_name + '_threshold_spread_nm'] = result['threshold_spread']
            row[center_name + '_minimum_radius_nm'] = float(result['radius'].min())
            row[center_name + '_maximum_radius_nm'] = float(result['radius'].max())
            for label, count in zip(['inner', 'outer', 'undefined'], counts(result['labels'])):
                row[center_name + '_' + label] = count
            row[center_name + '_direction_only_inner'] = int((result['cosine'] < 0).sum())
            row[center_name + '_direction_only_outer'] = int((result['cosine'] >= 0).sum())
            assert sum(counts(result['labels'])) == 3549
            for config in result['settings']:
                all_settings.append({'stage': name, 'frame': frame, 'center': center_name, **config})
            for i, histogram in enumerate(result['histograms']):
                # Preserve the raw distributions and exactly what was smoothed.
                np.savez_compressed(output / 'assignments' / '{}_{}_hist_{}.npz'.format(key, center_name, i), **histogram)
        # Fixed +/-0.1 nm center shifts test sensitivity; never select a center
        # from the shift giving the most attractive valley or smallest uncertainty.
        changes = []
        for axis in range(3):
            for sign in [-1, 1]:
                center = sample['po4_center_nm'].copy()
                center[axis] += sign * .1
                shifted = analyze_center(heads, directions, center)
                changed = int((shifted['labels'] != cog['labels']).sum())
                changes.append(changed)
                shifts.append({'stage': name, 'frame': frame, 'axis': 'xyz'[axis],
                               'shift_nm': sign * .1, 'clear_valley': shifted['usable'],
                               'threshold_nm': shifted['threshold'],
                               'inner': counts(shifted['labels'])[0], 'outer': counts(shifted['labels'])[1],
                               'undefined': counts(shifted['labels'])[2], 'labels_changed_from_primary': changed})
        row['maximum_labels_changed_by_0.1nm_center_shift'] = max(changes)
        row['labels_differ_between_center_definitions'] = int((cog['labels'] != com['labels']).sum())
        np.savez_compressed(output / 'assignments' / (key + '.npz'),
                            po4_radii_nm=cog['radius'], com_radii_nm=com['radius'],
                            po4_cosine=cog['cosine'], com_cosine=com['cosine'],
                            po4_labels=cog['labels'], com_labels=com['labels'],
                            original_labels=sample['original_labels'], resids=sample['resids'],
                            residue_indices=sample['residue_indices'],
                            po4_thresholds_nm=cog['thresholds'], com_thresholds_nm=com['thresholds'])
        lipid_rows = [{'resid': int(sample['resids'][i]), 'residue_index_0based': int(sample['residue_indices'][i]),
                       'po4_radius_nm': float(cog['radius'][i]), 'com_radius_nm': float(com['radius'][i]),
                       'po4_direction_cosine': float(cog['cosine'][i]), 'com_direction_cosine': float(com['cosine'][i]),
                       'po4_valley_direction_label': int(cog['labels'][i]),
                       'com_valley_direction_label': int(com['labels'][i]),
                       'original_midpoint_direction_label': int(sample['original_labels'][i])} for i in range(len(heads))]
        write_csv(output / 'tables' / (key + '_lipids.csv'), lipid_rows)
        summaries.append(row)
        write_csv(output / 'frame_summary.csv', summaries)
        plot_frame(sample, cog, com, row, output / 'figures' / (key + '.png'))
        print('{}: clear valley={}, PO4 inner/outer/undefined={}/{}/{}, center difference={:.4f} nm'.format(
            key, cog['usable'], *counts(cog['labels']), center_shift), flush=True)
    write_csv(output / 'histogram_settings.csv', all_settings)
    write_csv(output / 'center_sensitivity.csv', shifts)
    plot_summary(summaries, output / 'figures' / 'radius_valley_summary.png')
    totals = {'snapshots': len(summaries), 'stages': len(set(r['stage'] for r in summaries)),
              'po4_clear_valley_snapshots': sum(r['po4_cog_clear_valley'] for r in summaries),
              'com_clear_valley_snapshots': sum(r['lipid_com_clear_valley'] for r in summaries),
              'max_center_difference_nm': max(r['center_difference_nm'] for r in summaries),
              'po4_undefined_lipid_snapshot_cases': sum(r['po4_cog_undefined'] for r in summaries),
              'runtime_seconds': round(time.time() - started, 2)}
    (output / 'totals.json').write_text(json.dumps(totals, indent=2), encoding='utf-8')
    write_report(output, summaries, totals)
    root = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.py')}
    (output / 'validation' / 'code_sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


def write_report(output, rows, totals):
    example = next(r for r in rows if r['stage'] == 'step6.2_equilibration' and r['frame'] == 26)
    lines = ['# Vesicle center and radius-valley study', '',
             '**42 selected snapshots from all 11 stages. This is a diagnostic study, not a new full-trajectory classification.**', '',
             'The original coordinates are retained. Every PO4 radius and per-lipid direction is saved for two center definitions.', '',
             '## Main results', '',
             '- PO4 geometric center: {} of {} snapshots have a stable, clear valley under the stated histogram rules.'.format(totals['po4_clear_valley_snapshots'], totals['snapshots']),
             '- All-lipid-bead mass center: {} of {} snapshots have a stable, clear valley.'.format(totals['com_clear_valley_snapshots'], totals['snapshots']),
             '- Largest difference between the two centers: {:.6f} nm.'.format(totals['max_center_difference_nm']), '',
             'Step 6.2 frame 26, primary PO4 center: **{} inner, {} outer, {} undefined**; clear valley accepted: **{}**.'.format(
                 example['po4_cog_inner'], example['po4_cog_outer'], example['po4_cog_undefined'], example['po4_cog_clear_valley']), '',
             'All-undefined rows mean that the specified method declined classification, not that physical leaflets disappeared.', '',
             '## Centers and periodic boundaries', '',
             'First place the PO4 heads in one vesicle image using a periodic circular-mean initialization and iterated minimum-image geometric centering. The primary center is the mean of these reconstructed heads. Each small DLPC molecule is then reconstructed relative to its own PO4 anchor and placed in the same vesicle image. The alternative center is the mass-weighted mean of **all DLPC beads only**. Water and ions do not enter either center.', '',
             'The mass center is checked independently against MDAnalysis AtomGroup.center_of_mass on the reconstructed coordinates. Atom counts, positive bead masses and compact molecule extent are checked. Extraction records source sizes and modification times before/after reading. Native coordinates and radii are in nm.', '',
             'Neither center is guaranteed to be the geometric center of a deformed shell. The primary center is chosen by definition, not by optimizing the valley. Six fixed center perturbations (+/-0.1 nm along x,y,z) quantify sensitivity without changing this choice. All center coordinates in frame_summary.csv use one consistent reconstructed global image; apparent jumps between stages are not physical displacements without further continuity checks.', '',
             '## Actual valley versus the earlier midpoint', '',
             'The earlier classifier fitted two one-dimensional radius clusters and used the midpoint of their means. This experiment instead examines the minimum between the two most prominent histogram peaks. If a broad raw empty gap spans at least two bins, its midpoint is used. Peak locations and the old midpoint are retained for comparison.', '',
             'Each center is tested with bin widths 0.10, 0.15 and 0.20 nm and Gaussian smoothing widths 0.10 and 0.20 nm. Raw counts are preserved. Peaks need prominence >=10% of the maximum smoothed count and separation >=1 nm. A competing third peak at least half as prominent as the weaker selected peak triggers review. A clear valley must be <=50% of the smaller peak height and leave >=10% of lipids on each side. These are explicit heuristic screens, not universal physical constants.', '',
             'At least 4 of the 6 histogram settings must pass, and their thresholds must span <=0.30 nm. A combined inner label requires the radius below every accepted threshold minus 0.15 nm and cosine <=-0.2; outer requires radius above every accepted threshold plus 0.15 nm and cosine >=0.2. Everything else remains undefined. Radius alone and direction alone are not treated as proven physical labels.', '',
             'The valley threshold is not selected to maximize agreement with direction or to reproduce desired lipid counts. No fixed production-radius windows are imposed. If peaks overlap or no stable two-peak valley exists, the frame is flagged rather than forcing a cut.', '',
             '## Files', '',
             '- frame_summary.csv: both centers, accepted valleys, thresholds, counts and sensitivity.',
             '- histogram_settings.csv: every bin/smoothing setting, detected peaks, valley ratio and acceptance reason.',
             '- center_sensitivity.csv: every +/-0.1 nm perturbation and resulting changes.',
             '- tables/*_lipids.csv: every lipid radius, direction and label for both centers, plus original labels.',
             '- assignments/*.npz: radii, labels, thresholds and all raw/smoothed histogram arrays.',
             '- figures/: each frame separately plus a summary. No pooling of changing frame sizes is used to choose a threshold.',
             '- inputs/snapshots/: all selected head/tail directions and both centers, with mass metadata; reruns use these bundled inputs.', '',
             'All 3,549 lipid identities are conserved in every frame. These are provisional geometric classifications, with no independent real-data truth labels. A narrow or deep valley does not by itself establish physical leaflet membership. The current local-surface method remains preserved for comparison and was not overwritten. Highly folded or nonconcentric future membranes may not admit a useful single radial separator.', '',
             '```json', json.dumps(totals, indent=2), '```']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
