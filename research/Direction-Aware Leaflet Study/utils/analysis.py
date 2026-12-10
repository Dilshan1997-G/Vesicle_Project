import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .method import analyze, CUTOFFS, ALIGNMENTS, TANGENCIES
from .samples import snapshots, targets, BLOCKS


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    started = time.time()
    output = Path(args.output_dir) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['tables', 'assignments', 'figures', 'validation']:
        (output / folder).mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), 'cutoffs_nm': CUTOFFS.tolist(), 'alignment_min': ALIGNMENTS,
                'tangency_max': TANGENCIES, 'candidate_min_coverage': .98,
                'candidate_min_group_fraction': .1, 'nesting_min': .99,
                'support_fraction_all_settings_min': .5, 'label_agreement_min': .95,
                'support_cutoff_span_nm_min': .2, 'local_neighbors': [8, 12, 16],
                'local_cosine_min': .2, 'local_nonplanarity_max': .1,
                'groups': {'development': 22, 'heldout_same_trajectory': 8, 'temporal_probe': 12},
                'parameters_fixed_before_additional_frame_evaluation': True,
                'confidence_interpretation': 'conditional method stability, not a probability of correctness'}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    # Synthetic tests precede the real-data evaluation; parameters are not tuned
    # to force either known synthetic counts or expected real leaflet counts.
    from check_results import synthetic_checks
    synthetic = synthetic_checks()
    (output / 'validation' / 'synthetic_checks.json').write_text(json.dumps(synthetic, indent=2), encoding='utf-8')
    paths = snapshots(args)
    summaries, all_counts = [], []
    from visualization import plot_frame, plot_summary, plot_temporal
    print('Saving to ' + str(output), flush=True)
    for path, split in paths:
        with np.load(path) as archive:
            sample = {k: archive[k].copy() for k in archive.files}
        name, f = str(sample['stage']), int(sample['frame'])
        key = '{}_{:05d}'.format(name, f)
        print('Analyzing {} ({})'.format(key, split), flush=True)
        comparison = {}
        for method_name, aware in [('distance_only', False), ('direction_aware', True)]:
            result = analyze(sample['head_nm'], sample['direction_nm'], sample['box_nm'], aware)
            comparison[method_name] = result
            np.savez_compressed(output / 'assignments' / (key + '_' + method_name + '.npz'),
                                **{k: v for k, v in result.items() if k != 'rows'},
                                original_labels=sample['baseline_labels'], resids=sample['resids'],
                                residue_indices=sample['residue_indices'])
            write_csv(output / 'tables' / (key + '_' + method_name + '_settings.csv'), result['rows'])
        original = sample['baseline_labels']
        base, new = comparison['distance_only'], comparison['direction_aware']
        row = {'stage': name, 'frame': f, 'split': split, 'time_ps': float(sample['time_ps']),
               'total': len(original), 'original_uncertain': int((original < 0).sum())}
        for prefix, result in [('distance', base), ('aware', new)]:
            for label, value in [('inner', 0), ('outer', 1), ('unresolved', -1)]:
                row[prefix + '_' + label] = int((result['labels'] == value).sum())
            row[prefix + '_graph_unresolved'] = int((result['graph_labels'] < 0).sum())
            row[prefix + '_valid_settings'] = sum(r['valid_surface_partition'] for r in result['rows'])
        valid = new['labels'] >= 0
        row['aware_assignments_differ_original_confident'] = int((valid & (original >= 0) & (new['labels'] != original)).sum())
        row['original_uncertain_now_supported'] = int(((original < 0) & valid).sum())
        row['aware_disagrees_global_direction'] = int((valid & (new['labels'] != sample['orientation_labels'])).sum())
        assert row['aware_inner'] + row['aware_outer'] + row['aware_unresolved'] == row['total'] == 3549
        summaries.append(row)
        lipid_rows = []
        for i in range(len(original)):
            lipid_rows.append({'resid': int(sample['resids'][i]),
                               'residue_index_0based': int(sample['residue_indices'][i]),
                               'original_label': int(original[i]),
                               'distance_label': int(base['labels'][i]),
                               'aware_graph_label': int(new['graph_labels'][i]),
                               'aware_supported_label': int(new['labels'][i]),
                               'aware_settings_votes': int(new['votes'][i]),
                               'aware_label_agreement': float(new['agreement'][i]),
                               'local_cosine_8': float(new['local_cosines'][0, i]),
                               'local_cosine_12': float(new['local_cosines'][1, i]),
                               'local_cosine_16': float(new['local_cosines'][2, i]),
                               'local_all_supported': bool(new['local_direction_support'][i])})
        write_csv(output / 'tables' / (key + '_lipids.csv'), lipid_rows)
        write_csv(output / 'frame_summary.csv', summaries)
        if split != 'temporal_probe':
            plot_frame(sample, original, base['labels'], new['labels'],
                       output / 'figures' / (key + '.png'))
        print('  distance unresolved {}; aware inner/outer/unresolved {}/{}/{}'.format(
            row['distance_unresolved'], row['aware_inner'], row['aware_outer'], row['aware_unresolved']), flush=True)
    temporal_rows = []
    for name, center in BLOCKS:
        block = []
        for f in range(center - 2, center + 3):
            key = '{}_{:05d}'.format(name, f)
            with np.load(output / 'assignments' / (key + '_direction_aware.npz')) as data:
                block.append(data['labels'])
        block = np.stack(block)
        with np.load(Path(args.snapshot_dir) / '{}_{:05d}.npz'.format(name, center)) as sample:
            original = sample['baseline_labels']
            resids = sample['resids']
        for i in np.flatnonzero((original < 0) | np.any(block != block[2], axis=0)):
            known_before = block[:2, i][block[:2, i] >= 0]
            known_after = block[3:, i][block[3:, i] >= 0]
            suggestion = -1
            if len(known_before) and len(known_after) and np.all(known_before == known_before[0]) and np.all(known_after == known_before[0]):
                suggestion = int(known_before[0])
            row = {'stage': name, 'center_frame': center, 'resid': int(resids[i]),
                   'original_center_label': int(original[i]),
                   **{'label_frame_' + str(f): int(block[j, i]) for j, f in enumerate(range(center - 2, center + 3))},
                   'two_sided_temporal_suggestion': suggestion,
                   'center_spatial_label': int(block[2, i]),
                   'note': 'context only; spatial labels never overwritten'}
            # Different blocks have different frame-named columns; write separately.
            temporal_rows.append(row)
        selected = [r for r in temporal_rows if r['stage'] == name and r['center_frame'] == center]
        if selected:
            write_csv(output / 'tables' / '{}_{:05d}_temporal.csv'.format(name, center), selected)
        plot_temporal(block, summaries, name, center,
                      output / 'figures' / '{}_{:05d}_temporal.png'.format(name, center))
    totals = []
    for split in ['development', 'heldout_same_trajectory', 'temporal_probe']:
        selected = [r for r in summaries if r['split'] == split]
        totals.append({'split': split, 'snapshots': len(selected),
                       'lipid_snapshot_cases': sum(r['total'] for r in selected),
                       'distance_unresolved': sum(r['distance_unresolved'] for r in selected),
                       'aware_unresolved': sum(r['aware_unresolved'] for r in selected),
                       'original_uncertain_now_supported': sum(r['original_uncertain_now_supported'] for r in selected)})
    write_csv(output / 'split_summary.csv', totals)
    plot_summary(summaries, output / 'figures' / 'method_comparison.png')
    write_report(output, totals, summaries, synthetic)
    (output / 'runtime.json').write_text(json.dumps({'seconds': time.time() - started}), encoding='utf-8')
    code_root = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in code_root.rglob('*.py')}
    (output / 'validation' / 'code_sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


def write_report(output, totals, summaries, synthetic):
    example = next(r for r in summaries if r['stage'] == 'step6.2_equilibration' and r['frame'] == 26)
    lines = ['# Direction-aware per-lipid leaflet study', '',
             '42 snapshots: the original 22 development examples, 8 additional same-trajectory holdout frames, and 12 neighboring temporal probes. No full-trajectory assignment was made.', '',
             '| Group | Snapshots | Distance-only unresolved cases | Direction-aware unresolved cases | Original uncertain cases now supported |',
             '|---|---:|---:|---:|---:|']
    for r in totals:
        lines.append('| {} | {} | {} | {} | {} |'.format(r['split'], r['snapshots'], r['distance_unresolved'], r['aware_unresolved'], r['original_uncertain_now_supported']))
    lines += ['', 'A case means one lipid in one snapshot, not a distinct molecule. A reduction in unresolved cases measures method coverage, not physical accuracy.', '',
              '## Frame 26', '',
              'Direction-aware supported labels: **{} inner, {} outer, {} unresolved**. Distance-only comparison: {} unresolved.'.format(
                  example['aware_inner'], example['aware_outer'], example['aware_unresolved'], example['distance_unresolved']), '',
              '## Corrections and method', '',
              'Invalid partitions, including one enormous group plus a tiny fragment, now produce no candidate labels. Every node and graph component is still saved.', '',
              'A distance-only control and a direction-aware graph use the same periodic geometry and candidate screens. The latter additionally removes edges between sufficiently opposed tail-to-head directions and edges too far along the average molecular direction; lateral surface connections are favored. These are proposed geometric heuristics, not the standard unmodified LeafletFinder method.', '',
              'The direction-aware ensemble uses 9 cutoffs (1.0–1.8 nm), three alignment thresholds (-0.5, 0, 0.25), and three tangency thresholds (0.5, 0.7, 0.9): 81 configurations. The distance-only control uses the same 9 cutoffs without orientation restrictions.', '',
              'A candidate requires two groups each >=10% of nodes, joint coverage >=98%, and >=99% positive inner-to-outer gaps in matched angular neighborhoods. These screens retain an approximately concentric-vesicle assumption, and must not be applied blindly to future folded or pore-connected membranes.', '',
              'Each lipid is assessed separately: it must be assigned in >=50% of all configurations, show >=95% agreement among assigned votes, and have supporting cutoffs spanning >=0.2 nm. Direction-aware support must cover at least two alignment and two tangency thresholds. These fractions describe parameter stability, not calibrated probabilities.', '',
              'PCA local normals are checked with 8, 12 and 16 neighbors on the preliminary surfaces. To retain a supported label, all three fits must have direction cosine >=0.2 and nonplanarity <=0.1. Direction is used in both graph construction and this check, so their agreement is not independent validation.', '',
              'The eight extra frames were selected and parameters recorded before their evaluation. They come from the same trajectories, are temporally correlated, and are not independent simulations or real-data ground truth. No observed real label counts were used as targets.', '',
              'Temporal inspection uses three five-frame blocks and records actual stage-local times in figures. Two-sided suggestions are saved for disputed lipids but never overwrite spatial labels. Opposite labels are not automatically called transfer events. No smoothing crosses stages.', '',
              '## Validation and files', '',
              'Synthetic tests use generated concentric and deformed bilayers with known labels, plus deliberately reversed lipid directions. Results below report both coverage and correctness of supported labels. They cannot establish correctness on real MD data.', '',
              '```json', json.dumps(synthetic, indent=2), '```', '',
              '- frame_summary.csv and split_summary.csv: matched-method comparisons.',
              '- tables/*_lipids.csv: original labels, graph support, final supported labels and all local-normal checks.',
              '- tables/*_settings.csv: every graph setting, coverage and validity.',
              '- assignments/*.npz: all labels, component IDs and uncertainty evidence; -1 unresolved, 0 inner, 1 outer.',
              '- tables/*_temporal.csv: every disputed lipid in the three neighboring-frame blocks, suggestions only.',
              '- figures/: original versus distance-only versus direction-aware 3D comparisons, summaries and time-block views.',
              '- inputs/snapshots/: original selected coordinates and identities, including holdout and time-block frames.', '',
              'Original coordinates and labels remain unchanged. All 3,549 lipids are retained in every real snapshot. This experiment does not create a pore, infer physical forces, or establish true leaflet crossings. Before full-data use, inspect remaining conflicts, assess reference surfaces independently, and seek an independent trajectory or expert review.', '',
              'Reference distance-graph method: https://docs.mdanalysis.org/2.10.0/documentation_pages/analysis/leaflet.html']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
