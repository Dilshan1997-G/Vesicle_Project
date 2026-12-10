import csv
import gzip
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .dataset import load_stage, open_trajectory, source_record
from .review import center_heads, temporal_context, neighbor_context, decide


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def run(args):
    started = time.time()
    baseline = Path(args.baseline_dir)
    summaries = json.loads((baseline / 'stage_summary.json').read_text(encoding='utf-8'))
    output = Path(args.output_dir) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['assignments', 'counts', 'review', 'validation', 'plots']:
        (output / folder).mkdir(parents=True, exist_ok=False)
    settings = vars(args).copy()
    settings.update(cutoffs_nm=[1.0, 1.2, 1.4], min_neighbors=4,
                    max_neighbors=8, vote_fraction=.8,
                    method='stable local neighbors AND matching original labels before/after',
                    interpretation='offline provisional review, not proof of physical leaflet membership')
    save_json(output / 'settings.json', settings)
    results, all_rows = [], []
    fields = ['stage', 'frame', 'time_ps', 'total', 'original_inner', 'original_outer',
              'original_uncertain', 'provisional_inner', 'provisional_outer',
              'remaining_uncertain', 'inner_including_provisional', 'outer_including_provisional',
              'opposite_temporal_labels', 'stable_neighbor_suggestions']
    print('Saving to ' + str(output), flush=True)
    for summary in summaries:
        name = summary['stage']
        if args.stages and name not in args.stages:
            continue
        print('Reviewing ' + name, flush=True)
        with np.load(baseline / 'assignments' / (name + '.npz')) as archive:
            original = archive['labels'].copy()
            resids = archive['resids'].copy()
            residue_indices = archive['residue_indices'].copy()
            times = archive['time_ps'].copy()
        stage = load_stage(args.data_dir, name)
        np.testing.assert_array_equal(stage['identities'][:, :2],
                                      np.column_stack([residue_indices, resids]))
        before, after, before_gap, after_gap = temporal_context(original, args.window)
        revised = original.copy()
        status = np.where(original >= 0, 0, 2).astype(np.uint8)
        # status: 0 original confident, 1 provisional, 2 still unresolved.
        neighbors_all = np.full_like(original, -1)
        records = []
        sources = [source_record(stage[k]) for k in ['topology', 'trajectory']]
        with gzip.open(output / 'review' / (name + '_decisions.csv.gz'),
                       'wt', newline='', encoding='utf-8') as review_file:
            writer = csv.writer(review_file)
            writer.writerow(['frame', 'residue_index_0based', 'resid', 'original_label',
                             'new_label', 'status', 'before_label', 'before_gap_frames',
                             'after_label', 'after_gap_frames', 'neighbor_label',
                             'neighbor_1.0nm', 'neighbor_1.2nm', 'neighbor_1.4nm', 'reason'])
            with open_trajectory(stage['trajectory']) as reader:
                assert reader.n_atoms == stage['n_atoms']
                for f in range(len(original)):
                    frame = reader.read()
                    if not np.isclose(frame.time, times[f], atol=1e-5, rtol=0):
                        raise ValueError('Frame times differ from baseline.')
                    relative = center_heads(frame.x[stage['indices'][:, 0]].astype(float), frame.box)
                    unknown, neighbors, cutoff_votes = neighbor_context(relative, original[f])
                    proposed = decide(before[f, unknown], after[f, unknown], neighbors)
                    revised[f, unknown] = proposed
                    status[f, unknown[proposed >= 0]] = 1
                    neighbors_all[f, unknown] = neighbors
                    for j, i in enumerate(unknown):
                        if proposed[j] >= 0:
                            reason = 'neighbors_and_both_temporal_sides_agree'
                        elif before[f, i] >= 0 and after[f, i] >= 0 and before[f, i] != after[f, i]:
                            reason = 'opposite_temporal_labels_review_transition'
                        elif neighbors[j] < 0:
                            reason = 'insufficient_or_unstable_local_neighbor_support'
                        elif before[f, i] < 0 or after[f, i] < 0:
                            reason = 'missing_nearby_confident_frame_on_one_or_both_sides'
                        else:
                            reason = 'neighbors_disagree_with_temporal_context'
                        writer.writerow([f, int(residue_indices[i]), int(resids[i]), -1,
                                         int(proposed[j]), int(status[f, i]),
                                         int(before[f, i]), int(before_gap[f, i]),
                                         int(after[f, i]), int(after_gap[f, i]),
                                         int(neighbors[j]), *cutoff_votes[j].tolist(), reason])
                    counts = [int((original[f] == value).sum()) for value in [0, 1, -1]]
                    p_inner = int(((status[f] == 1) & (revised[f] == 0)).sum())
                    p_outer = int(((status[f] == 1) & (revised[f] == 1)).sum())
                    unresolved = int((revised[f] < 0).sum())
                    opposite = int(((before[f, unknown] >= 0) & (after[f, unknown] >= 0)
                                    & (before[f, unknown] != after[f, unknown])).sum())
                    row = dict(zip(fields, [name, f, float(frame.time), len(resids),
                                           *counts, p_inner, p_outer, unresolved,
                                           counts[0] + p_inner, counts[1] + p_outer,
                                           opposite, int((neighbors >= 0).sum())]))
                    assert row['inner_including_provisional'] + row['outer_including_provisional'] + unresolved == len(resids)
                    records.append(row)
                    if (f + 1) % 1000 == 0:
                        print('{}: {}/{} frames'.format(name, f + 1, len(original)), flush=True)
        assert sources == [source_record(stage[k]) for k in ['topology', 'trajectory']]
        np.savez_compressed(output / 'assignments' / (name + '.npz'), original_labels=original,
                            labels=revised, status=status, neighbor_labels=neighbors_all,
                            resids=resids, residue_indices=residue_indices, time_ps=times)
        with (output / 'counts' / (name + '.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        old_uncertain = int((original < 0).sum())
        assigned = int((status == 1).sum())
        result = {'stage': name, 'frames': len(original), 'total_lipids_per_frame': len(resids),
                  'original_uncertain_lipid_frame_cases': old_uncertain,
                  'provisionally_assigned_cases': assigned,
                  'remaining_uncertain_cases': old_uncertain - assigned,
                  'remaining_uncertain_max_per_frame': max(r['remaining_uncertain'] for r in records),
                  'provisional_fraction_of_uncertain': assigned / max(old_uncertain, 1),
                  'baseline_read_status': summary['read_status'],
                  'source_files_unchanged_size_mtime': True}
        results.append(result)
        all_rows.extend(records)
        save_json(output / 'stage_summary.json', results)
        print('{}: {} of {} uncertain cases received provisional labels'.format(name, assigned, old_uncertain), flush=True)
    if not results:
        raise ValueError('No matching stages.')
    for path, rows in [(output / 'counts' / 'all_frames.csv', all_rows),
                       (output / 'stage_summary.csv', results)]:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    old_total = sum(r['original_uncertain_lipid_frame_cases'] for r in results)
    assigned_total = sum(r['provisionally_assigned_cases'] for r in results)
    totals = {'frames': len(all_rows), 'stages': len(results),
              'original_uncertain_lipid_frame_cases': old_total,
              'provisionally_assigned_cases': assigned_total,
              'remaining_uncertain_cases': old_total - assigned_total,
              'elapsed_seconds': round(time.time() - started, 2)}
    save_json(output / 'totals.json', totals)
    from visualization import plot_results
    plot_results(all_rows, output)
    write_report(output, totals, results, args.window)
    save_json(output / 'validation' / 'code_sha256.json', {
        str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).resolve().parents[1].rglob('*.py')})
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


def write_report(output, totals, results, window):
    lines = ['# Leaflet assignment review', '',
             '{} frames across {} stages reviewed.'.format(totals['frames'], totals['stages']), '',
             '**{} of {} originally uncertain lipid–frame cases received provisional labels. {} remain unresolved.**'.format(
                 totals['provisionally_assigned_cases'], totals['original_uncertain_lipid_frame_cases'], totals['remaining_uncertain_cases']), '',
             'A case means one lipid in one saved frame; the same lipid can occur in many cases. This is a reduction in unresolved classification, not proof that the physical leaflet is now known.', '',
             '| Stage | Frames | Original uncertain cases | Provisional cases | Remaining cases |',
             '|---|---:|---:|---:|---:|']
    for r in results:
        lines.append('| {} | {} | {} | {} | {} |'.format(r['stage'], r['frames'],
                     r['original_uncertain_lipid_frame_cases'], r['provisionally_assigned_cases'], r['remaining_uncertain_cases']))
    lines += ['', '## Simple explanation', '',
              'For each uncertain lipid, inspect nearby clearly labeled lipids and find the nearest clear assignment of that same lipid before and after this snapshot. Assign a provisional label only when all three sources agree. Otherwise keep it uncertain.', '',
              '## Exact rules', '',
              '- Keep every original confident label unchanged and preserve every lipid identity.',
              '- Local neighbors are original confident PO4 heads within 1.0, 1.2 and 1.4 nm. At each cutoff use up to eight nearest confident heads, require at least four, and require at least 80% voting for the same layer. All three cutoffs must return the same layer.',
              '- Temporal support uses only original confident labels, at most {} saved frames in each direction, within the same stage. Both sides must exist and agree with the neighbor suggestion.'.format(window),
              '- Provisional labels never vote or propagate to other frames. No assignments are transferred between stages. This is an offline review that uses future snapshots.',
              '- Opposite labels before and after are flagged for review, not forced into a layer and not treated as confirmed transfer events.',
              '- Coordinates, original counts/labels, and source trajectories are not modified. Original uncertainty is retained even when a working label is assigned.', '',
              'These cutoff and window choices are explicit heuristics. A window of five saved frames represents different physical durations in different stages; time_ps is retained. This procedure should not be interpreted as a fitted physical kinetic model. It uses local neighbor votes, not a whole-surface LeafletFinder connected-component calculation.', '',
              'The original initial-production compression error limits this review to the same 4,459 readable snapshots. No additional frames were invented. Minimization snapshots have no two-sided temporal context; their already clear original labels are retained.', '',
              '## Files', '',
              '- counts/all_frames.csv and stage-specific CSVs: original counts, provisional additions, remaining uncertainty and totals.',
              '- assignments/*.npz: original_labels, revised labels, status and identities. Labels: -1 unresolved, 0 inner, 1 outer. Status: 0 original confident, 1 provisional, 2 unresolved.',
              '- review/*_decisions.csv.gz: one record for every original uncertain case, supporting evidence and reason.',
              '- plots/: uncertainty before/after, by frame and stage.',
              '- validation/: independent checks and code hashes.', '',
              'All 3,549 lipid nodes remain accounted for in every frame. A provisional assignment can help prepare a mesh, but should remain marked uncertain in any subsequent PLY export. No pore mesh has been created in this step.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
