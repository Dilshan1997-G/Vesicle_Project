import csv
import gzip
import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import scipy

from .dataset import STAGES, load_stage, open_trajectory, source_record
from .leaflets import classify


FRAME_FIELDS = [
    'stage', 'frame', 'time_ps', 'time_ns', 'simulation_step', 'total_lipids',
    'inner', 'outer', 'uncertain', 'radial_inner', 'radial_outer',
    'orientation_inner', 'orientation_outer', 'position_orientation_disagree',
    'weak_orientation', 'near_radial_split', 'neighbor_suggest_inner',
    'neighbor_suggest_outer', 'changed_since_previous_confident_frame',
    'changed_since_last_confident_assignment', 'radial_threshold_nm',
    'inner_shell_mean_nm', 'outer_shell_mean_nm', 'shell_separation_score',
    'shape_axis_ratio', 'center_x_nm', 'center_y_nm', 'center_z_nm', 'status',
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def run(args):
    started = time.time()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.output_dir) / ('run_' + stamp)
    run_dir.mkdir(parents=True, exist_ok=False)
    for folder in ['counts', 'identities', 'assignments', 'review', 'plots', 'validation']:
        (run_dir / folder).mkdir()
    names = args.stages or STAGES
    if any(name not in STAGES for name in names):
        raise ValueError('Unknown stage name; see utils/dataset.py.')
    write_json(run_dir / 'settings.json', {
        'source_directory': str(Path(args.data_dir).resolve()),
        'cos_min': args.cos_min, 'radial_margin_nm': args.radial_margin,
        'stages': names, 'max_frames': args.max_frames,
        'classification': 'adaptive two-shell midpoint AND PO4-tail radial orientation',
        'labels': {'-1': 'uncertain', '0': 'inner', '1': 'outer'},
        'shell_separation_min': 2, 'shape_axis_ratio_max': 1.5,
        'units': 'native XTC/TRR nm; time ps',
        'python': platform.python_version(), 'MDAnalysis': mda.__version__,
        'numpy': np.__version__, 'scipy': scipy.__version__,
    })
    # Record code hashes so the results can be tied to this exact implementation.
    code_root = Path(__file__).resolve().parents[1]
    code_hashes = {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in code_root.rglob('*.py')}
    write_json(run_dir / 'validation' / 'code_sha256.json', code_hashes)
    summaries, boundary_checks = [], []
    all_rows = []
    previous_stage = None
    print('Saving to: ' + str(run_dir), flush=True)
    with (run_dir / 'counts' / 'all_frames.csv').open('w', newline='', encoding='utf-8') as global_file:
        global_writer = csv.DictWriter(global_file, fieldnames=FRAME_FIELDS)
        global_writer.writeheader()
        for name in names:
            print('Reading ' + name, flush=True)
            stage = load_stage(args.data_dir, name)
            sources_before = [source_record(stage[key]) for key in ['topology', 'trajectory']]
            identities = stage['identities']
            np.savetxt(run_dir / 'identities' / (name + '.csv'), identities,
                       delimiter=',', fmt='%d', comments='',
                       header='residue_index_0based,resid,po4_atom_index_0based,c3a_atom_index_0based,c3b_atom_index_0based')
            n_lipids = len(identities)
            labels_list, radial_list, orientation_list = [], [], []
            frame_rows = []
            previous = np.full(n_lipids, -1, dtype=np.int8)
            last_confident = previous.copy()
            first_relative = last_relative = None
            read_status, read_error = 'complete', ''
            with (run_dir / 'counts' / (name + '.csv')).open('w', newline='', encoding='utf-8') as count_file, \
                    gzip.open(run_dir / 'review' / (name + '_uncertain.csv.gz'),
                              'wt', newline='', encoding='utf-8') as review_file:
                count_writer = csv.DictWriter(count_file, fieldnames=FRAME_FIELDS)
                count_writer.writeheader()
                review_writer = csv.writer(review_file)
                review_writer.writerow([
                    'frame', 'residue_index_0based', 'resid', 'radius_nm', 'cos_theta',
                    'radial_label', 'orientation_label', 'weak_orientation',
                    'near_split', 'disagreement', 'neighbor_suggestion',
                    'previous_frame_label', 'last_confident_label', 'global_geometry_unreliable'])
                with open_trajectory(stage['trajectory']) as reader:
                    if reader.n_atoms != stage['n_atoms']:
                        raise ValueError('Trajectory/topology atom count mismatch: ' + name)
                    frame_number = 0
                    while True:
                        if args.max_frames and frame_number >= args.max_frames:
                            read_status = 'limited_by_max_frames'
                            break
                        try:
                            frame = reader.read()
                        except (EOFError, StopIteration):
                            break
                        except OSError as error:
                            # A damaged tail is not a successful end of trajectory.
                            read_status, read_error = 'read_error', repr(error)
                            print('Read error after {} frames: {}'.format(frame_number, error), flush=True)
                            break
                        if frame.x.shape != (stage['n_atoms'], 3):
                            raise ValueError('Unexpected coordinate shape in ' + name)
                        result = classify(frame.x, frame.box, stage['indices'],
                                          args.cos_min, args.radial_margin)
                        label = result['labels']
                        inner = int((label == 0).sum())
                        outer = int((label == 1).sum())
                        uncertain = int((label == -1).sum())
                        assert inner + outer + uncertain == n_lipids
                        adjacent_change = (label >= 0) & (previous >= 0) & (label != previous)
                        historical_change = (label >= 0) & (last_confident >= 0) & (label != last_confident)
                        status = 'review' if result['unreliable'] or uncertain / n_lipids > .1 else 'counted'
                        row = dict(zip(FRAME_FIELDS, [
                            name, frame_number, float(frame.time), float(frame.time) / 1000,
                            int(frame.step), n_lipids, inner, outer, uncertain,
                            int((result['radial_label'] == 0).sum()),
                            int((result['radial_label'] == 1).sum()),
                            int((result['orientation_label'] == 0).sum()),
                            int((result['orientation_label'] == 1).sum()),
                            int(result['disagree'].sum()), int(result['weak_orientation'].sum()),
                            int(result['near_split'].sum()),
                            int((result['neighbor_label'] == 0).sum()),
                            int((result['neighbor_label'] == 1).sum()),
                            int(adjacent_change.sum()), int(historical_change.sum()),
                            result['threshold'], float(result['shell_means'][0]),
                            float(result['shell_means'][1]), result['shell_separation'],
                            result['shape_ratio'], *result['center'].tolist(), status,
                        ]))
                        count_writer.writerow(row)
                        global_writer.writerow(row)
                        frame_rows.append(row)
                        for i in np.flatnonzero(label == -1):
                            review_writer.writerow([
                                frame_number, int(identities[i, 0]), int(identities[i, 1]),
                                round(float(result['radius'][i]), 6), round(float(result['cosine'][i]), 6),
                                int(result['radial_label'][i]), int(result['orientation_label'][i]),
                                int(result['weak_orientation'][i]), int(result['near_split'][i]),
                                int(result['disagree'][i]), int(result['neighbor_label'][i]),
                                int(previous[i]), int(last_confident[i]), int(result['unreliable'])])
                        labels_list.append(label.copy())
                        radial_list.append(result['radial_label'].copy())
                        orientation_list.append(result['orientation_label'].copy())
                        previous = label.copy()
                        last_confident[label >= 0] = label[label >= 0]
                        last_relative = result['relative'].copy()
                        if first_relative is None:
                            first_relative = last_relative.copy()
                        if frame_number in [0, 100]:
                            np.savez_compressed(run_dir / 'review' / '{}_frame_{:05d}.npz'.format(name, frame_number),
                                                relative_nm=result['relative'], radius_nm=result['radius'],
                                                cos_theta=result['cosine'], labels=label,
                                                box_nm=frame.box, threshold_nm=result['threshold'])
                        frame_number += 1
                        if frame_number % 500 == 0:
                            print('{}: {} frames, latest inner/outer/uncertain = {}/{}/{}, elapsed {:.1f}s'.format(
                                name, frame_number, inner, outer, uncertain, time.time() - started), flush=True)
            if not frame_rows:
                raise RuntimeError('No frames read from ' + name)
            np.savez_compressed(run_dir / 'assignments' / (name + '.npz'),
                                labels=np.stack(labels_list),
                                radial_labels=np.stack(radial_list),
                                orientation_labels=np.stack(orientation_list),
                                residue_indices=identities[:, 0], resids=identities[:, 1],
                                frame=np.arange(len(frame_rows)),
                                time_ps=np.array([r['time_ps'] for r in frame_rows]))
            sources_after = [source_record(stage[key]) for key in ['topology', 'trajectory']]
            assert sources_before == sources_after, 'Source file changed during analysis.'
            summary = {
                'stage': name, 'frames_read': len(frame_rows), 'total_lipids': n_lipids,
                'time_start_ps': frame_rows[0]['time_ps'], 'time_end_ps': frame_rows[-1]['time_ps'],
                'read_status': read_status, 'read_error': read_error,
                'inner_min': min(r['inner'] for r in frame_rows),
                'inner_max': max(r['inner'] for r in frame_rows),
                'outer_min': min(r['outer'] for r in frame_rows),
                'outer_max': max(r['outer'] for r in frame_rows),
                'uncertain_min': min(r['uncertain'] for r in frame_rows),
                'uncertain_max': max(r['uncertain'] for r in frame_rows),
                'review_frames': sum(r['status'] == 'review' for r in frame_rows),
                'identity_sha256': stage['identity_sha256'], 'source_files': sources_before,
                'source_size_and_mtime_unchanged': sources_before == sources_after,
            }
            summaries.append(summary)
            all_rows.extend(frame_rows)
            if previous_stage is not None:
                same_ids = np.array_equal(previous_stage['ids'][:, :2], identities[:, :2])
                rmsd = float(np.sqrt(np.mean(np.sum((previous_stage['last'] - first_relative) ** 2, axis=1)))) if same_ids else None
                boundary_checks.append({'previous_stage': previous_stage['name'], 'next_stage': name,
                                        'same_residue_order': same_ids,
                                        'centered_head_position_RMSD_nm_no_rotation': rmsd,
                                        'note': 'Not proof of dynamic continuity; clocks are stage-local.'})
            previous_stage = {'name': name, 'ids': identities, 'last': last_relative}
            print('Finished {}: {} frames ({})'.format(name, len(frame_rows), read_status), flush=True)
            write_json(run_dir / 'stage_summary.json', summaries)
    write_json(run_dir / 'validation' / 'stage_boundaries.json', boundary_checks)
    with (run_dir / 'stage_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        keys = [k for k in summaries[0] if k != 'source_files']
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
    from visualization import plot_results
    plot_results(all_rows, run_dir)
    elapsed = time.time() - started
    checks = {
        'frames_counted': len(all_rows), 'stages_counted': len(summaries),
        'all_frames_accounted_for': all(r['inner'] + r['outer'] + r['uncertain'] == r['total_lipids'] for r in all_rows),
        'all_frames_have_3549_lipids': all(r['total_lipids'] == 3549 for r in all_rows),
        'all_source_sizes_and_mtimes_unchanged': all(s['source_size_and_mtime_unchanged'] for s in summaries),
        'read_errors': [s['stage'] for s in summaries if s['read_status'] == 'read_error'],
        'runtime_seconds': elapsed,
    }
    write_json(run_dir / 'validation' / 'checks.json', checks)
    write_report(run_dir, summaries, checks, args)
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(run_dir.name, encoding='utf-8')
    print('Complete: {} frames in {:.1f}s. {}'.format(len(all_rows), elapsed, run_dir), flush=True)
    return run_dir


def write_report(run_dir, summaries, checks, args):
    lines = [
        '# Original MD bilayer census', '',
        'Source: `' + str(Path(args.data_dir)) + '`', '',
        '**{} frames across {} stages were counted.**'.format(checks['frames_counted'], checks['stages_counted']), '',
        'Counts refer to confident geometric assignments. Uncertain lipids remain in the total; they are not deleted or forced into a leaflet.', '',
        '| Stage | Frames | Inner range | Outer range | Uncertain range | Total/frame | Read status |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for s in summaries:
        lines.append('| {} | {} | {}–{} | {}–{} | {}–{} | {} | {} |'.format(
            s['stage'], s['frames_read'], s['inner_min'], s['inner_max'],
            s['outer_min'], s['outer_max'], s['uncertain_min'], s['uncertain_max'],
            s['total_lipids'], s['read_status']))
    lines.extend([
        '', '## Method', '',
        'Each stage uses its matching TPR topology and XTC/TRR coordinates. One PO4 head and C3A/C3B tail endpoint pair are located for every DLPC residue. Coordinates are read in native nanometers using MDAnalysis low-level XDR readers, without writing trajectory-offset caches into the original data folder.', '',
        'The periodic center starts from a circular mean, followed by iterated minimum-image centering of PO4 positions. Each tail is reconstructed relative to its own head with minimum-image displacements. The head direction is the vector from the mean tail endpoints toward PO4.', '',
        'Two one-dimensional radius clusters are fitted independently for each frame. The midpoint of their mean radii divides inner from outer radial shells. This replaces the old fixed production-radius windows so the same code can process early expanded vesicles. The split is a geometric heuristic, not a physical leaflet detector by itself.', '',
        'A confident outer label requires radius above the split plus {:.3f} nm and orientation cosine at least {:.3f}. A confident inner label requires radius below the split minus {:.3f} nm and cosine at most -{:.3f}. Disagreement, weak orientation, or proximity to the split produces label -1 (uncertain).'.format(args.radial_margin, args.cos_min, args.radial_margin, args.cos_min), '',
        'Six nearby confidently classified heads provide optional neighbor suggestions for uncertain lipids (at least five agreeing). Previous-frame and last-confident assignments are also recorded. Neither context overrides uncertainty. Changes in confident assignment are diagnostic candidates, not verified lipid flip-flop events.', '',
        'Frames with a shell separation score below 2 or principal-axis ratio above 1.5 have all assignments marked uncertain. More than 10% uncertain also triggers frame review. The method assumes two approximately concentric vesicle-like shells and should be revised for deeply folded/nonconcentric later membranes.', '',
        '## Files and interpretation', '',
        '- `counts/all_frames.csv`: every successfully decoded snapshot, with stage, local frame/time, counts, radii and diagnostics.',
        '- `counts/<stage>.csv`: the same measurements separated by stage.',
        '- `assignments/<stage>.npz`: complete per-lipid label matrices plus separate radial/orientation labels, IDs and times. No lipid is omitted.',
        '- `identities/<stage>.csv`: stable residue IDs and atom indices for that topology.',
        '- `review/*_uncertain.csv.gz`: each uncertain lipid, measured radius/orientation, reasons, and context suggestions.',
        '- `review/*_frame_*.npz`: selected geometric snapshots for independent inspection.',
        '- `stage_summary.csv/json`, `plots/`, `validation/checks.json`, `settings.json`: summaries, figures, checks and reproducibility settings.', '',
        'Inner + outer + uncertain equals the total in every row. Radial-only and orientation-only counts each sum to the total, but are alternative heuristic classifications, not extra lipids.', '',
        'Stage-local clocks are retained. Minimization frames are optimization snapshots, not physical MD evolution. Repeated endpoints are retained rather than silently deduplicated. Unreadable frames have no invented counts; read errors are recorded in stage_summary.json.', '',
        'The old PLY datasets excluded some lipids. This analysis starts from original MD coordinates and does not reuse those exclusions or fixed historical leaflet memberships. Source file sizes and modification times were checked before and after each stage; no source coordinates were written.', '',
        '## Validation', '',
        '```json', json.dumps(checks, indent=2), '```', '',
        'Automated accounting, topology/trajectory atom-count checks, and synthetic geometry checks support implementation correctness. They do not establish that all geometric assignments are biologically correct. Review uncertainty and thresholds before meshing or training.', '',
        'Reader documentation: https://docs.mdanalysis.org/2.10.0/documentation_pages/lib/formats/libmdaxdr.html',
    ])
    (run_dir / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
