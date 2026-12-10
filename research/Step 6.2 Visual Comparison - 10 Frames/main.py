import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from utils.dataset import load_stage, open_trajectory, source_record
from utils.geometry import center_heads, minimum_image
from utils.radius import valley
from visualization import plot_frame, plot_overview


FRAMES = [50, 55, 60, 65, 70, 75, 80, 85, 90, 100]
STAGE = 'step6.2_equilibration'
# Prefer the originally illustrated 0.15/0.10 setting. If it has no two-peak
# candidate, use a fixed fallback order, never chosen to improve agreement.
PRIORITY = [(.15, .10), (.10, .10), (.20, .10), (.15, .20), (.10, .20), (.20, .20)]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(heads, directions):
    radius = np.linalg.norm(heads, axis=1)
    cosine = np.sum(heads*directions, axis=1) / np.maximum(
        radius*np.linalg.norm(directions, axis=1), 1e-12)
    trials = [valley(radius, width, sigma) for width, sigma in PRIORITY]
    chosen = next((i for i, (r, h) in enumerate(trials) if np.isfinite(r['threshold_nm'])), None)
    candidate, histogram = trials[chosen] if chosen is not None else trials[0]
    threshold = candidate['threshold_nm']
    radial = np.full(len(heads), -1, dtype=np.int8)
    if np.isfinite(threshold):
        radial = (radius >= threshold).astype(np.int8)
    direction = np.full(len(heads), -1, dtype=np.int8)
    direction[cosine <= -.2] = 0
    direction[cosine >= .2] = 1
    mismatch = (radial >= 0) & (direction >= 0) & (radial != direction)
    weak = direction < 0
    # Near-radius-threshold flags are separate from the raw radial split.
    near = np.abs(radius-threshold) < .15 if np.isfinite(threshold) else np.zeros(len(heads), dtype=bool)
    return {'radius': radius, 'cosine': cosine, 'radial': radial,
            'direction': direction, 'mismatch': mismatch, 'weak': weak,
            'near_threshold': near, 'candidate': candidate, 'histogram': histogram,
            'all_trials': [r for r, h in trials], 'candidate_available': chosen is not None}


def average(radius, labels, value):
    return float(radius[labels == value].mean()) if np.any(labels == value) else np.nan


def run(args):
    root = Path(__file__).resolve().parent
    out = Path(args.output_dir) / ('run_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['images', 'snapshots', 'tables', 'validation']:
        (out/folder).mkdir(parents=True, exist_ok=False)
    stage = load_stage(args.data_dir, STAGE)
    before = [source_record(stage[k]) for k in ['topology', 'trajectory']]
    with (Path(args.archive_dir)/'counts'/(STAGE+'.csv')).open(encoding='utf-8') as stream:
        archive_rows = {int(r['frame']): r for r in csv.DictReader(stream)}
    summary, comparisons, snapshots, validation = [], [], [], []
    with h5py.File(Path(args.archive_dir)/'stages'/(STAGE+'.h5'), 'r') as archived, open_trajectory(stage['trajectory']) as trajectory:
        archived_frames = archived['frame'][:]
        for f in range(max(FRAMES)+1):
            frame = trajectory.read()
            if f not in FRAMES:
                continue
            raw = frame.x[stage['indices'][:, 0]].astype(float)
            center, heads = center_heads(raw, frame.box)
            # Match the previous primary PO4 mean center exactly.
            heads = heads-heads.mean(0)
            a = minimum_image(frame.x[stage['indices'][:, 1]]-raw, frame.box)
            b = minimum_image(frame.x[stage['indices'][:, 2]]-raw, frame.box)
            directions = -(a+b)/2
            result = compare(heads, directions)
            i = int(np.flatnonzero(archived_frames == f)[0])
            np.testing.assert_allclose(result['radius'], archived['radii_nm'][i, 0], atol=2e-6, rtol=0)
            np.testing.assert_allclose(result['cosine'], archived['cosines'][i, 0], atol=1e-7, rtol=0)
            assert archive_rows[f]['po4_cog_clear_valley'] == 'False'
            radial, direction = result['radial'], result['direction']
            finite = result['candidate_available']
            row = {'frame': f, 'time_ps': float(frame.time), 'total_lipids': len(heads),
                   'candidate_radius_threshold_nm': float(result['candidate']['threshold_nm']),
                   'radius_inner': int((radial == 0).sum()) if finite else '',
                   'radius_outer': int((radial == 1).sum()) if finite else '',
                   'direction_inner': int((direction == 0).sum()),
                   'direction_outer': int((direction == 1).sum()),
                   'weak_direction': int(result['weak'].sum()),
                   'mismatch': int(result['mismatch'].sum()) if finite else '',
                   'radius_inner_direction_outer': int(((radial == 0) & (direction == 1)).sum()) if finite else '',
                   'radius_outer_direction_inner': int(((radial == 1) & (direction == 0)).sum()) if finite else '',
                   'near_radius_threshold': int(result['near_threshold'].sum()) if finite else '',
                   'mean_radius_radius_inner_nm': average(result['radius'], radial, 0),
                   'mean_radius_radius_outer_nm': average(result['radius'], radial, 1),
                   'mean_radius_direction_inner_nm': average(result['radius'], direction, 0),
                   'mean_radius_direction_outer_nm': average(result['radius'], direction, 1),
                   'hist_bin_width_nm': result['candidate']['bin_width_nm'],
                   'hist_smoothing_width_nm': result['candidate']['smooth_width_nm'],
                   'candidate_setting_reason': result['candidate']['reason'],
                   'original_frame_valley_accepted': False,
                   'original_combined_inner': int(archive_rows[f]['po4_cog_inner']),
                   'original_combined_outer': int(archive_rows[f]['po4_cog_outer']),
                   'original_combined_undefined': int(archive_rows[f]['po4_cog_undefined']),
                   'interpretation': 'illustrative candidate only; no final reassignment'}
            assert row['direction_inner']+row['direction_outer']+row['weak_direction'] == 3549
            if finite:
                assert row['radius_inner']+row['radius_outer'] == 3549
                assert row['mismatch'] == row['radius_inner_direction_outer']+row['radius_outer_direction_inner']
            np.savez_compressed(out/'snapshots'/'frame_{:05d}.npz'.format(f),
                                heads_nm=heads, tail_nm=heads-directions,
                                direction_nm=directions, radius_nm=result['radius'], cosine=result['cosine'],
                                radius_labels=radial, direction_labels=direction,
                                mismatch=result['mismatch'], weak_direction=result['weak'],
                                near_threshold=result['near_threshold'],
                                resids=stage['identities'][:, 1], residue_indices=stage['identities'][:, 0],
                                center_global_nm=center, threshold_nm=result['candidate']['threshold_nm'])
            lipids = [{'resid': int(stage['identities'][j, 1]), 'radius_nm': float(result['radius'][j]),
                       'direction_cosine': float(result['cosine'][j]), 'radius_label': int(radial[j]),
                       'direction_label': int(direction[j]), 'mismatch': bool(result['mismatch'][j]),
                       'weak_direction': bool(result['weak'][j]), 'near_radius_threshold': bool(result['near_threshold'][j])}
                      for j in range(len(heads))]
            write_csv(out/'tables'/'frame_{:05d}_lipids.csv'.format(f), lipids)
            comparisons.extend([{'frame': f, **r} for r in result['all_trials']])
            summary.append(row)
            snapshots.append((row, heads, directions, result, stage['identities'][:, 1]))
            validation.append({'frame': f, 'radii_match_previous_archive': True,
                               'cosines_match_previous_archive': True, 'all_3549_identities_retained': True})
    assert before == [source_record(stage[k]) for k in ['topology', 'trajectory']]
    # Identical 3D coordinate limits and camera angles make frames comparable.
    limit = max(np.abs(item[1]).max() for item in snapshots)+.5
    for row, heads, directions, result, resids in snapshots:
        plot_frame(row, heads, directions, result, resids, limit,
                   out/'images'/'Step6_2_Frame_{:05d}.png'.format(row['frame']))
        print('Plotted frame {}: candidate {}, mismatches {}'.format(
            row['frame'], row['candidate_radius_threshold_nm'], row['mismatch']), flush=True)
    plot_overview(snapshots, out/'images'/'Radius_Overview_10_Frames.png')
    write_csv(out/'summary.csv', summary)
    write_csv(out/'tables'/'all_histogram_trials.csv', comparisons)
    (out/'validation'/'checks.json').write_text(json.dumps({'frames': validation,
        'sources': before, 'source_size_mtime_unchanged': True,
        'definitions': {'radius': 'candidate threshold only; no forced threshold when no peaks',
                        'direction_inner': 'cosine <= -0.2', 'direction_outer': 'cosine >= 0.2',
                        'weak': 'absolute cosine < 0.2',
                        'mismatch': 'radius and strong direction give opposite labels'}}, indent=2), encoding='utf-8')
    write_report(out, summary)
    (out/'settings.json').write_text(json.dumps({**vars(args), 'frames': FRAMES,
        'histogram_priority': PRIORITY, 'max_overview_arrows': 40, 'max_zoom_arrows': 35,
        'note': 'No changes to earlier validated/rejected classifications; these splits are explanatory candidates.'}, indent=2), encoding='utf-8')
    (out/'validation'/'code_sha256.json').write_text(json.dumps({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob('*.py')}, indent=2), encoding='utf-8')
    (Path(args.output_dir)/'LATEST_RUN.txt').write_text(out.name, encoding='utf-8')
    print(out, flush=True)


def write_report(out, rows):
    lines = ['# Step 6.2: ten-frame visual comparison', '',
             'Frames 50,55,60,65,70,75,80,85,90,100, using original zero-based source frame indices. Every frame has 3,549 lipids. Primary center: each frame\'s periodic reconstructed PO4 center of geometry.', '',
             '**None of these frames passed the earlier whole-frame clear-valley rules. Radius splits here are explanatory candidates only; original combined inner/outer/undefined results are not changed.**', '',
             'Blue = inner, orange = outer, gray = weak/undefined, magenta = radius/direction mismatch, green arrows = actual tail-to-head direction. A mismatch is a lipid for which a candidate radius label opposes a strong direction label. Weak direction is counted separately; near-threshold lipids are also flagged separately.', '',
             'Direction-only inner uses cosine <=-0.2; outer >=0.2; values between are weak. Direction is measured relative to the vesicle-center radial vector in this visual comparison, matching the archived radius study. These are not the local-normal surface-core assignments from a different experiment.', '',
             'The display threshold uses the fixed histogram priority in settings.json, starting at 0.15 nm bins and 0.10 nm smoothing. If no candidate is detected there, a fixed fallback order is used without looking at direction agreement or desired counts. If no setting detects two peaks, the radius split and mismatch are unavailable rather than fabricated.', '',
             '| Frame | Total | Radius inner | Radius outer | Direction inner | Direction outer | Weak direction | Mismatch | Candidate threshold nm |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        threshold = '{:.3f}'.format(r['candidate_radius_threshold_nm']) if np.isfinite(r['candidate_radius_threshold_nm']) else 'N/A'
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            r['frame'], r['total_lipids'], r['radius_inner'] if r['radius_inner'] != '' else 'N/A',
            r['radius_outer'] if r['radius_outer'] != '' else 'N/A', r['direction_inner'],
            r['direction_outer'], r['weak_direction'], r['mismatch'] if r['mismatch'] != '' else 'N/A', threshold))
    lines += ['', 'Radius inner + radius outer = total where a candidate exists. Direction inner + direction outer + weak = total. Mismatch is an overlapping disagreement subset, not an extra lipid category to add to those totals.', '',
              'Each full-size image includes radius distribution, radius-only 3D groups, direction-only 3D groups, mismatch map/arrows, radius-versus-direction scatter, a magnified mismatch patch and a numeric table. Arrows are capped deterministically for readability; all mismatch points and all per-lipid measurements remain saved. Zoom patches are selected by maximum mismatch density, not hand-picked.', '',
              'summary.csv additionally reports mean radii of inner/outer groups under both methods. tables/*_lipids.csv contains each individual lipid\'s radius, direction and mismatch flag. Raw selected coordinates and labels are in snapshots/*.npz. All image/table counts were checked against those arrays and the previous full-study archive. Original data and prior classifications remain unchanged.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Ten visual comparisons of step 6.2')
    parser.add_argument('--data-dir', default=(r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)\DLPC_vesicle_100A\gromacs'))
    parser.add_argument('--archive-dir', default=(r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026\Radius Analysis From Step 6.2 Frame 50\results\run_20261108_111258'))
    parser.add_argument('--output-dir', default=str(root/'results'))
    run(parser.parse_args())
