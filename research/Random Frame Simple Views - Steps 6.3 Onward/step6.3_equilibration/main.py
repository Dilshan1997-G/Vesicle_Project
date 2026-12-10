"""Make ten reproducible random-frame views, using the preceding method."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from utils.dataset import load_stage, open_trajectory, source_record
from utils.geometry import center_heads, minimum_image
from utils.radius import valley
from visualization import plot_frame

DATA = Path(r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)\DLPC_vesicle_100A\gromacs')
ARCHIVE = Path(r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026\Radius Analysis From Step 6.2 Frame 50\results\run_20261108_111258')
PRIORITY = [(.15, .10), (.10, .10), (.20, .10), (.15, .20), (.10, .20), (.20, .20)]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(heads, vectors):
    radius = np.linalg.norm(heads, axis=1)
    cosine = np.sum(heads*vectors, axis=1)/np.maximum(radius*np.linalg.norm(vectors, axis=1), 1e-12)
    trials = [valley(radius, width, sigma)[0] for width, sigma in PRIORITY]
    candidate = next((r for r in trials if np.isfinite(r['threshold_nm'])), trials[0])
    threshold = candidate['threshold_nm']
    radial = np.full(len(heads), -1, dtype=np.int8)
    if np.isfinite(threshold):
        radial = (radius >= threshold).astype(np.int8)
    direction = np.full(len(heads), -1, dtype=np.int8)
    direction[cosine <= -.2] = 0
    direction[cosine >= .2] = 1
    # Disjoint display groups: 0 inner agreement, 1 outer agreement,
    # 2 strong disagreement, 3 weak direction or missing radial candidate.
    groups = np.full(len(heads), 3, dtype=np.int8)
    groups[(radial == 0) & (direction == 0)] = 0
    groups[(radial == 1) & (direction == 1)] = 1
    groups[(radial >= 0) & (direction >= 0) & (radial != direction)] = 2
    return radius, cosine, radial, direction, groups, candidate, trials


def run(root, config):
    output = root/'results'
    if output.exists():
        raise FileExistsError('Results already exist. Choose a fresh output folder to preserve them.')
    for name in ['images', 'snapshots', 'tables', 'validation']:
        (output/name).mkdir(parents=True, exist_ok=True)
    stage = load_stage(DATA, config['stage'])
    sources = [source_record(stage[key]) for key in ['topology', 'trajectory']]
    rows, scenes, all_trials = [], [], []
    with h5py.File(ARCHIVE/'stages'/(config['stage']+'.h5'), 'r') as archive, open_trajectory(stage['trajectory']) as trajectory:
        frames = archive['frame'][:]
        # seek builds its offsets in memory, without modifying the original MD.
        for frame_index in config['frames']:
            print(f"Reading {config['stage']} frame {frame_index}", flush=True)
            trajectory.seek(frame_index)
            frame = trajectory.read()
            raw = frame.x[stage['indices'][:, 0]].astype(float)
            center, heads = center_heads(raw, frame.box)
            heads -= heads.mean(0)
            vectors = -(minimum_image(frame.x[stage['indices'][:, 1]]-raw, frame.box)
                        + minimum_image(frame.x[stage['indices'][:, 2]]-raw, frame.box))/2
            radius, cosine, radial, direction, groups, candidate, trials = classify(heads, vectors)
            index = int(np.flatnonzero(frames == frame_index)[0])
            np.testing.assert_allclose(radius, archive['radii_nm'][index, 0], atol=2e-6, rtol=0)
            np.testing.assert_allclose(cosine, archive['cosines'][index, 0], atol=1e-7, rtol=0)
            accepted = archive['hist_accepted'][index, 0].astype(bool)
            thresholds = archive['thresholds_nm'][index, 0][accepted]
            valley_pass = len(thresholds) >= 4 and np.ptp(thresholds) <= .30+1e-8
            previous = archive['labels'][index, 0]
            row = {'stage': config['stage'], 'frame': frame_index, 'time_ps': float(frame.time),
                   'total': len(heads), 'inner_agreement': int((groups == 0).sum()),
                   'outer_agreement': int((groups == 1).sum()), 'mismatch': int((groups == 2).sum()),
                   'weak_or_unavailable': int((groups == 3).sum()),
                   'weak_direction': int((direction < 0).sum()),
                   'candidate_radius_nm': float(candidate['threshold_nm']),
                   'radius_inner': int((radial == 0).sum()), 'radius_outer': int((radial == 1).sum()),
                   'direction_inner': int((direction == 0).sum()), 'direction_outer': int((direction == 1).sum()),
                   'previous_full_valley_pass': bool(valley_pass),
                   'previous_combined_inner': int((previous == 0).sum()),
                   'previous_combined_outer': int((previous == 1).sum()),
                   'previous_combined_undefined': int((previous < 0).sum()),
                   'display_interpretation': 'candidate radius-direction agreement; not final assignments'}
            for label, labels in [('radius', radial), ('direction', direction)]:
                for name, value in [('inner', 0), ('outer', 1)]:
                    mask = labels == value
                    row[f'mean_{label}_{name}_radius_nm'] = float(radius[mask].mean()) if mask.any() else float('nan')
            assert sum(row[k] for k in ['inner_agreement', 'outer_agreement', 'mismatch', 'weak_or_unavailable']) == 3549
            np.savez_compressed(output/'snapshots'/f'frame_{frame_index:05d}.npz',
                heads_nm=heads, vectors_nm=vectors, radius_nm=radius, cosine=cosine,
                radius_labels=radial, direction_labels=direction, groups=groups,
                threshold_nm=candidate['threshold_nm'], identities=stage['identities'], center_global_nm=center)
            write_csv(output/'tables'/f'frame_{frame_index:05d}_lipids.csv', [
                {'resid': int(stage['identities'][i, 1]), 'radius_nm': float(radius[i]),
                 'direction_cosine': float(cosine[i]), 'radius_label': int(radial[i]),
                 'direction_label': int(direction[i]), 'display_group': int(groups[i])} for i in range(len(heads))])
            all_trials.extend([{'frame': frame_index, **trial} for trial in trials])
            rows.append(row)
            scenes.append((heads, groups, row))
    assert sources == [source_record(stage[key]) for key in ['topology', 'trajectory']]
    limit = max(np.abs(heads).max() for heads, groups, row in scenes)+.5
    for heads, groups, row in scenes:
        plot_frame(heads, groups, row, limit, output/'images'/f"Frame_{row['frame']:05d}.png")
    write_csv(output/'summary.csv', rows)
    write_csv(output/'tables'/'histogram_trials.csv', all_trials)
    (output/'validation'/'checks.json').write_text(json.dumps({
        'all_selected_radii_and_cosines_match_prior_archive': True,
        'source_size_mtime_unchanged': True, 'sources': sources,
        'count_partition_passed': True}, indent=2))
    print(f"Completed {config['stage']}", flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, default=root)
    args = parser.parse_args()
    run(args.output_root, json.loads((root/'config.json').read_text()))
