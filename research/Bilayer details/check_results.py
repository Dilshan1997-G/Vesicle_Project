import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils.leaflets import classify


def synthetic_checks():
    """Known labels on a synthetic bilayer, including PBC and bad orientations."""
    n = 1000
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    phi = i * np.pi * (3 - np.sqrt(5))
    unit = np.column_stack([np.sqrt(1 - z * z) * np.cos(phi),
                            np.sqrt(1 - z * z) * np.sin(phi), z])
    unit = np.concatenate([unit, unit])
    radius = np.repeat([8., 11.], n)
    heads = unit * radius[:, None]
    direction = unit * np.repeat([-1., 1.], n)[:, None]
    tails = heads - .8 * direction
    positions = np.stack([heads, tails, tails], axis=1).reshape(-1, 3)
    indices = np.arange(len(positions)).reshape(-1, 3)
    box = np.eye(3) * 40
    expected = np.repeat([0, 1], n)
    base = classify(positions, box, indices)
    assert np.array_equal(base['labels'], expected)
    shifted = (positions + [37.1, 1.2, 22.4]) % 40
    assert np.array_equal(classify(shifted, box, indices)['labels'], expected)
    angle = .67
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    rotated = positions @ rotation.T + 20
    assert np.array_equal(classify(rotated, box, indices)['labels'], expected)
    damaged = positions.copy()
    # Reverse orientation for twenty lipids without moving their PO4 positions.
    damaged[indices[:20, 1]] = heads[:20] + .8 * direction[:20]
    damaged[indices[:20, 2]] = heads[:20] + .8 * direction[:20]
    labels = classify(damaged, box, indices)['labels']
    assert np.all(labels[:20] == -1)
    assert np.array_equal(labels[20:], expected[20:])
    return {'known_inner_outer_labels': True, 'periodic_translation_invariance': True,
            'rigid_rotation_invariance': True, 'discordant_lipids_retained_as_uncertain': True}


def check_saved(run_dir):
    with (run_dir / 'counts' / 'all_frames.csv').open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    summaries = json.loads((run_dir / 'stage_summary.json').read_text(encoding='utf-8'))
    assert len(rows) == sum(s['frames_read'] for s in summaries)
    for s in summaries:
        stage_rows = [r for r in rows if r['stage'] == s['stage']]
        with np.load(run_dir / 'assignments' / (s['stage'] + '.npz')) as data:
            labels = data['labels']
            assert labels.shape == (s['frames_read'], s['total_lipids'])
            assert len(np.unique(data['residue_indices'])) == s['total_lipids']
            assert np.isin(labels, [-1, 0, 1]).all()
            for column, value in [('inner', 0), ('outer', 1), ('uncertain', -1)]:
                np.testing.assert_array_equal((labels == value).sum(1),
                                              [int(r[column]) for r in stage_rows])
            assert np.array_equal(data['frame'], np.arange(len(stage_rows)))
    for r in rows:
        total = int(r['total_lipids'])
        assert sum(int(r[k]) for k in ['inner', 'outer', 'uncertain']) == total
        assert int(r['radial_inner']) + int(r['radial_outer']) == total
        assert int(r['orientation_inner']) + int(r['orientation_outer']) == total
    return {'saved_assignment_matrices_match_every_csv_count': True,
            'unique_residue_indices_in_each_stage': True,
            'all_label_values_valid': True, 'all_frames_conserve_lipids': True,
            'frames_verified': len(rows)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify bilayer census results')
    parser.add_argument('--run-dir', type=str, default=None)
    args = parser.parse_args()
    checks = synthetic_checks()
    if args.run_dir:
        root = Path(args.run_dir)
    else:
        results = Path(__file__).resolve().parent / 'results'
        latest = results / 'LATEST_RUN.txt'
        root = results / latest.read_text(encoding='utf-8').strip() if latest.exists() else None
    if root:
        checks.update(check_saved(root))
        (root / 'validation' / 'independent_checks.json').write_text(
            json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
