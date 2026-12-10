import csv
import json
from pathlib import Path

import numpy as np

from utils.method import analyze, split_graph


def fibonacci(n, radius):
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    angle = i * np.pi * (3 - np.sqrt(5))
    return radius * np.column_stack([np.sqrt(1 - z*z) * np.cos(angle),
                                    np.sqrt(1 - z*z) * np.sin(angle), z])


def known_bilayer(deformed=False, reversed_heads=False):
    points = np.vstack([fibonacci(1430, 8), fibonacci(2119, 11)])
    expected = np.repeat([0, 1], [1430, 2119])
    scales = np.array([1.25, .85, 1.]) if deformed else np.ones(3)
    heads = points * scales
    normal = points / scales
    if deformed:
        normal[:, 0] -= .24 * np.cos(heads[:, 0] / 5) * normal[:, 2]
        heads[:, 2] += 1.2 * np.sin(heads[:, 0] / 5)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    normal[expected == 0] *= -1
    corrupted = np.arange(0, 3549, 150) if reversed_heads else np.array([], dtype=int)
    normal[corrupted] *= -1
    return heads, normal, expected, corrupted


def synthetic_checks():
    rows = []
    for name, deformed, reversed_heads in [('concentric', False, False),
                                          ('deformed', True, False),
                                          ('deformed_reversed_directions', True, True)]:
        heads, direction, expected, corrupted = known_bilayer(deformed, reversed_heads)
        result = analyze(heads, direction, np.eye(3) * 40, True)
        labels = result['labels']
        assigned = labels >= 0
        accuracy = float((labels[assigned] == expected[assigned]).mean()) if assigned.any() else None
        coverage = float(assigned.mean())
        row = {'case': name, 'known_lipids': len(heads), 'supported_fraction': coverage,
               'correct_fraction_among_supported': accuracy,
               'deliberately_reversed_directions': len(corrupted),
               'reversed_directions_left_unresolved': int((labels[corrupted] < 0).sum())}
        # A high coverage threshold is a diagnostic success criterion on these
        # controlled examples, not a parameter-selection target on real data.
        assert accuracy is not None and accuracy >= .99, row
        assert coverage >= .85, row
        rows.append(row)
    heads, _, _, _ = known_bilayer()
    # One connected giant component plus isolated heads is not two leaflets.
    pairs = np.column_stack([np.arange(3547), np.arange(1, 3548)])
    invalid, _, info = split_graph(heads, pairs)
    assert not info['valid_surface_partition']
    assert np.all(invalid == -1)
    return {'known_geometry_cases': rows, 'giant_plus_tiny_partition_rejected': True,
            'criteria_met': True,
            'note': 'Generated geometry labels are known; real MD labels are not ground truth.'}


def saved_checks(root, run):
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = '{}_{:05d}'.format(row['stage'], int(row['frame']))
        with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as sample:
            for method, prefix in [('distance_only', 'distance'), ('direction_aware', 'aware')]:
                with np.load(run / 'assignments' / (key + '_' + method + '.npz')) as data:
                    labels, preliminary = data['labels'], data['graph_labels']
                    np.testing.assert_array_equal(data['original_labels'], sample['baseline_labels'])
                    np.testing.assert_array_equal(data['resids'], sample['resids'])
                    assert len(labels) == len(np.unique(data['residue_indices'])) == 3549
                    assert np.isin(labels, [-1, 0, 1]).all()
                    valid = labels >= 0
                    assert np.all(labels[valid] == preliminary[valid])
                    assert np.all(data['agreement'][valid] >= .95)
                    assert np.all(data['votes'][valid] >= .5 * len(data['assignments']))
                    assert np.all(data['local_cosines'][:, valid] >= .2)
                    assert np.all(data['local_qualities'][:, valid] <= .1)
                    for name, value in [('inner', 0), ('outer', 1), ('unresolved', -1)]:
                        assert int(row[prefix + '_' + name]) == int((labels == value).sum())
                    with (run / 'tables' / (key + '_' + method + '_settings.csv')).open() as stream:
                        configurations = list(csv.DictReader(stream))
                    for i, configuration in enumerate(configurations):
                        if configuration['valid_surface_partition'] == 'False':
                            assert np.all(data['assignments'][i] == -1)
    return {'snapshots_verified': len(rows), 'all_snapshots_retain_3549_identities': True,
            'original_labels_preserved': True, 'supported_labels_meet_all_normal_scales': True,
            'supported_labels_meet_graph_vote_criteria': True,
            'invalid_partitions_never_supply_candidate_labels': True,
            'saved_counts_match_label_arrays': True}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    checks = saved_checks(root, run)
    (run / 'validation' / 'saved_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
