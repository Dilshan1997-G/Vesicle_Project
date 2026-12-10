import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils.review import temporal_context, neighbor_context, decide


def check_method():
    # A one-frame ambiguity with matching original labels on both sides.
    labels = np.array([[1, 0], [1, 0], [-1, -1], [1, 1], [1, 1]], dtype=np.int8)
    before, after, left_gap, right_gap = temporal_context(labels, 2)
    assert before[2].tolist() == [1, 0]
    assert after[2].tolist() == [1, 1]
    assert decide(before[2], after[2], np.array([1, 0])).tolist() == [1, -1]
    assert decide(np.array([-1]), np.array([1]), np.array([1])).tolist() == [-1]
    # A long gap may not be filled by propagating previous proposals.
    gap = np.array([[0], [-1], [-1], [-1], [-1], [-1], [0]], dtype=np.int8)
    left, right, _, _ = temporal_context(gap, 2)
    assert left[3, 0] == right[3, 0] == -1
    # Six known nearby heads support a seventh ambiguous head.
    angles = np.arange(6) * np.pi / 3
    near = np.column_stack([.7 * np.cos(angles), .7 * np.sin(angles), np.zeros(6)])
    coordinates = np.vstack([near, [0, 0, 0]])
    original = np.array([1] * 6 + [-1], dtype=np.int8)
    unknown, suggestions, _ = neighbor_context(coordinates, original)
    assert unknown.tolist() == [6] and suggestions.tolist() == [1]
    # Remote neighbors or an evenly divided local vote must not assign a label.
    far = coordinates.copy()
    far[:6] *= 4
    assert neighbor_context(far, original)[1].tolist() == [-1]
    mixed = np.array([0, 0, 0, 1, 1, 1, -1], dtype=np.int8)
    assert neighbor_context(coordinates, mixed)[1].tolist() == [-1]
    return {'matching_two_sided_context': True, 'conflicting_history_stays_unresolved': True,
            'missing_history_stays_unresolved': True, 'no_provisional_propagation': True,
            'local_support_required': True, 'far_or_mixed_neighbors_rejected': True}


def check_run(run_dir, baseline, window):
    summaries = json.loads((run_dir / 'stage_summary.json').read_text(encoding='utf-8'))
    frame_total = case_total = provisional_total = 0
    for stage in summaries:
        name = stage['stage']
        with np.load(baseline / 'assignments' / (name + '.npz')) as original_file, \
                np.load(run_dir / 'assignments' / (name + '.npz')) as revised_file:
            original = original_file['labels']
            labels = revised_file['labels']
            status = revised_file['status']
            neighbors = revised_file['neighbor_labels']
            np.testing.assert_array_equal(original, revised_file['original_labels'])
            np.testing.assert_array_equal(original_file['resids'], revised_file['resids'])
            np.testing.assert_array_equal(original_file['residue_indices'], revised_file['residue_indices'])
            known = original >= 0
            assert np.array_equal(labels[known], original[known])
            assert np.all(status[known] == 0)
            assert np.all(status[~known] >= 1)
            assert np.array_equal(status == 2, labels < 0)
            before, after, _, _ = temporal_context(original, window)
            proposed = status == 1
            assert np.all(before[proposed] == after[proposed])
            assert np.all(before[proposed] == neighbors[proposed])
            assert np.all(labels[proposed] == neighbors[proposed])
            assert np.all(labels[proposed] >= 0)
            with (run_dir / 'counts' / (name + '.csv')).open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == len(original)
            for f, row in enumerate(rows):
                assert int(row['original_uncertain']) == int((original[f] < 0).sum())
                assert int(row['remaining_uncertain']) == int((labels[f] < 0).sum())
                assert int(row['inner_including_provisional']) == int((labels[f] == 0).sum())
                assert int(row['outer_including_provisional']) == int((labels[f] == 1).sum())
                assert sum(int(row[k]) for k in ['inner_including_provisional', 'outer_including_provisional', 'remaining_uncertain']) == 3549
            frame_total += len(original)
            case_total += int((original < 0).sum())
            provisional_total += int(proposed.sum())
    return {'frames_verified': frame_total, 'original_uncertain_cases': case_total,
            'provisional_cases_verified': provisional_total,
            'original_confident_labels_unchanged': True,
            'all_proposals_have_matching_neighbor_and_two_sided_context': True,
            'all_frames_retain_3549_lipids': True, 'csvs_match_assignment_arrays': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify leaflet assignment review')
    parser.add_argument('--run-dir', default=None)
    parser.add_argument('--method-only', action='store_true')
    args = parser.parse_args()
    checks = check_method()
    if not args.method_only:
        root = Path(__file__).resolve().parent
        run_dir = Path(args.run_dir) if args.run_dir else root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
        settings = json.loads((run_dir / 'settings.json').read_text())
        # Prefer the bundled baseline, so verification works after copying folders.
        baseline = root / 'inputs' / 'baseline'
        checks.update(check_run(run_dir, baseline, settings['window']))
        (run_dir / 'validation' / 'independent_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
