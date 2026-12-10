import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils.surfaces import make_universe, graph_assignment, stable_plateau, local_normals


def sphere(n, radius):
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    phi = i * np.pi * (3 - np.sqrt(5))
    return radius * np.column_stack([np.sqrt(1 - z * z) * np.cos(phi),
                                    np.sqrt(1 - z * z) * np.sin(phi), z])


def method_checks():
    inner, outer = sphere(300, 3.), sphere(700, 5.)
    heads = np.vstack([inner, outer])
    expected = np.repeat([0, 1], [len(inner), len(outer)])
    box = np.eye(3) * 20
    universe = make_universe(heads, box)
    rows, labels = [], []
    for cutoff in [1., 1.1, 1.2]:
        row, label, _ = graph_assignment(universe, heads, cutoff)
        assert row['plausible_two_surface_candidate']
        np.testing.assert_array_equal(label, expected)
        rows.append(row)
        labels.append(label)
    assert stable_plateau(rows, np.array(labels)) == [0, 1, 2]
    universe.atoms.positions = ((heads + [9.8, 9.1, 3.2]) % 20) * 10
    _, shifted, _ = graph_assignment(universe, heads, 1.1)
    np.testing.assert_array_equal(shifted, expected)
    universe = make_universe(heads, box)
    fragmented, _, _ = graph_assignment(universe, heads, .1)
    assert not fragmented['plausible_two_surface_candidate']
    merged, _, _ = graph_assignment(universe, heads, 2.5)
    assert merged['components'] == 1
    assert not merged['plausible_two_surface_candidate']
    direction = heads / np.linalg.norm(heads, axis=1)[:, None]
    direction[expected == 0] *= -1
    _, local_cosine, quality = local_normals(heads, direction, expected)
    assert np.all(local_cosine > .95)
    return {'known_concentric_surfaces_recovered_without_count_targets': True,
            'three_cutoff_plateau_detected': True,
            'periodic_wrapping_preserves_graph_membership': True,
            'fragmented_and_merged_graphs_rejected': True,
            'local_normals_align_with_known_inner_and_outer_directions': True}


def saved_checks(root, run):
    settings = json.loads((run / 'settings.json').read_text())
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        summaries = list(csv.DictReader(stream))
    lipid_total = 0
    for row in summaries:
        key = '{}_{:05d}'.format(row['stage'], int(row['frame']))
        with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as sample, \
                np.load(run / 'assignments' / (key + '.npz')) as result:
            labels = result['graph_labels']
            candidates = result['candidate_labels']
            components = result['component_ids']
            plateau = result['plateau_indices']
            assert labels.shape == (3549,)
            assert candidates.shape[1] == components.shape[1] == 3549
            assert np.isin(labels, [-1, 0, 1]).all()
            assert np.isin(candidates, [-1, 0, 1]).all()
            assert (components >= 0).all()
            assert len(np.unique(result['residue_indices'])) == 3549
            np.testing.assert_array_equal(result['resids'], sample['resids'])
            np.testing.assert_array_equal(result['original_labels'], sample['baseline_labels'])
            assert int((labels == 0).sum()) == int(row['graph_inner'])
            assert int((labels == 1).sum()) == int(row['graph_outer'])
            assert int((labels < 0).sum()) == int(row['graph_unassigned'])
            if len(plateau):
                assert len(plateau) >= 3
                assert result['cutoff_nm'][plateau[-1]] - result['cutoff_nm'][plateau[0]] >= settings.get('plateau_width', 0) - 1e-8
                for i in plateau:
                    np.testing.assert_array_equal(labels, candidates[i])
            else:
                assert np.all(labels == -1)
            lipid_total += len(labels)
    return {'snapshots_verified': len(summaries), 'lipid_snapshot_entries_verified': lipid_total,
            'all_snapshots_retain_3549_lipids': True,
            'every_component_including_small_groups_saved': True,
            'every_accepted_label_matches_all_selected_plateau_cutoffs': True,
            'no_acceptance_without_plateau': True,
            'baseline_labels_and_ids_unchanged': True,
            'saved_count_summaries_match_assignment_arrays': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check independent leaflet diagnostic')
    parser.add_argument('--method-only', action='store_true')
    args = parser.parse_args()
    checks = method_checks()
    if not args.method_only:
        root = Path(__file__).resolve().parent
        run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
        checks.update(saved_checks(root, run))
        (run / 'validation' / 'independent_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
