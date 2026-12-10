import csv
import json
from pathlib import Path

import numpy as np

from utils.geometry import center_heads
from utils.radius import analyze_center


def sphere(n, radius):
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    phi = i * np.pi * (3 - np.sqrt(5))
    return radius[:, None] * np.column_stack([np.sqrt(1-z*z)*np.cos(phi),
                                             np.sqrt(1-z*z)*np.sin(phi), z])


def method_checks():
    rng = np.random.default_rng(41)
    radii = np.r_[rng.normal(8, .1, 1430), rng.normal(11, .1, 2119)]
    heads = np.vstack([sphere(1430, radii[:1430]), sphere(2119, radii[1430:])])
    expected = np.repeat([0, 1], [1430, 2119])
    directions = heads / np.linalg.norm(heads, axis=1)[:, None]
    directions[expected == 0] *= -1
    center = heads.mean(axis=0)
    result = analyze_center(heads, directions, center)
    assert result['usable']
    np.testing.assert_array_equal(result['labels'], expected)
    assert 9.2 < result['threshold'] < 9.8
    assert any(r['threshold_rule'] == 'midpoint_of_broad_empty_gap' for r in result['settings'])
    # A single broad shell must not be forced into two leaflets.
    one_shell = sphere(3549, rng.normal(10, .3, 3549))
    assert not analyze_center(one_shell, one_shell / np.linalg.norm(one_shell, axis=1)[:, None], np.zeros(3))['usable']
    box = np.eye(3) * 40
    _, relative = center_heads(heads, box)
    _, shifted = center_heads((heads + [38.1, 17.2, 5.4]) % 40, box)
    np.testing.assert_allclose(np.linalg.norm(relative, axis=1), np.linalg.norm(shifted, axis=1), atol=1e-6)
    shifted_center = analyze_center(heads, directions, center + [.1, 0, 0])
    np.testing.assert_array_equal(shifted_center['labels'], expected)
    return {'known_two_shell_labels_recovered': True, 'empty_gap_midpoint_used': True,
            'single_peak_distribution_not_forced_into_two_groups': True,
            'periodic_translation_preserves_radii': True,
            'known_clear_shell_labels_stable_to_small_center_shift': True}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = '{}_{:05d}'.format(row['stage'], int(row['frame']))
        with np.load(root / 'inputs' / 'snapshots' / (key+'.npz')) as sample, \
                np.load(run / 'assignments' / (key+'.npz')) as data:
            assert len(np.unique(sample['residue_indices'])) == 3549
            np.testing.assert_array_equal(sample['resids'], data['resids'])
            np.testing.assert_array_equal(sample['original_labels'], data['original_labels'])
            assert float(sample['com_implementation_check_max_error_nm']) <= 1e-6
            np.testing.assert_allclose(sample['po4_center_nm'], sample['head_nm'].mean(0), atol=1e-9)
            for prefix, label_key, radius_key, center_key in [
                    ('po4_cog', 'po4_labels', 'po4_radii_nm', 'po4_center_nm'),
                    ('lipid_com', 'com_labels', 'com_radii_nm', 'lipid_com_nm')]:
                np.testing.assert_allclose(data[radius_key], np.linalg.norm(sample['head_nm'] - sample[center_key], axis=1))
                labels = data[label_key]
                assert np.isin(labels, [-1, 0, 1]).all()
                for title, value in [('inner', 0), ('outer', 1), ('undefined', -1)]:
                    assert int(row[prefix+'_'+title]) == int((labels == value).sum())
                assert sum(int(row[prefix+'_'+title]) for title in ['inner', 'outer', 'undefined']) == 3549
                if row[prefix+'_clear_valley'] == 'False':
                    assert np.all(labels == -1)
        for path in (run / 'assignments').glob(key + '*_hist_*.npz'):
            with np.load(path) as histogram:
                assert int(histogram['counts'].sum()) == 3549
    checks = {**method_checks(), 'snapshots_verified': len(rows),
              'all_radii_match_saved_centers_and_positions': True,
              'all_mass_centers_match_independent_MDAnalysis_calculation': True,
              'every_raw_histogram_accounts_for_3549_lipids': True,
              'all_labels_counts_and_original_ids_verified': True}
    (run / 'validation' / 'saved_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
