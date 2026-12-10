import csv
import json
from pathlib import Path

import numpy as np

from utils.geometry import center_heads
from utils.radius import analyze_center
import argparse
import h5py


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
    parser = argparse.ArgumentParser(description='Verify full radius study archives')
    parser.add_argument('--run-dir', default=None)
    parser.add_argument('--reference-dir', default=(
        r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1'
        r'\New Bilayer Project - NOV 2026\Vesicle Center and Radius Study'
        r'\results\run_20261108_101256\assignments'))
    args = parser.parse_args()
    run = Path(args.run_dir) if args.run_dir else root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    total = compared = 0
    files = sorted((run / 'stages').glob('*.h5'))
    for path in files:
        name = path.stem
        with (run / 'counts' / (name+'.csv')).open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        with h5py.File(path, 'r') as archive:
            assert archive.attrs['complete']
            assert len(archive['frame']) == len(rows)
            assert len(np.unique(archive['identities'][:, 0])) == 3549
            frames = archive['frame'][:]
            assert np.all(np.diff(frames) == 1)
            assert frames[0] == (50 if name == 'step6.2_equilibration' else 0)
            for start in range(0, len(rows), 128):
                end = min(len(rows), start+128)
                labels = archive['labels'][start:end]
                assert np.isin(labels, [-1, 0, 1]).all()
                assert np.isfinite(archive['radii_nm'][start:end]).all()
                assert np.isfinite(archive['cosines'][start:end]).all()
                assert np.all(archive['hist_counts'][start:end].sum(axis=-1) == 3549)
                for center, prefix in enumerate(['po4_cog', 'lipid_com']):
                    for label, value in [('inner', 0), ('outer', 1), ('undefined', -1)]:
                        np.testing.assert_array_equal((labels[:, center] == value).sum(1),
                            [int(r[prefix+'_'+label]) for r in rows[start:end]])
                    rejected = np.array([r[prefix+'_clear_valley'] == 'False' for r in rows[start:end]])
                    assert np.all(labels[rejected, center] == -1)
            reference = Path(args.reference_dir)
            if reference.exists():
                for old_path in reference.glob(name+'_*.npz'):
                    tail = old_path.stem[len(name)+1:]
                    if not tail.isdigit():
                        continue
                    frame = int(tail)
                    if frame < frames[0] or frame > frames[-1]:
                        continue
                    i = int(np.flatnonzero(frames == frame)[0])
                    with np.load(old_path) as old:
                        for center, prefix in [(0, 'po4'), (1, 'com')]:
                            np.testing.assert_allclose(archive['radii_nm'][i, center], old[prefix+'_radii_nm'], atol=2e-6, rtol=0)
                            np.testing.assert_array_equal(archive['labels'][i, center], old[prefix+'_labels'])
                    compared += 1
            total += len(rows)
        print('Verified {}: {} frames'.format(name, len(rows)), flush=True)
    source_checks = json.loads((run / 'validation' / 'source_checks.json').read_text())
    assert all(r['size_mtime_unchanged'] for r in source_checks)
    checks = {**method_checks(), 'stages_verified': len(files), 'frames_verified': total,
              'previous_selected_frames_reproduced': compared,
              'all_3549_identities_and_counts_preserved': True,
              'every_raw_histogram_contains_3549_lipids': True,
              'saved_counts_match_archived_labels': True,
              'finite_radii_and_cosines_for_every_lipid': True,
              'original_sources_unchanged_size_mtime': True}
    (run / 'validation' / 'saved_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))



