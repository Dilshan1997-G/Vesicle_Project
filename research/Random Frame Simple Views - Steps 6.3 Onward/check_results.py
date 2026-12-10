import csv
import json
from pathlib import Path
import numpy as np


def check(root):
    rows = list(csv.DictReader((root/'results'/'summary.csv').open()))
    assert len(rows) == 10
    for row in rows:
        with np.load(root/'results'/'snapshots'/f"frame_{int(row['frame']):05d}.npz") as data:
            assert len(np.unique(data['identities'][:, 0])) == 3549
            heads, vectors = data['heads_nm'], data['vectors_nm']
            radius = np.linalg.norm(heads, axis=1)
            cosine = np.sum(heads*vectors, axis=1)/(radius*np.linalg.norm(vectors, axis=1))
            np.testing.assert_allclose(radius, data['radius_nm'], atol=1e-12)
            np.testing.assert_allclose(cosine, data['cosine'], atol=1e-12)
            radial = np.full(3549, -1)
            if np.isfinite(data['threshold_nm']):
                radial = (radius >= data['threshold_nm']).astype(int)
            direction = np.full(3549, -1)
            direction[cosine <= -.2] = 0
            direction[cosine >= .2] = 1
            expected = np.full(3549, 3)
            expected[(radial == 0) & (direction == 0)] = 0
            expected[(radial == 1) & (direction == 1)] = 1
            expected[(radial >= 0) & (direction >= 0) & (radial != direction)] = 2
            np.testing.assert_array_equal(expected, data['groups'])
            for group, key in enumerate(['inner_agreement', 'outer_agreement', 'mismatch', 'weak_or_unavailable']):
                assert (expected == group).sum() == int(row[key])
            assert sum(int(row[k]) for k in ['inner_agreement', 'outer_agreement', 'mismatch', 'weak_or_unavailable']) == 3549
            assert (root/'results'/'images'/f"Frame_{int(row['frame']):05d}.png").is_file()
    result = {'passed': True, 'frames': 10, 'lipids_per_frame': 3549,
              'checks': 'coordinates, radius, cosine, disjoint labels, counts, identities, images'}
    (root/'results'/'validation'/'independent_checks.json').write_text(json.dumps(result, indent=2))
    print(root.name, 'checks passed', flush=True)


if __name__ == '__main__':
    check(Path(__file__).resolve().parent)
