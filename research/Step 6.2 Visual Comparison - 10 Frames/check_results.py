"""Independently check saved coordinates, classifications and summary counts."""
import csv
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    run = root/'results'/(root/'results'/'LATEST_RUN.txt').read_text().strip()
    with (run/'summary.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    for row in rows:
        frame = int(row['frame'])
        with np.load(run/'snapshots'/f'frame_{frame:05d}.npz') as data:
            heads, vectors = data['heads_nm'], data['direction_nm']
            assert len(heads) == len(np.unique(data['residue_indices'])) == 3549
            radius = np.linalg.norm(heads, axis=1)
            cosine = np.sum(heads*vectors, axis=1)/(radius*np.linalg.norm(vectors, axis=1))
            np.testing.assert_allclose(radius, data['radius_nm'], atol=1e-12)
            np.testing.assert_allclose(cosine, data['cosine'], atol=1e-12)
            direction = np.full(3549, -1, dtype=int)
            direction[cosine <= -.2] = 0
            direction[cosine >= .2] = 1
            radial = (radius >= float(data['threshold_nm'])).astype(int)
            mismatch = (direction >= 0) & (radial != direction)
            np.testing.assert_array_equal(direction, data['direction_labels'])
            np.testing.assert_array_equal(radial, data['radius_labels'])
            np.testing.assert_array_equal(mismatch, data['mismatch'])
            np.testing.assert_array_equal(direction < 0, data['weak_direction'])
            for key, actual in {'radius_inner': (radial == 0).sum(),
                                'radius_outer': (radial == 1).sum(),
                                'direction_inner': (direction == 0).sum(),
                                'direction_outer': (direction == 1).sum(),
                                'weak_direction': (direction < 0).sum(),
                                'mismatch': mismatch.sum()}.items():
                assert int(row[key]) == actual, (frame, key)
            assert int(row['original_combined_inner']) == 0
            assert int(row['original_combined_outer']) == 0
            assert int(row['original_combined_undefined']) == 3549
        assert (run/'images'/f'Step6_2_Frame_{frame:05d}.png').is_file()
    result = {'passed': True, 'frames': len(rows), 'lipids_per_frame': 3549,
              'checks': 'coordinates, directions, labels, mismatches, counts, preserved prior labels, images'}
    (run/'validation'/'independent_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
