"""Verify archived meshes and cross-check contacts against segment tests."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from utils.dataset import load_stage, open_trajectory
from utils.geometry import minimum_image
from utils.mesh import FACE_FLAGS, triangle_contacts
from utils.review import read_rows


def segment_hits(a, b, triangle):
    """Independent segment/triangle test using line-plane and barycentric coordinates."""
    e = triangle[:, 1]-triangle[:, 0]
    f = triangle[:, 2]-triangle[:, 0]
    normal = np.cross(e, f)
    direction = b-a
    dot = lambda p, q: np.sum(p*q, axis=1)
    divisor = dot(direction, normal)
    t = np.full(len(a), np.inf)
    np.divide(dot(triangle[:, 0]-a, normal), divisor, out=t, where=np.abs(divisor) > 1e-12)
    good = (t >= -1e-10) & (t <= 1+1e-10)
    ids = np.flatnonzero(good)
    p = a[ids]+t[ids, None]*direction[ids]-triangle[ids, 0]
    e, f = e[ids], f[ids]
    ee, ef, ff = dot(e, e), dot(e, f), dot(f, f)
    ep, fp = dot(e, p), dot(f, p)
    denominator = ee*ff-ef**2
    u = (ff*ep-ef*fp)/denominator
    v = (ee*fp-ef*ep)/denominator
    good[ids] = (u >= -1e-10) & (v >= -1e-10) & (u+v <= 1+1e-10)
    return good


def independent_contacts(inner, outer):
    """Use direct AABB comparisons and all six edge/triangle tests."""
    inner_min, inner_max = inner.min(axis=1), inner.max(axis=1)
    outer_min, outer_max = outer.min(axis=1), outer.max(axis=1)
    pairs = []
    for start in range(0, len(inner), 96):
        end = start+96
        keep = ((inner_min[start:end, None] <= outer_max[None]+1e-7) &
                (outer_min[None] <= inner_max[start:end, None]+1e-7)).all(axis=2)
        i, j = np.where(keep)
        i += start
        a, b = inner[i], outer[j]
        hit = np.zeros(len(i), dtype=bool)
        for k in range(3):
            hit |= segment_hits(a[:, k], a[:, (k+1)%3], b)
            hit |= segment_hits(b[:, k], b[:, (k+1)%3], a)
        pairs.append(np.column_stack([i[hit], j[hit]]))
    return np.concatenate(pairs)


def check_contact_math():
    first = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    through = np.array([[.5, .5, -1.], [.5, .5, 1.], [1., 1., 1.]])
    coplanar_overlap = first+[.2, .2, 0.]
    coplanar_apart = first+[1.4, 1.4, 0.]
    coplanar_touch = first+[2., 0., 0.]
    parallel = first+[0., 0., .2]
    others = np.stack([through, coplanar_overlap, coplanar_apart, coplanar_touch, parallel])
    np.testing.assert_array_equal(triangle_contacts(np.broadcast_to(first, others.shape), others),
                                  [True, True, False, True, False])


def verify(run):
    check_contact_math()
    summaries = read_rows(run/'stage_summary.csv')
    settings = json.loads((run/'settings.json').read_text())
    reports = []
    for stage in dict.fromkeys(row['stage'] for row in summaries):
        folder = run/stage
        rows = read_rows(folder/'frame_qc.csv')
        layer_rows = [[r for r in rows if r['layer'] == layer] for layer in ['inner', 'outer']]
        n = len(layer_rows[0])
        info = load_stage(settings['data_dir'], stage)
        with h5py.File(folder/'inner.h5', 'r') as inner, h5py.File(folder/'outer.h5', 'r') as outer:
            for archive, count, qc in zip([inner, outer], [1430, 2119], layer_rows):
                assert archive['vertices_nm'].shape == (n, count, 3)
                assert archive['faces'].shape == (n, 2*count-4, 3)
                assert len(np.unique(archive['resids'][:])) == count
                np.testing.assert_array_equal(archive['frame'][:], [int(r['frame']) for r in qc])
                for start in range(0, n, 128):
                    stop = min(start+128, n)
                    xyz, faces, flags = (archive[k][start:stop] for k in ['vertices_nm', 'faces', 'face_flags'])
                    assert np.isfinite(xyz).all() and faces.max() < count
                    assert np.all(faces != faces[:, :, [1, 2, 0]])
                    assert np.all(flags < 32)
                    for name, bit in FACE_FLAGS.items():
                        np.testing.assert_array_equal(np.count_nonzero(flags & bit, axis=1),
                                                      [int(r[name+'_faces']) for r in qc[start:stop]])
            np.testing.assert_array_equal(inner['center_nm'][:], outer['center_nm'][:])
            np.testing.assert_array_equal(inner['box_nm'][:], outer['box_nm'][:])
            assert len(np.union1d(inner['resids'][:], outer['resids'][:])) == 3549
            # Check that exported coordinates recover original positions modulo the box.
            with open_trajectory(info['trajectory']) as trajectory:
                for i in sorted({0, n-1}):
                    trajectory.seek(int(inner['frame'][i]))
                    source = trajectory.read()
                    for archive in [inner, outer]:
                        original = source.x[archive['po4_atom_indices'][:]]
                        reconstructed = archive['vertices_nm'][i]+archive['center_nm'][i]
                        error = minimum_image(reconstructed-original, source.box.astype(float))
                        assert np.max(np.abs(error)) < 3e-6
            # Validate the first and worst contact frame with an independent method.
            most = max(range(n), key=lambda i: int(layer_rows[0][i]['interlayer_contact_pairs']))
            checked = []
            for i in sorted({0, most}):
                a, b = [archive['vertices_nm'][i][archive['faces'][i]].astype(float) for archive in [inner, outer]]
                pairs = independent_contacts(a, b)
                assert len(pairs) == int(layer_rows[0][i]['interlayer_contact_pairs']), (stage, i, len(pairs))
                for layer, archive in enumerate([inner, outer]):
                    np.testing.assert_array_equal(np.unique(pairs[:, layer]), np.flatnonzero(archive['face_flags'][i] & 16))
                checked.append(int(inner['frame'][i]))
        reports.append({'stage': stage, 'frames': n, 'independent_contact_check_frames': checked,
                        'coordinate_check': 'first and last frame against original PO4 positions modulo PBC',
                        'all_archived_shapes_and_face_flags_checked': True})
        print(f'Verified {stage}: {n:,} mesh pairs, contact frames {checked}', flush=True)
    result = {'frames': sum(row['frames'] for row in reports), 'stages': reports,
              'known_contact_cases_passed': True, 'passed': True}
    (run/'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    verify(args.run or root/'results'/(root/'results'/'LATEST_RUN.txt').read_text().strip())
