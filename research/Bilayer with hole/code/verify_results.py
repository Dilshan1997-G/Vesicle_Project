"""Check serialized PLY topology, fixed IDs, coordinates and intersections."""
import argparse
import csv
from pathlib import Path

import numpy as np

from main import intersect
from utils.mesh import edge_map, ray_hits, validate


def read_ply(path):
    with path.open(encoding='ascii') as stream:
        for line in stream:
            if line.startswith('element vertex '):
                vertex_count = int(line.split()[-1])
            elif line.startswith('element face '):
                face_count = int(line.split()[-1])
            elif line.strip() == 'end_header':
                break
        v = np.loadtxt(stream, max_rows=vertex_count)
        f = np.loadtxt(stream, dtype=int)
    assert v.shape == (vertex_count, 6) and f.shape == (face_count, 5)
    assert np.isfinite(v).all() and (f[:, 0] == 3).all()
    return v, f[:, 1:4], f[:, 4]


def verify(root):
    with (root/'pilot_qc.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    count = 0
    for row in rows:
        path = root/row['ply']
        v, f, region = read_ply(path)
        original, source, original_region = read_ply(
            path.with_name(path.name.replace('_pore50', '_intact')))
        rim = v[:, 5] == 1
        assert len(v) == 3549 and len(np.unique(v[:, 3])) == 3549
        assert len(f) == 7094 and len(source) == 7090
        assert np.array_equal(v[:, 3:5], original[:, 3:5])
        assert np.bincount(v[:, 4].astype(int)).tolist() == [1430, 2119]
        assert np.bincount(v[rim, 4].astype(int)).tolist() == [25, 25]
        assert (original[:, 5] == 0).all() and np.array_equal(v[~rim], original[~rim])
        kept = ~rim[source].any(axis=1)
        assert np.array_equal(np.sort(source[kept], axis=1), np.sort(f[region != 2], axis=1))
        assert np.array_equal(original_region[kept], region[region != 2])
        assert validate(v[:, :3], f, 1)['euler_characteristic'] == 2
        assert all(sum(sign for _, sign in edge) == 0 for edge in edge_map(f).values())
        axis = np.array([float(row['pore_axis_'+i]) for i in 'xyz'])
        assert len(ray_hits(v[:, :3], f, np.zeros(3), axis)) == 0
        assert len(intersect(v[:, :3], f, np.flatnonzero(region == 2),
                             np.arange(len(f)), shared=True)) == 0
        inherited = intersect(v[:, :3], f, np.flatnonzero(region == 0),
                              np.flatnonzero(region == 1))
        assert len(inherited) == int(row['retained_contact_pairs'])
        assert (len(inherited) == 0) == (row['status'] == 'clean_pilot')
        count += 1
    assert count > 0
    print(f'Passed independent PLY readback checks for {count} intact/pore pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    verify(parser.parse_args().results)
