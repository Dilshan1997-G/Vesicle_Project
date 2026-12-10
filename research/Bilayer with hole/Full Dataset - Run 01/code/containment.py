"""Screen whether each inner leaflet can fit inside its outer PO4 hull."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import ConvexHull


TOLERANCE_NM = 1e-5


def screen(stage, start, stop):
    with (h5py.File(stage/'inner.h5') as inner,
          h5py.File(stage/'outer.h5') as outer):
        x, y = inner['vertices_nm'][start:stop], outer['vertices_nm'][start:stop]
        frames = inner['frame'][start:stop]
        assert np.array_equal(frames, outer['frame'][start:stop])
        ids = inner['resids'][:]
        rows = []
        for frame, a, b in zip(frames, x, y):
            planes = ConvexHull(b).equations
            distances = (a @ planes[:, :3].T + planes[:, 3]).max(axis=1)
            rows.append(dict(stage=stage.name, frame=int(frame),
                             outer_hull_protruding_inner_vertices=int((distances > TOLERANCE_NM).sum()),
                             max_signed_hull_plane_distance_nm=round(float(distances.max()), 8),
                             most_protruding_inner_resid=int(ids[distances.argmax()])))
    return rows


def run(archive, output, workers):
    jobs = []
    for stage in sorted(archive.iterdir()):
        if not (stage/'outer.h5').is_file():
            continue
        with h5py.File(stage/'outer.h5') as h:
            n = len(h['frame'])
        jobs.extend((stage, start, min(start+128, n)) for start in range(0, n, 128))
    with ProcessPoolExecutor(max_workers=workers) as pool, output.open('w', newline='') as stream:
        pending = [pool.submit(screen, *job) for job in jobs]
        writer, count = None, 0
        for result in pending:
            rows = result.result()
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            if count % 1024 < len(rows):
                print('Hull screen:', count, flush=True)
        print('Hull screen complete:', count, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    run(args.archive, args.output, args.workers)
