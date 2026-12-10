import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from visualization import plot_arrays


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Plot any archived radius distribution')
    parser.add_argument('--stage', required=True)
    parser.add_argument('--frame', required=True, type=int)
    parser.add_argument('--run-dir', default=None)
    parser.add_argument('--csv', action='store_true', help='Also export every lipid radius/cosine/label.')
    args = parser.parse_args()
    run = Path(args.run_dir) if args.run_dir else root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'counts' / (args.stage+'.csv')).open(encoding='utf-8') as stream:
        row = next((r for r in csv.DictReader(stream) if int(r['frame']) == args.frame), None)
    if row is None:
        raise ValueError('Frame is outside the archived selection.')
    with h5py.File(run / 'stages' / (args.stage+'.h5'), 'r') as archive:
        index = int(np.flatnonzero(archive['frame'][:] == args.frame)[0])
        arrays = {key: archive[key][index] for key in archive if key != 'identities'}
        identities = archive['identities'][:]
    target = run / 'figures' / '{}_{:05d}.png'.format(args.stage, args.frame)
    plot_arrays(arrays, row, target)
    print(target)
    if args.csv:
        path = run / 'counts' / '{}_{:05d}_lipids.csv'.format(args.stage, args.frame)
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['residue_index_0based', 'resid', 'po4_radius_nm', 'com_radius_nm',
                             'po4_cosine', 'com_cosine', 'po4_label', 'com_label'])
            for i in range(len(identities)):
                writer.writerow([*identities[i, :2], *arrays['radii_nm'][:, i],
                                 *arrays['cosines'][:, i], *arrays['labels'][:, i]])
        print(path)
