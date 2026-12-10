"""Export one lipid's complete trajectory to CSV, without loading original MD."""
import argparse
import csv
from pathlib import Path
import h5py
import numpy as np


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True)
    parser.add_argument('--resid', type=int, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run or root/'results'/(root/'results'/'LATEST_RUN.txt').read_text().strip()
    output = args.output or run/args.stage/'tables'/f'export_resid_{args.resid}.csv'
    if output.exists():
        raise FileExistsError('Choose a new --output path to preserve the earlier export.')
    with h5py.File(run/args.stage/'probabilities.h5', 'r') as data:
        found = np.flatnonzero(data['identities'][:, 1] == args.resid)
        if len(found) != 1:
            raise ValueError('Expected exactly one matching lipid resid')
        index = int(found[0])
        keys = ['p_outer_model', 'p_outer_prior_min', 'p_outer_prior_max',
                'window_outer_direction_fraction', 'window_strong_count', 'window_strong_coverage',
                'candidate_label', 'mismatch', 'radius_labels', 'direction_labels']
        columns = {key: data[key][:, index] for key in keys}
        with output.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['frame', 'time_ns', 'resid', 'p_inner_model']+keys)
            for t, (frame, time) in enumerate(zip(data['frame'][:], data['time_ns'][:])):
                writer.writerow([int(frame), float(time), args.resid, float(1-columns['p_outer_model'][t])]
                                +[columns[key][t] for key in keys])
    print(output)
