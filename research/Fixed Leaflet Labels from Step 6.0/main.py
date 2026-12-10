"""Apply fixed Step 6.0 leaflet labels to every verified trajectory frame."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from utils.dataset import STAGES, load_stage, source_record


REFERENCE_STAGE = 'step6.0_minimization'
IDENTITY_COLUMNS = ['residue_index_0based', 'resid', 'po4_atom_index_0based',
                    'c3a_atom_index_0based', 'c3b_atom_index_0based']
FRAME_COLUMNS = ['stage', 'frame', 'time_ps', 'simulation_step', 'total', 'inner', 'outer', 'undecided']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def load_reference(archive):
    path = archive/'assignments'/(REFERENCE_STAGE+'.npz')
    with np.load(path) as data:
        require(data['frame'].tolist() == [0], 'Expected one reference frame with index 0')
        labels = data['labels'][0].astype(np.int8)
        require(labels.shape == (3549,) and set(labels) == {0, 1}, 'Unexpected reference labels')
        require((labels == 0).sum() == 1430 and (labels == 1).sum() == 2119, 'Unexpected reference counts')
        identities = np.array([[int(row[key]) for key in IDENTITY_COLUMNS]
                               for row in read_csv(archive/'identities'/(REFERENCE_STAGE+'.csv'))])
        np.testing.assert_array_equal(data['residue_indices'], identities[:, 0])
        np.testing.assert_array_equal(data['resids'], identities[:, 1])
    require(len(set(identities[:, 1])) == 3549, 'Reference residue IDs must be unique')
    require(labels[identities[:, 1] == 2654].tolist() == [0], 'Reference resid 2654 must be inner')
    return identities, labels


def verify_stage(archive, data_dir, stage, summary, reference_ids):
    current = load_stage(data_dir, stage)
    # Check that the files supplying archived frame counts are still the same files.
    for archived, key in zip(summary['source_files'], ['topology', 'trajectory']):
        source = source_record(current[key])
        require(all(source[field] == archived[field] for field in ['bytes', 'mtime_ns']),
                f'{stage} {key} differs from archived source metadata')
    require(current['identity_sha256'] == summary['identity_sha256'], f'{stage} topology does not match archive')
    np.testing.assert_array_equal(current['identities'], reference_ids, err_msg=f'{stage} reference identity mismatch')
    rows = read_csv(archive/'counts'/(stage+'.csv'))
    frames = np.array([int(row['frame']) for row in rows], dtype=np.int32)
    times = np.array([float(row['time_ps']) for row in rows])
    require(len(rows) == summary['frames_read'], f'{stage} frame count differs from archive')
    require(all(row['stage'] == stage and int(row['total_lipids']) == 3549 for row in rows),
            f'{stage} contains an unexpected frame row')
    np.testing.assert_array_equal(frames, np.arange(len(rows)))
    with np.load(archive/'assignments'/(stage+'.npz')) as data:
        np.testing.assert_array_equal(data['frame'], frames)
        np.testing.assert_array_equal(data['time_ps'], times)
        np.testing.assert_array_equal(data['resids'], reference_ids[:, 1])
        np.testing.assert_array_equal(data['residue_indices'], reference_ids[:, 0])
    return rows, frames, times


def run(args):
    identities, reference = load_reference(args.archive)
    summaries = {row['stage']: row for row in json.loads((args.archive/'stage_summary.json').read_text())}
    verified = {}
    for stage in STAGES:
        verified[stage] = verify_stage(args.archive, args.data_dir, stage, summaries[stage], identities)
        print(f'Verified {stage}: {len(verified[stage][0]):,} frames, 3,549 matching lipid identities', flush=True)

    output = args.output_dir/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True)
    label_names = ['inner', 'outer']
    write_csv(output/'reference_labels.csv', IDENTITY_COLUMNS+['label_code', 'leaflet'],
              [(*identity, int(label), label_names[label]) for identity, label in zip(identities, reference)])
    all_rows, stage_rows = [], []
    for stage, (rows, frames, times) in verified.items():
        folder = output/stage
        folder.mkdir()
        steps = np.array([int(row['simulation_step']) for row in rows], dtype=np.int64)
        counts = [(stage, int(frame), time, int(step), 3549, 1430, 2119, 0)
                  for frame, time, step in zip(frames, times, steps)]
        write_csv(folder/'frame_counts.csv', FRAME_COLUMNS, counts)
        labels = np.broadcast_to(reference, (len(frames), len(reference)))
        path = folder/'fixed_labels.npz'
        np.savez_compressed(path, labels=labels, frame=frames, time_ps=times, simulation_step=steps,
                            resids=identities[:, 1], residue_indices=identities[:, 0], identities=identities)
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['labels'], labels)
            np.testing.assert_array_equal(saved['identities'], identities)
            np.testing.assert_array_equal(saved['frame'], frames)
        all_rows.extend(counts)
        summary = summaries[stage]
        stage_rows.append((stage, len(frames), 1430, 2119, 0, summary['read_status'], summary['read_error']))

    write_csv(output/'all_frame_counts.csv', FRAME_COLUMNS, all_rows)
    write_csv(output/'stage_summary.csv', ['stage', 'frames', 'inner_per_frame', 'outer_per_frame',
              'undecided_per_frame', 'source_read_status', 'source_read_error'], stage_rows)
    (output/'verification.json').write_text(json.dumps({'frames': len(all_rows), 'stages': len(stage_rows),
        'reference_stage': REFERENCE_STAGE, 'reference_frame': 0, 'reference_resid_2654': 'inner',
        'archived_reference_and_inventory': str(args.archive), 'original_md_directory': str(args.data_dir),
        'all_stage_topology_identity_tables_match_reference': True,
        'original_source_metadata_matches_archive': True,
        'saved_per_frame_labels_match_reference': True,
        'frames_with_unreadable_source_data_are_excluded': True}, indent=2), encoding='utf-8')
    (args.output_dir/'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(f'Saved {len(all_rows):,} frames across {len(stage_rows)} stages in {output}', flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=root.parent/'Bilayer details'/'results'/'run_20261105_120938')
    parser.add_argument('--data-dir', type=Path, default=Path(r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)\DLPC_vesicle_100A\gromacs'))
    parser.add_argument('--output-dir', type=Path, default=root/'results')
    run(parser.parse_args())
