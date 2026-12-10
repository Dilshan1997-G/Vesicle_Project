import json
from pathlib import Path

import numpy as np

from .dataset import load_stage, open_trajectory, source_record
from .baseline import classify, minimum_image


SAMPLES = {
    'step6.0_minimization': [0],
    'step6.1_minimization': [0],
    'step6.2_equilibration': [0, 10, 26, 50, 100],
    'step6.3_equilibration': [0, 50, 100],
    'step6.4_equilibration': [0, 50, 100],
    'step6.5_equilibration': [50],
    'step6.6_equilibration': [0, 100],
    'step7_production': [0, 100, 4458],
    'step7_production_longrun': [5000],
    'step7_production_longrun_again': [5000],
    'step7_production_longrun_3rd': [5000],
}


def ensure_snapshots(args):
    """Read original MD once; bundle only the selected head/tail coordinates."""
    folder = Path(args.snapshot_dir)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, frames in SAMPLES.items():
        missing = [f for f in frames if not (folder / '{}_{:05d}.npz'.format(name, f)).exists()]
        if not missing:
            continue
        print('Extracting ' + name, flush=True)
        stage = load_stage(args.data_dir, name)
        before = [source_record(stage[k]) for k in ['topology', 'trajectory']]
        with np.load(Path(args.baseline_dir) / 'assignments' / (name + '.npz')) as archive:
            baseline_labels = archive['labels']
            np.testing.assert_array_equal(archive['resids'], stage['identities'][:, 1])
            with open_trajectory(stage['trajectory']) as reader:
                assert reader.n_atoms == stage['n_atoms']
                for f in range(max(missing) + 1):
                    frame = reader.read()
                    if f not in missing:
                        continue
                    result = classify(frame.x, frame.box, stage['indices'])
                    np.testing.assert_array_equal(result['labels'], baseline_labels[f])
                    heads = frame.x[stage['indices'][:, 0]].astype(float)
                    tails_a = minimum_image(frame.x[stage['indices'][:, 1]] - heads, frame.box)
                    tails_b = minimum_image(frame.x[stage['indices'][:, 2]] - heads, frame.box)
                    direction = -(tails_a + tails_b) / 2
                    path = folder / '{}_{:05d}.npz'.format(name, f)
                    np.savez_compressed(path, head_nm=result['relative'],
                                        tail_nm=result['relative'] - direction,
                                        direction_nm=direction, box_nm=frame.box,
                                        radius_nm=result['radius'], cosine=result['cosine'],
                                        baseline_labels=result['labels'],
                                        radial_labels=result['radial_label'],
                                        orientation_labels=result['orientation_label'],
                                        resids=stage['identities'][:, 1],
                                        residue_indices=stage['identities'][:, 0],
                                        stage=name, frame=f, time_ps=frame.time,
                                        radial_threshold_nm=result['threshold'])
        assert before == [source_record(stage[k]) for k in ['topology', 'trajectory']]
        manifest.append({'stage': name, 'frames_extracted': missing,
                         'source_files': before, 'size_mtime_unchanged_after_read': True,
                         'baseline_labels_exactly_reproduced': True})
    if manifest:
        (folder.parent / 'extraction_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return [folder / '{}_{:05d}.npz'.format(name, f)
            for name, frames in SAMPLES.items() for f in frames]
