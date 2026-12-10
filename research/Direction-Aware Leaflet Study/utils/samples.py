import json
from pathlib import Path

import numpy as np

from .baseline import classify, minimum_image
from .dataset import load_stage, open_trajectory, source_record


DEVELOPMENT = {
    'step6.0_minimization': [0], 'step6.1_minimization': [0],
    'step6.2_equilibration': [0, 10, 26, 50, 100],
    'step6.3_equilibration': [0, 50, 100], 'step6.4_equilibration': [0, 50, 100],
    'step6.5_equilibration': [50], 'step6.6_equilibration': [0, 100],
    'step7_production': [0, 100, 4458],
    'step7_production_longrun': [5000], 'step7_production_longrun_again': [5000],
    'step7_production_longrun_3rd': [5000],
}
HELDOUT = {'step6.2_equilibration': [35, 75], 'step6.3_equilibration': [25, 75],
           'step6.4_equilibration': [25, 75], 'step6.6_equilibration': [50],
           'step7_production': [2500]}
BLOCKS = [('step6.2_equilibration', 26), ('step6.3_equilibration', 50), ('step7_production', 100)]


def targets():
    selected = {(name, f): 'development' for name, frames in DEVELOPMENT.items() for f in frames}
    selected.update({(name, f): 'heldout_same_trajectory' for name, frames in HELDOUT.items() for f in frames})
    for name, center in BLOCKS:
        for f in range(center - 2, center + 3):
            selected.setdefault((name, f), 'temporal_probe')
    return selected


def snapshots(args):
    folder = Path(args.snapshot_dir)
    folder.mkdir(parents=True, exist_ok=True)
    selected = targets()
    missing = {}
    for name, f in selected:
        if not (folder / '{}_{:05d}.npz'.format(name, f)).exists():
            missing.setdefault(name, []).append(f)
    manifest = []
    for name, frames in missing.items():
        stage = load_stage(args.data_dir, name)
        before = [source_record(stage[k]) for k in ['topology', 'trajectory']]
        with np.load(Path(args.baseline_dir) / 'assignments' / (name + '.npz')) as old:
            original = old['labels']
            with open_trajectory(stage['trajectory']) as reader:
                for f in range(max(frames) + 1):
                    frame = reader.read()
                    if f not in frames:
                        continue
                    result = classify(frame.x, frame.box, stage['indices'])
                    np.testing.assert_array_equal(result['labels'], original[f])
                    heads = frame.x[stage['indices'][:, 0]].astype(float)
                    a = minimum_image(frame.x[stage['indices'][:, 1]] - heads, frame.box)
                    b = minimum_image(frame.x[stage['indices'][:, 2]] - heads, frame.box)
                    direction = -(a + b) / 2
                    np.savez_compressed(folder / '{}_{:05d}.npz'.format(name, f),
                                        head_nm=result['relative'], tail_nm=result['relative'] - direction,
                                        direction_nm=direction, box_nm=frame.box, radius_nm=result['radius'],
                                        cosine=result['cosine'], baseline_labels=result['labels'],
                                        radial_labels=result['radial_label'], orientation_labels=result['orientation_label'],
                                        resids=stage['identities'][:, 1], residue_indices=stage['identities'][:, 0],
                                        stage=name, frame=f, time_ps=frame.time,
                                        radial_threshold_nm=result['threshold'])
        assert before == [source_record(stage[k]) for k in ['topology', 'trajectory']]
        manifest.append({'stage': name, 'new_frames': frames, 'source_files': before,
                         'source_size_mtime_unchanged': True, 'baseline_labels_reproduced': True})
    if manifest:
        (folder.parent / 'additional_extraction_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return [(folder / '{}_{:05d}.npz'.format(name, f), split)
            for (name, f), split in sorted(selected.items())]
