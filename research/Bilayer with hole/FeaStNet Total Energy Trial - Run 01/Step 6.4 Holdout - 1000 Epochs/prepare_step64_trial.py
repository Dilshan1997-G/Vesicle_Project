"""Build the earlier-stage training split from verified total-energy inputs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np


def main(source, target):
    with (source / 'frame_energy_and_splits.csv').open(newline='', encoding='utf-8') as stream:
        original = list(csv.DictReader(stream))
    rows = []
    for row in original:
        stage = row['stage']
        frame = int(row['frame'])
        if stage == 'step6.2_equilibration':
            split = 'train'
        elif stage == 'step6.3_equilibration':
            if 1 <= frame <= 77:
                split = 'train'
            elif 81 <= frame <= 99:
                split = 'validation'
            else:
                split = 'excluded_gap'
        elif stage == 'step6.4_equilibration':
            split = 'test'
        else:
            continue
        rows.append({**row, 'row': len(rows), 'split': split, 'source_row': int(row['row'])})
    counts = Counter(row['split'] for row in rows)
    assert counts == {'train': 148, 'validation': 19, 'test': 101, 'excluded_gap': 5}
    assert [int(r['frame']) for r in rows if r['split'] == 'test'] == list(range(101))
    assert [int(r['frame']) for r in rows if r['stage'] == 'step6.2_equilibration'] == list(range(30,101))
    indices = [r['source_row'] for r in rows]
    with np.load(source/'trial_meshes.npz', allow_pickle=False) as archive:
        selected = {key: archive[key][indices] for key in ('pos','faces','region','rim')}
        selected.update({key: archive[key] for key in ('resid','side')})
    target.mkdir(exist_ok=False)
    np.savez_compressed(target/'trial_meshes.npz', **selected)
    with (target/'frame_energy_and_splits.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (source/'stage_boundary_check.csv').open(newline='',encoding='utf-8') as stream:
        boundary = list(csv.DictReader(stream))[:2]
    assert [r['stage'] for r in boundary] == ['step6.3_equilibration','step6.4_equilibration']
    assert all(float(r['max_difference_nm']) == 0 for r in boundary)
    boundary[1]['split'] = 'test'
    for row in boundary:
        row['excluded_duplicate'] = ('Step 6.3 frame 0' if row['stage'] == 'step6.3_equilibration'
                                      else 'Step 6.3 frame 100')
    with (target/'stage_boundary_check.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=boundary[0])
        writer.writeheader()
        writer.writerows(boundary)
    provenance = json.loads((source/'provenance.json').read_text())
    provenance.update(
        split='Train on Step 6.2 frames 30–100 and Step 6.3 frames 1–77. Validate on Step 6.3 frames 81–99. Test on all Step 6.4 frames 0–100. Exclude Step 6.3 frames 0, 78–80 and 100.',
        source_trial_inputs=str(source.resolve()), split_counts=dict(counts),
        source_manifest_sha256=hashlib.sha256((source/'frame_energy_and_splits.csv').read_bytes()).hexdigest(),
    )
    (target/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(dict(counts),flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
