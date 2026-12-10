import csv
import json
from pathlib import Path

import numpy as np


def summarize(root):
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))
    rows = []
    for frame in frames:
        key = '{}_{:05d}'.format(frame['stage'], int(frame['frame']))
        with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as sample, \
                np.load(run / 'assignments' / (key + '.npz')) as data:
            selected = int(data['chosen_index'])
            candidate = data['candidate_labels'][selected]
            valid = candidate >= 0
            uncertain = sample['baseline_labels'] < 0
            local_support = (data['local_cosine'] >= .2) & (data['local_nonplanarity'] <= .1)
            row = {
                'stage': frame['stage'], 'frame': int(frame['frame']),
                'stable_graph_accepted': frame['stable_plateau'],
                'display_candidate_cutoff_nm': float(data['cutoff_nm'][selected]),
                'display_candidate_inner': int((candidate == 0).sum()),
                'display_candidate_outer': int((candidate == 1).sum()),
                'display_candidate_unassigned': int((candidate < 0).sum()),
                'candidate_disagrees_radial': int((valid & (candidate != sample['radial_labels'])).sum()),
                'candidate_disagrees_global_direction': int((valid & (candidate != sample['orientation_labels'])).sum()),
                'original_uncertain': int(uncertain.sum()),
                'uncertain_with_candidate_and_local_direction_support': int((uncertain & valid & local_support).sum()),
                'interpretation': 'working diagnostic labels' if frame['stable_plateau'] == 'True' else 'candidate only: failed required plateau width/stability',
            }
            rows.append(row)
    with (run / 'candidate_comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    example = next(r for r in rows if r['stage'] == 'step6.2_equilibration' and r['frame'] == 26)
    text = [
        '# Diagnostic findings', '',
        'The coarse and refined scans are preserved as separate timestamped runs. The latest run uses the parameters in its settings.json. Results concern 22 selected snapshots, not the complete trajectory.', '',
        '## Difficult example: step 6.2, frame 26', '',
        '- Originally uncertain: {} of 3,549 lipids.'.format(example['original_uncertain']),
        '- Displayed graph candidate at {:.2f} nm: {} inner, {} outer, {} outside the two main groups.'.format(
            example['display_candidate_cutoff_nm'], example['display_candidate_inner'], example['display_candidate_outer'], example['display_candidate_unassigned']),
        '- Candidate differs from radial-only labels for {} lipids and global direction-only labels for {}.'.format(
            example['candidate_disagrees_radial'], example['candidate_disagrees_global_direction']),
        '- {} originally uncertain cases have both a candidate graph label and supporting local direction.'.format(
            example['uncertain_with_candidate_and_local_direction_support']),
        '- Accepted under the specified stable-plateau rule: **{}**.'.format(example['stable_graph_accepted']), '',
        'This comparison tests whether the single-radius dividing rule is a major source of disagreement. Agreement among direction and graph evidence supports that interpretation, but does not establish physical ground truth. A narrow cutoff can give a visually plausible split while remaining fragile; failed plateau screens must remain visible.', '',
        '## Recommended next step', '',
        'For snapshots passing the graph screen, inspect the saved 3D disputed patches and direction conflicts, then validate additional nearby snapshots. For failures, investigate distance cutoffs and possible spurious interleaflet graph edges; do not force groups to match the initial counts. Before replacing the whole-trajectory labels, assess local-normal neighborhood sensitivity and use stage-specific physical times for tracking.', '',
        'Do not change lipid coordinates to improve classification. Keep all identities and preserve original uncertainty alongside any proposed label. A later pore will connect the surfaces and requires a separate treatment.', '',
        'candidate_comparison.csv contains these candidate-only comparisons for every selected snapshot; it distinguishes them explicitly from accepted working labels.',
    ]
    (run / 'FINDINGS.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(json.dumps(example, indent=2))


if __name__ == '__main__':
    summarize(Path(__file__).resolve().parent)
