"""Exploratory follow-up: separate surface availability from per-lipid support.

This is post-hoc analysis of already examined snapshots, not a fresh holdout.
It never replaces the original or strict direction-aware labels.
"""
import csv
import json
from pathlib import Path

import numpy as np

from utils.analysis import write_csv
from utils.method import local_direction


def conditional_core(assignments, configurations, heads, directions):
    valid = np.array([r['valid_surface_partition'] == 'True' for r in configurations])
    n_valid = int(valid.sum())
    labels = np.full(len(heads), -1, dtype=np.int8)
    agreement = np.zeros(len(heads))
    votes = np.zeros(len(heads), dtype=int)
    if n_valid < 12:
        return labels, labels.copy(), votes, agreement, n_valid
    matrix = assignments[valid]
    settings = [r for r, keep in zip(configurations, valid) if keep]
    a, b = (matrix == 0).sum(0), (matrix == 1).sum(0)
    votes = a + b
    agreement = np.maximum(a, b) / np.maximum(votes, 1)
    guess = (b > a).astype(np.int8)
    stable = (votes >= .8 * n_valid) & (agreement >= .95)
    for i in np.flatnonzero(stable):
        supporting = [r for j, r in enumerate(settings) if matrix[j, i] == guess[i]]
        cutoffs = np.array([float(r['cutoff_nm']) for r in supporting])
        alignments = {r['alignment_min'] for r in supporting}
        tangencies = {r['tangency_max'] for r in supporting}
        if (len(np.unique(cutoffs)) < 3 or np.ptp(cutoffs) < .2 - 1e-8
                or len(alignments) < 2 or len(tangencies) < 2):
            stable[i] = False
    labels[stable] = guess[stable]
    graph_labels = labels.copy()
    for k in [8, 12, 16]:
        cosine, quality = local_direction(heads, directions, graph_labels, k)
        labels[~((cosine >= .2) & (quality <= .1))] = -1
    return labels, graph_labels, votes, agreement, n_valid


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))
    output = run / 'surface_core_review'
    output.mkdir(exist_ok=True)
    rows = []
    for frame in frames:
        key = '{}_{:05d}'.format(frame['stage'], int(frame['frame']))
        with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as sample, \
                np.load(run / 'assignments' / (key + '_direction_aware.npz')) as data:
            with (run / 'tables' / (key + '_direction_aware_settings.csv')).open() as stream:
                settings = list(csv.DictReader(stream))
            labels, graph, votes, agreement, n_valid = conditional_core(
                data['assignments'], settings, sample['head_nm'], sample['direction_nm'])
            known = labels >= 0
            assert np.all(agreement[known] >= .95)
            assert np.all(votes[known] >= .8 * n_valid)
            assert np.array_equal(labels[known], graph[known])
            assert labels.shape == data['labels'].shape == (3549,)
            np.savez_compressed(output / (key + '.npz'), core_candidate_labels=labels,
                                core_graph_labels=graph, valid_setting_votes=votes,
                                agreement_within_valid_settings=agreement,
                                strict_supported_labels=data['labels'],
                                original_labels=sample['baseline_labels'],
                                resids=sample['resids'], residue_indices=sample['residue_indices'])
            rows.append({'stage': frame['stage'], 'frame': int(frame['frame']),
                         'original_split': frame['split'],
                         'valid_settings_of_81': n_valid,
                         'strict_unresolved': int((data['labels'] < 0).sum()),
                         'core_candidate_inner': int((labels == 0).sum()),
                         'core_candidate_outer': int((labels == 1).sum()),
                         'core_candidate_unresolved': int((labels < 0).sum()),
                         'original_uncertain_with_core_candidate': int(((sample['baseline_labels'] < 0) & known).sum()),
                         'status': 'exploratory candidate, not independently validated'})
    write_csv(output / 'core_summary.csv', rows)
    from utils.samples import BLOCKS
    for name, center in BLOCKS:
        time_rows = []
        for f in range(center - 2, center + 3):
            key = '{}_{:05d}'.format(name, f)
            with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as sample, np.load(output / (key + '.npz')) as core:
                for i in range(3549):
                    time_rows.append({'stage': name, 'frame': f, 'time_ps': float(sample['time_ps']),
                                      'resid': int(sample['resids'][i]),
                                      'original_label': int(sample['baseline_labels'][i]),
                                      'strict_label': int(core['strict_supported_labels'][i]),
                                      'exploratory_core_candidate_label': int(core['core_candidate_labels'][i])})
        write_csv(output / '{}_{:05d}_time_block.csv'.format(name, center), time_rows)
    key = 'step6.2_equilibration_00026'
    with np.load(root / 'inputs' / 'snapshots' / (key + '.npz')) as source, np.load(output / (key + '.npz')) as core, np.load(run / 'assignments' / (key + '_distance_only.npz')) as control:
        from visualization import plot_frame
        sample = {k: source[k].copy() for k in source.files}
        plot_frame(sample, sample['baseline_labels'], control['labels'], core['core_candidate_labels'],
                   output / 'frame26_core_comparison.png', aware_title='Exploratory surface-core candidates')
    example = next(r for r in rows if r['stage'] == 'step6.2_equilibration' and r['frame'] == 26)
    text = ['# Exploratory surface-core review', '',
            'This additional analysis separates two questions: how many graph settings produce usable surfaces, and how stable each lipid is within those usable settings. The first strict run remains unchanged.', '',
            'The rules were selected after examining the first run. All 42 snapshots have therefore already been inspected; the previous heldout_same_trajectory split is only a historical tag here. **This is not independent validation or evidence of real-data accuracy.**', '',
            'A candidate requires >=12 usable configurations, assignments in >=80% of those, >=95% label agreement, >=3 supporting distance values spanning >=0.2 nm, and support across multiple alignment and tangency thresholds. Direction must agree at all local-normal neighborhood sizes (8,12,16). Invalid partitions never vote. Every lipid remains saved.', '',
            'Frame 26: **{} inner candidates, {} outer candidates, {} unresolved**, using {} usable settings out of 81. The strict rule leaves {} unresolved.'.format(
                example['core_candidate_inner'], example['core_candidate_outer'], example['core_candidate_unresolved'], example['valid_settings_of_81'], example['strict_unresolved']), '',
            'These labels identify a candidate stable core for expert/visual review. They do not replace the strict assignments. A method can be consistent across several correlated parameter settings and still be wrong. Independent real-data reference labels and further untouched snapshots are needed before adoption.', '',
            'core_summary.csv and per-frame NPZs preserve both results. No original labels, coordinates or time-block results are changed. Frames with too few usable configurations remain unresolved.']
    (output / 'REPORT.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(json.dumps(example, indent=2))
