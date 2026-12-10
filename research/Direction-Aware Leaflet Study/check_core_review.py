import json
from pathlib import Path

import numpy as np

from check_results import known_bilayer
from review_surface_core import conditional_core
from utils.method import analyze


if __name__ == '__main__':
    checks = []
    for name, deformed, reversed_heads in [('concentric', False, False),
                                          ('deformed', True, False),
                                          ('deformed_reversed_directions', True, True)]:
        heads, direction, expected, corrupted = known_bilayer(deformed, reversed_heads)
        result = analyze(heads, direction, np.eye(3) * 40, True)
        # Match the CSV representation used by the saved-data follow-up.
        configurations = [{k: str(v) for k, v in row.items()} for row in result['rows']]
        labels, graph, votes, agreement, n_valid = conditional_core(result['assignments'], configurations, heads, direction)
        supported = labels >= 0
        precision = float((labels[supported] == expected[supported]).mean())
        coverage = float(supported.mean())
        assert precision >= .99 and coverage >= .85
        assert np.all(agreement[supported] >= .95)
        checks.append({'synthetic_case': name, 'supported_fraction': coverage,
                       'correct_fraction_among_supported': precision,
                       'reversed_directions_left_unresolved': int((labels[corrupted] < 0).sum())})
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    count = 0
    for path in (run / 'surface_core_review').glob('*.npz'):
        with np.load(path) as core, np.load(root / 'inputs' / 'snapshots' / path.name) as source:
            np.testing.assert_array_equal(core['original_labels'], source['baseline_labels'])
            np.testing.assert_array_equal(core['resids'], source['resids'])
            assert len(core['core_candidate_labels']) == len(np.unique(core['residue_indices'])) == 3549
            assert np.isin(core['core_candidate_labels'], [-1, 0, 1]).all()
            count += 1
    summary = {'synthetic_checks': checks, 'saved_snapshots_verified': count,
               'all_original_labels_and_ids_preserved': True,
               'note': 'Implementation checks and synthetic accuracy do not establish real-data accuracy.'}
    (run / 'validation' / 'core_review_checks.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
