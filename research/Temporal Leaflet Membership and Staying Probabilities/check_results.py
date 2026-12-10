"""Known-answer HMM/temporal tests and independent saved-result checks."""
import csv
import itertools
import json
from pathlib import Path
import h5py
import numpy as np

from utils.model import posterior_outer
from utils.temporal import retention, window_evidence, persistent_runs


def synthetic_checks():
    emissions = np.array([[.85, .15], [.1, .9]])
    sequence = np.array([[0], [0], [1], [1]], dtype=int)
    q, prior = .08, .4
    total = 0.
    numerator = np.zeros(4)
    for states in itertools.product([0, 1], repeat=4):
        weight = (prior if states[0] else 1-prior)*emissions[states[0], sequence[0, 0]]
        for t in range(1, 4):
            weight *= (1-q if states[t] == states[t-1] else q)*emissions[states[t], sequence[t, 0]]
        total += weight
        numerator += weight*np.array(states)
    np.testing.assert_allclose(posterior_outer(sequence, emissions, q, prior)[:, 0], numerator/total, atol=2e-6)
    switch = np.r_[np.zeros(30, dtype=int), np.ones(30, dtype=int)][:, None]
    predicted = posterior_outer(switch, emissions, .01, .5)[:, 0]
    assert predicted[5] < .05 and predicted[-5] > .95  # A sustained change is not frozen by prior.
    labels = np.array([[0], [0], [-1], [0], [1], [1]], dtype=np.int8)
    fraction, n, coverage = window_evidence(labels, half_width=1)
    assert n[0, 0] == 2 and n[2, 0] == 2 and fraction[2, 0] == 0
    rows = retention(labels, np.arange(6)*.01, requested_lags=(.02,))
    inner = rows[0]
    assert inner['start_opportunities'] == 3 and inner['endpoint_evaluable'] == 2
    assert inner['endpoint_same'] == 1 and inner['path_evaluable'] == 1 and inner['path_same'] == 0
    assert inner['endpoint_retention'] == .5 and inner['observed_persistence'] == 0
    missing = retention(np.full((5, 2), -1), np.arange(5)*.01, requested_lags=(.01,))[0]
    assert missing['endpoint_retention'] == '' and missing['observed_persistence'] == ''
    events = persistent_runs(np.r_[np.zeros(4), -np.ones(2), np.ones(4)].astype(int)[:, None], np.arange(10), np.arange(10)*.1)
    assert len(events) == 1 and events[0]['unknown_or_short_run_gap_frames'] == 2
    details = []
    retention(labels, np.arange(6)*.01, requested_lags=(.02,), detail_rows=details, resids=np.array([42]))
    assert details[0]['resid'] == 42 and details[0]['endpoint_retention'] == .5
    return {'brute_force_hmm_posterior': True, 'sustained_switch_detected': True,
            'window_boundary_counts': True, 'unknown_windows_censored': True,
            'no_data_is_not_zero_or_one': True, 'persistent_run_gap_preserved': True}


def check_saved(run):
    summaries = list(csv.DictReader((run/'stage_summary.csv').open()))
    for row in summaries:
        folder = run/row['stage']
        frame_rows = list(csv.DictReader((folder/'tables'/'every_frame.csv').open()))
        with h5py.File(folder/'probabilities.h5', 'r') as data:
            assert data['p_outer_model'].shape == (int(row['frames']), 3549)
            assert len(np.unique(data['identities'][:, 0])) == 3549
            totals = [0, 0, 0, 0]
            for start in range(0, len(frame_rows), 100):
                stop = min(start+100, len(frame_rows))
                p = data['p_outer_model'][start:stop]
                lo, hi = data['p_outer_prior_min'][start:stop], data['p_outer_prior_max'][start:stop]
                assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
                assert (lo <= p+1e-7).all() and (hi >= p-1e-7).all()
                radial, direction = data['radius_labels'][start:stop], data['direction_labels'][start:stop]
                expected = (radial >= 0) & (direction >= 0) & (radial != direction)
                np.testing.assert_array_equal(expected, data['mismatch'][start:stop])
                fraction = data['window_outer_direction_fraction'][start:stop]
                valid = (data['window_strong_count'][start:stop] >= 6) & (data['window_strong_coverage'][start:stop] >= .6) & (hi-lo <= .1)
                labels = np.full(p.shape, -1, dtype=np.int8)
                labels[valid & (p <= .05) & (fraction <= .1)] = 0
                labels[valid & (p >= .95) & (fraction >= .9)] = 1
                np.testing.assert_array_equal(labels, data['candidate_label'][start:stop])
                for t in range(stop-start):
                    actual = frame_rows[start+t]
                    counts = [int(expected[t].sum()), int((expected[t] & (labels[t] == 0)).sum()),
                              int((expected[t] & (labels[t] == 1)).sum()), int((expected[t] & (labels[t] < 0)).sum())]
                    for k, value in zip(['mismatch', 'mismatch_candidate_inner', 'mismatch_candidate_outer', 'mismatch_unresolved'], counts):
                        assert int(actual[k]) == value
                    totals = [a+b for a, b in zip(totals, counts)]
            for k, value in zip(['mismatch_observations', 'mismatch_candidate_inner', 'mismatch_candidate_outer', 'mismatch_unresolved'], totals):
                assert int(row[k]) == value
            # Direct independent check of one lipid's observed window counts.
            direction = data['direction_labels'][:, 0]
            for t in np.linspace(0, len(direction)-1, 10).astype(int):
                window = direction[max(0, t-10):t+11]
                n = int((window >= 0).sum())
                assert n == data['window_strong_count'][t, 0]
                if n:
                    assert np.isclose((window == 1).sum()/n, data['window_outer_direction_fraction'][t, 0], atol=1e-7)
        cohort = list(csv.DictReader((folder/'tables'/'mismatch_cohort_staying.csv').open()))
        details = list(csv.DictReader((folder/'tables'/'mismatch_lipid_staying.csv').open()))
        for aggregate in cohort:
            if aggregate['status'] != 'available':
                continue
            selected = [r for r in details if r['evidence'] == aggregate['evidence']
                        and r['leaflet'] == aggregate['leaflet']
                        and float(r['lag_ns']) == float(aggregate['requested_lag_ns'])]
            assert len(selected) == int(aggregate['cohort_lipids'])
            for key in ['start_opportunities', 'endpoint_evaluable', 'endpoint_same', 'path_evaluable', 'path_same']:
                assert sum(int(r[key]) for r in selected) == int(aggregate[key])
        print(row['stage']+' independent saved-result checks passed', flush=True)
    result = {'passed': True, 'stages': len(summaries), 'frames': sum(int(r['frames']) for r in summaries),
              'checks': synthetic_checks()}
    (run/'independent_checks.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root/'results'/(root/'results'/'LATEST_RUN.txt').read_text().strip()
    print(json.dumps(check_saved(run), indent=2))
