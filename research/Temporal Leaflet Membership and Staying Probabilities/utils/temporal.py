"""Small explicit functions for observed labels and temporal evidence."""
import numpy as np


PRIORITY = [2, 0, 4, 3, 1, 5]  # Same .15/.10 first as the visual comparisons.


def observations(radius, cosine, thresholds):
    threshold = np.full(len(radius), np.nan)
    for column in PRIORITY:
        take = ~np.isfinite(threshold) & np.isfinite(thresholds[:, column])
        threshold[take] = thresholds[take, column]
    radial = np.full(radius.shape, -1, dtype=np.int8)
    valid = np.isfinite(threshold)
    radial[valid] = (radius[valid] >= threshold[valid, None]).astype(np.int8)
    direction = np.full(radius.shape, -1, dtype=np.int8)
    direction[cosine <= -.2] = 0
    direction[cosine >= .2] = 1
    mismatch = (radial >= 0) & (direction >= 0) & (radial != direction)
    # Joint categorical emission handles correlation between radius/direction.
    # 0 inner, 1 outer, 2 unavailable for either component; nine symbols.
    symbols = (np.where(radial < 0, 2, radial)*3 + np.where(direction < 0, 2, direction)).astype(np.uint8)
    return threshold, radial, direction, mismatch, symbols


def window_evidence(direction, half_width=10):
    n = len(direction)
    start = np.maximum(0, np.arange(n)-half_width)
    end = np.minimum(n, np.arange(n)+half_width+1)
    counts = []
    for state in [0, 1]:
        cumulative = np.vstack([np.zeros((1, direction.shape[1]), dtype=np.int32),
                                np.cumsum(direction == state, axis=0, dtype=np.int32)])
        counts.append(cumulative[end]-cumulative[start])
    valid = counts[0]+counts[1]
    fraction = np.full(direction.shape, np.nan, dtype=np.float32)
    np.divide(counts[1], valid, out=fraction, where=valid > 0)
    coverage = valid/(end-start)[:, None]
    return fraction, valid.astype(np.uint8), coverage.astype(np.float32)


def retention(labels, times_ns, requested_lags=(.01, .1, 1., 10.), detail_rows=None, resids=None):
    """Endpoint retention and uninterrupted *observed label* persistence.

    Unknown labels are not crossings. For persistence they censor that window.
    No independence-based confidence intervals are attached to overlapping windows.
    """
    dt = float(np.median(np.diff(times_ns)))
    rows = []
    for requested in requested_lags:
        lag = int(round(requested/dt))
        supported = lag >= 1 and lag < len(labels) and np.isclose(lag*dt, requested, rtol=0, atol=max(1e-8, .001*dt))
        for state in [0, 1]:
            row = {'leaflet': 'inner' if state == 0 else 'outer', 'requested_lag_ns': requested,
                   'lag_frames': lag, 'actual_lag_ns': lag*dt if supported else '',
                   'status': 'available' if supported else 'unavailable_at_this_sampling_or_duration'}
            keys = ['start_opportunities', 'endpoint_evaluable', 'endpoint_same', 'endpoint_retention',
                    'endpoint_coverage', 'path_evaluable', 'path_same', 'observed_persistence', 'path_coverage']
            if not supported:
                row.update({key: '' for key in keys})
                rows.append(row)
                continue
            start_state = labels[:-lag] == state
            opportunities = int(start_state.sum())
            end = labels[lag:]
            endpoint_valid = start_state & (end >= 0)
            endpoint_n = int(endpoint_valid.sum())
            endpoint_same = int((endpoint_valid & (end == state)).sum())
            unknown = np.vstack([np.zeros((1, labels.shape[1]), dtype=np.int32),
                                  np.cumsum(labels < 0, axis=0, dtype=np.int32)])
            other = np.vstack([np.zeros((1, labels.shape[1]), dtype=np.int32),
                                np.cumsum(labels == 1-state, axis=0, dtype=np.int32)])
            unknown_window = unknown[lag+1:]-unknown[:-lag-1]
            other_window = other[lag+1:]-other[:-lag-1]
            path_valid = start_state & (unknown_window == 0)
            path_n = int(path_valid.sum())
            path_same = int((path_valid & (other_window == 0)).sum())
            if detail_rows is not None:
                opportunities_i = start_state.sum(axis=0)
                endpoint_n_i = endpoint_valid.sum(axis=0)
                endpoint_same_i = (endpoint_valid & (end == state)).sum(axis=0)
                path_n_i = path_valid.sum(axis=0)
                path_same_i = (path_valid & (other_window == 0)).sum(axis=0)
                for i in range(labels.shape[1]):
                    detail_rows.append({'resid': int(resids[i]), 'leaflet': 'inner' if state == 0 else 'outer',
                        'lag_ns': requested, 'start_opportunities': int(opportunities_i[i]),
                        'endpoint_evaluable': int(endpoint_n_i[i]), 'endpoint_same': int(endpoint_same_i[i]),
                        'endpoint_retention': float(endpoint_same_i[i]/endpoint_n_i[i]) if endpoint_n_i[i] else '',
                        'endpoint_coverage': float(endpoint_n_i[i]/opportunities_i[i]) if opportunities_i[i] else '',
                        'path_evaluable': int(path_n_i[i]), 'path_same': int(path_same_i[i]),
                        'observed_persistence': float(path_same_i[i]/path_n_i[i]) if path_n_i[i] else '',
                        'path_coverage': float(path_n_i[i]/opportunities_i[i]) if opportunities_i[i] else ''})
            row.update(start_opportunities=opportunities, endpoint_evaluable=endpoint_n,
                       endpoint_same=endpoint_same, endpoint_retention=endpoint_same/endpoint_n if endpoint_n else '',
                       endpoint_coverage=endpoint_n/opportunities if opportunities else '',
                       path_evaluable=path_n, path_same=path_same,
                       observed_persistence=path_same/path_n if path_n else '',
                       path_coverage=path_n/opportunities if opportunities else '')
            rows.append(row)
    return rows


def persistent_runs(labels, frames, times, minimum_frames=3):
    """Report supported label-run changes; these are NOT confirmed flip-flops."""
    events = []
    for lipid in range(labels.shape[1]):
        state = labels[:, lipid]
        boundaries = np.r_[0, np.flatnonzero(np.diff(state) != 0)+1, len(state)]
        previous = None
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if state[start] < 0 or end-start < minimum_frames:
                continue
            current = (int(state[start]), int(start), int(end))
            if previous is not None and current[0] != previous[0]:
                events.append({'lipid_index': lipid, 'from_label': previous[0], 'to_label': current[0],
                               'last_old_frame': int(frames[previous[2]-1]), 'first_new_frame': int(frames[start]),
                               'new_run_frames': int(end-start), 'new_run_duration_ns': float(times[end-1]-times[start]),
                               'unknown_or_short_run_gap_frames': int(start-previous[2]),
                               'interpretation': 'label-change candidate; not a confirmed physical crossing'})
            previous = current
    return events
