import numpy as np

from .radius import analyze_center


def process_frame(payload):
    """Same center/histogram/direction calculations as the selected-frame study."""
    heads, directions = payload['heads'], payload['directions']
    centers = [payload['po4_center'], payload['mass_center']]
    results = [analyze_center(heads, directions, center) for center in centers]
    primary = results[0]
    row = {'stage': payload['stage'], 'frame': payload['frame'],
           'time_ps': payload['time_ps'], 'total': len(heads),
           'center_difference_nm': float(np.linalg.norm(centers[0]-centers[1]))}
    settings = []
    for j, (prefix, result) in enumerate(zip(['po4_cog', 'lipid_com'], results)):
        for axis, value in zip('xyz', centers[j] + payload['reference_center']):
            row[prefix + '_center_' + axis + '_nm'] = float(value)
        row[prefix + '_clear_valley'] = result['usable']
        row[prefix + '_valid_settings'] = result['valid_settings']
        row[prefix + '_threshold_nm'] = result['threshold']
        row[prefix + '_threshold_spread_nm'] = result['threshold_spread']
        for name, label in [('inner', 0), ('outer', 1), ('undefined', -1)]:
            row[prefix+'_'+name] = int((result['labels'] == label).sum())
        row[prefix+'_direction_only_inner'] = int((result['cosine'] < 0).sum())
        row[prefix+'_direction_only_outer'] = int((result['cosine'] >= 0).sum())
        if result['usable']:
            reason = 'accepted'
        elif result['valid_settings'] >= 4:
            reason = 'threshold_spread_screen'
        else:
            reason = 'insufficient_clear_histograms'
        row[prefix+'_decision'] = reason
        if result['valid_settings']:
            lo, hi = result['thresholds'].min(), result['thresholds'].max()
            row[prefix+'_radial_labels_sensitive_to_threshold'] = int(((result['radius'] >= lo) & (result['radius'] < hi)).sum())
        else:
            row[prefix+'_radial_labels_sensitive_to_threshold'] = 0
        assert sum(row[prefix+'_'+name] for name in ['inner', 'outer', 'undefined']) == 3549
        settings.extend([{'stage': payload['stage'], 'frame': payload['frame'], 'center': prefix, **config}
                         for config in result['settings']])
    shifts = []
    for axis in range(3):
        for sign in [-1, 1]:
            center = centers[0].copy()
            center[axis] += sign * .1
            shifted = analyze_center(heads, directions, center)
            shifts.append({'stage': payload['stage'], 'frame': payload['frame'],
                           'axis': 'xyz'[axis], 'shift_nm': sign*.1,
                           'clear_valley': shifted['usable'], 'threshold_nm': shifted['threshold'],
                           'inner': int((shifted['labels'] == 0).sum()),
                           'outer': int((shifted['labels'] == 1).sum()),
                           'undefined': int((shifted['labels'] < 0).sum()),
                           'labels_changed': int((shifted['labels'] != primary['labels']).sum())})
    row['max_labels_changed_by_0.1nm_center_shift'] = max(r['labels_changed'] for r in shifts)
    row['labels_differ_between_centers'] = int((results[0]['labels'] != results[1]['labels']).sum())
    n = len(heads)
    arrays = {'frame': np.int32(payload['frame']), 'time_ps': np.float64(payload['time_ps']),
              'centers_nm': np.stack(centers)+payload['reference_center'],
              'radii_nm': np.stack([r['radius'] for r in results]).astype(np.float32),
              'cosines': np.stack([r['cosine'] for r in results]).astype(np.float32),
              'labels': np.stack([r['labels'] for r in results]),
              'hist_counts': np.zeros((2, 6, 512), dtype=np.uint16),
              'hist_smooth': np.zeros((2, 6, 512), dtype=np.float32),
              'hist_start_nm': np.zeros((2, 6), dtype=np.float64),
              'hist_bins': np.zeros((2, 6), dtype=np.uint16),
              'thresholds_nm': np.full((2, 6), np.nan, dtype=np.float64),
              'hist_accepted': np.zeros((2, 6), dtype=np.uint8)}
    for j, result in enumerate(results):
        for k, histogram in enumerate(result['histograms']):
            bins = len(histogram['counts'])
            if bins > 512 or histogram['counts'].sum() != n:
                raise ValueError('Histogram storage size/accounting error.')
            arrays['hist_counts'][j, k, :bins] = histogram['counts']
            arrays['hist_smooth'][j, k, :bins] = histogram['smooth']
            arrays['hist_start_nm'][j, k] = histogram['edges'][0]
            arrays['hist_bins'][j, k] = bins
            arrays['thresholds_nm'][j, k] = result['settings'][k]['threshold_nm']
            arrays['hist_accepted'][j, k] = result['settings'][k]['accepted']
    return row, settings, shifts, arrays
