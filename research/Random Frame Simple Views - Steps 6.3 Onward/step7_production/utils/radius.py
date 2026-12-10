import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


BIN_WIDTHS = [.10, .15, .20]
SMOOTH_WIDTHS = [.10, .20]


def valley(radius, bin_width, smooth_width):
    """Find two dominant peaks and their actual valley, without radius windows.

    Return a rejected diagnostic when there is no supported separation. The
    distribution and peaks remain saved even when classification is refused.
    """
    start = np.floor(radius.min() / bin_width) * bin_width - 2 * bin_width
    end = np.ceil(radius.max() / bin_width) * bin_width + 2 * bin_width
    edges = np.arange(start, end + .5 * bin_width, bin_width)
    counts, _ = np.histogram(radius, edges)
    x = (edges[1:] + edges[:-1]) / 2
    smooth = gaussian_filter1d(counts.astype(float), smooth_width / bin_width,
                              mode='constant', cval=0)
    peaks, properties = find_peaks(smooth, prominence=.1 * smooth.max(),
                                  distance=max(1, int(np.ceil(1.0 / bin_width))))
    result = {'bin_width_nm': bin_width, 'smooth_width_nm': smooth_width,
              'detected_peaks': len(peaks), 'threshold_nm': np.nan,
              'inner_peak_nm': np.nan, 'outer_peak_nm': np.nan,
              'valley_to_smaller_peak_ratio': np.nan,
              'accepted': False, 'reason': 'fewer_than_two_prominent_peaks',
              'threshold_rule': 'none'}
    if len(peaks) >= 2:
        order = np.argsort(-properties['prominences'])
        chosen = np.sort(peaks[order[:2]])
        left, right = chosen
        trough = left + int(np.argmin(smooth[left:right + 1]))
        threshold = float(x[trough])
        rule = 'smoothed_valley_minimum'
        # A broad raw empty interval has many equally plausible separators.
        # Use its midpoint instead of the first minimum encountered.
        zero = np.flatnonzero(counts[left + 1:right] == 0) + left + 1
        groups = np.split(zero, np.flatnonzero(np.diff(zero) > 1) + 1) if len(zero) else []
        groups = [g for g in groups if len(g) >= 2]
        if groups:
            gap = max(groups, key=len)
            threshold = float((edges[gap[0]] + edges[gap[-1] + 1]) / 2)
            rule = 'midpoint_of_broad_empty_gap'
        denominator = min(smooth[left], smooth[right])
        ratio = float(smooth[trough] / max(denominator, 1e-12))
        fraction = float((radius < threshold).mean())
        # A third comparably prominent peak makes a simple two-shell decision
        # ambiguous, even if a visually attractive pair can be selected.
        extra = len(peaks) > 2 and properties['prominences'][order[2]] >= .5 * properties['prominences'][order[1]]
        reason = ('multiple_competing_peaks' if extra else
                  'shallow_or_overlapping_valley' if ratio > .5 else
                  'very_uneven_partition' if not .1 <= fraction <= .9 else 'clear_valley')
        result.update(threshold_nm=threshold, inner_peak_nm=float(x[left]),
                      outer_peak_nm=float(x[right]),
                      valley_to_smaller_peak_ratio=ratio,
                      accepted=reason == 'clear_valley', reason=reason,
                      threshold_rule=rule)
    return result, {'edges': edges, 'centers': x, 'counts': counts, 'smooth': smooth, 'peaks': peaks}


def analyze_center(heads, directions, center):
    relative = heads - center
    radius = np.linalg.norm(relative, axis=1)
    cosine = np.sum(relative * directions, axis=1) / np.maximum(
        radius * np.linalg.norm(directions, axis=1), 1e-12)
    settings, histograms = [], []
    for width in BIN_WIDTHS:
        for smoothing in SMOOTH_WIDTHS:
            result, histogram = valley(radius, width, smoothing)
            settings.append(result)
            histograms.append(histogram)
    thresholds = np.array([r['threshold_nm'] for r in settings if r['accepted']])
    usable = len(thresholds) >= 4 and np.ptp(thresholds) <= .30 + 1e-8
    threshold = float(np.median(thresholds)) if len(thresholds) else np.nan
    labels = np.full(len(heads), -1, dtype=np.int8)
    radial_labels = np.full(len(heads), -1, dtype=np.int8)
    if usable:
        radial_labels = (radius >= threshold).astype(np.int8)
        # Every accepted bin/smoothing threshold must agree, plus an explicit
        # 0.15-nm uncertainty band and the same 0.2 directional margin as before.
        labels[(radius < thresholds.min() - .15) & (cosine <= -.2)] = 0
        labels[(radius > thresholds.max() + .15) & (cosine >= .2)] = 1
    return {'radius': radius, 'cosine': cosine, 'settings': settings,
            'histograms': histograms, 'labels': labels, 'radial_labels': radial_labels,
            'thresholds': thresholds, 'threshold': threshold, 'usable': bool(usable),
            'valid_settings': len(thresholds),
            'threshold_spread': float(np.ptp(thresholds)) if len(thresholds) else np.nan}
