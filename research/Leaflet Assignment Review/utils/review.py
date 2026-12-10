import numpy as np
from scipy.spatial import cKDTree


def minimum_image(vectors, box):
    fraction = vectors @ np.linalg.inv(box)
    return (fraction - np.rint(fraction)) @ box


def center_heads(heads, box):
    angle = 2 * np.pi * (heads @ np.linalg.inv(box))
    fraction = np.arctan2(np.sin(angle).mean(0), np.cos(angle).mean(0)) / (2 * np.pi)
    center = (fraction % 1) @ box
    for _ in range(30):
        relative = minimum_image(heads - center, box)
        shift = relative.mean(0)
        center += shift
        if np.linalg.norm(shift) < 1e-7:
            break
    return minimum_image(heads - center, box)


def temporal_context(labels, window):
    """Use only original confident labels, separately within each stage.

    Future and past labels make this an offline review, not an online predictor.
    Provisional decisions are never used to support other decisions.
    """
    frames, lipids = labels.shape
    before = np.full_like(labels, -1)
    after = np.full_like(labels, -1)
    before_gap = np.zeros(labels.shape, dtype=np.uint8)
    after_gap = np.zeros(labels.shape, dtype=np.uint8)
    for step in range(1, window + 1):
        if step >= frames:
            break
        valid = (before[step:] < 0) & (labels[:-step] >= 0)
        before[step:][valid] = labels[:-step][valid]
        before_gap[step:][valid] = step
        valid = (after[:-step] < 0) & (labels[step:] >= 0)
        after[:-step][valid] = labels[step:][valid]
        after_gap[:-step][valid] = step
    return before, after, before_gap, after_gap


def neighbor_context(relative, labels, cutoffs=(1.0, 1.2, 1.4)):
    """Local headgroup votes; require agreement over all tested distance cutoffs.

    At each cutoff require at least four of the nearest eight confident heads
    and >=80% agreement. Radius is in nm. Uncertain heads never vote.
    """
    uncertain = np.flatnonzero(labels < 0)
    candidates = np.flatnonzero(labels >= 0)
    suggestions = np.full(len(uncertain), -1, dtype=np.int8)
    by_cutoff = np.full((len(uncertain), len(cutoffs)), -1, dtype=np.int8)
    if len(candidates) < 4 or len(uncertain) == 0:
        return uncertain, suggestions, by_cutoff
    tree = cKDTree(relative[candidates])
    distances, nearest = tree.query(relative[uncertain], k=min(8, len(candidates)))
    votes = labels[candidates][nearest]
    for j, cutoff in enumerate(cutoffs):
        selected = distances <= cutoff
        count = selected.sum(1)
        fraction = (votes * selected).sum(1) / np.maximum(count, 1)
        by_cutoff[(count >= 4) & (fraction <= .2), j] = 0
        by_cutoff[(count >= 4) & (fraction >= .8), j] = 1
    stable = (by_cutoff[:, 0] >= 0) & np.all(by_cutoff == by_cutoff[:, :1], axis=1)
    suggestions[stable] = by_cutoff[stable, 0]
    return uncertain, suggestions, by_cutoff


def decide(before, after, neighbors):
    """Only matching two-sided history plus stable neighbors yields a label."""
    result = np.full(len(neighbors), -1, dtype=np.int8)
    supported = (before >= 0) & (before == after) & (before == neighbors)
    result[supported] = neighbors[supported]
    return result
