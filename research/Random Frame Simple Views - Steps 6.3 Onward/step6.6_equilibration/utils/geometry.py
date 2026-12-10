import numpy as np
from scipy.spatial import cKDTree


def minimum_image(vectors, box):
    """Map displacements to the nearest periodic image, using box vectors."""
    fractional = vectors @ np.linalg.inv(box)
    return (fractional - np.rint(fractional)) @ box


def center_heads(heads, box):
    """Unwrap the vesicle around a periodic circular-mean starting center."""
    fractional = heads @ np.linalg.inv(box)
    angle = 2 * np.pi * fractional
    center_frac = np.arctan2(np.sin(angle).mean(0),
                             np.cos(angle).mean(0)) / (2 * np.pi)
    center = (center_frac % 1) @ box
    for _ in range(30):
        relative = minimum_image(heads - center, box)
        shift = relative.mean(0)
        center = center + shift
        if np.linalg.norm(shift) < 1e-7:
            break
    return center, minimum_image(heads - center, box)


def radial_split(radius):
    """Adaptive two-shell split, without production-only fixed radius windows.

    Two one-dimensional cluster means define their midpoint. This is a
    geometric shell classifier, not proof of two physical leaflets.
    """
    means = np.percentile(radius, [25, 75])
    for _ in range(40):
        inner = radius < means.mean()
        if inner.sum() < 10 or (~inner).sum() < 10:
            raise ValueError('Cannot resolve two populated radial shells.')
        updated = np.array([radius[inner].mean(), radius[~inner].mean()])
        if np.max(np.abs(updated - means)) < 1e-6:
            means = updated
            break
        means = updated
    threshold = float(means.mean())
    inner = radius < threshold
    widths = np.array([radius[inner].std(), radius[~inner].std()])
    separation = float((means[1] - means[0]) / np.sqrt(np.mean(widths ** 2)))
    return threshold, means, separation


def classify(positions, box, indices, cos_min=0.2, radial_margin=0.15):
    """0=confident inner, 1=confident outer, -1=unresolved (never discarded)."""
    if np.linalg.det(box) <= 0 or not np.isfinite(positions).all():
        raise ValueError('Invalid periodic box or nonfinite coordinates.')
    heads = positions[indices[:, 0]].astype(np.float64)
    center, relative = center_heads(heads, box)
    radius = np.linalg.norm(relative, axis=1)
    # Tail beads are reconstructed locally relative to each lipid's head.
    tail_a = minimum_image(positions[indices[:, 1]] - heads, box)
    tail_b = minimum_image(positions[indices[:, 2]] - heads, box)
    direction = -(tail_a + tail_b) / 2
    norm = np.linalg.norm(direction, axis=1)
    cosine = np.sum(direction * relative, axis=1) / np.maximum(norm * radius, 1e-12)
    threshold, shell_means, separation = radial_split(radius)
    radial_label = (radius >= threshold).astype(np.int8)
    orientation_label = (cosine >= 0).astype(np.int8)
    weak = (np.abs(cosine) < cos_min) | (norm < 1e-6) | (radius < 1e-6)
    near_split = np.abs(radius - threshold) < radial_margin
    disagree = radial_label != orientation_label
    confident = ~(weak | near_split | disagree)
    labels = np.full(len(heads), -1, dtype=np.int8)
    labels[confident] = radial_label[confident]
    # Context is saved for review only. It never overrides uncertainty.
    neighbor_label = np.full(len(heads), -1, dtype=np.int8)
    uncertain = np.flatnonzero(~confident)
    if len(uncertain) and confident.sum() >= 6:
        tree = cKDTree(relative[confident])
        _, neighbors = tree.query(relative[uncertain], k=6)
        votes = labels[confident][neighbors].mean(axis=1)
        neighbor_label[uncertain[votes <= 1 / 6]] = 0
        neighbor_label[uncertain[votes >= 5 / 6]] = 1
    eigenvalues = np.linalg.eigvalsh(relative.T @ relative / len(heads))
    shape_ratio = float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-12)))
    # If the radial-shell approximation is globally poor, do not certify labels.
    unreliable = separation < 2 or shape_ratio > 1.5
    if unreliable:
        labels[:] = -1
        neighbor_label[:] = -1
    return {
        'labels': labels, 'radial_label': radial_label,
        'orientation_label': orientation_label, 'neighbor_label': neighbor_label,
        'weak_orientation': weak, 'near_split': near_split,
        'disagree': disagree, 'radius': radius, 'cosine': cosine,
        'center': center, 'relative': relative, 'threshold': threshold,
        'shell_means': shell_means, 'shell_separation': separation,
        'shape_ratio': shape_ratio, 'unreliable': unreliable,
    }
