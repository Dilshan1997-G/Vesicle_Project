import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# Fixed before evaluating the additional frames. These are analysis choices,
# not calibrated probabilities or universal physical constants.
CUTOFFS = np.round(np.arange(1., 1.81, .1), 3)
ALIGNMENTS = [-.5, 0., .25]
TANGENCIES = [.5, .7, .9]


def pairs_and_geometry(heads, directions, box):
    # All current source boxes are orthorhombic. Refuse an unsupported cell
    # rather than silently applying an incorrect periodic-distance convention.
    if not np.allclose(box, np.diag(np.diag(box)), atol=1e-6):
        raise ValueError('This implementation requires an orthorhombic box.')
    lengths = np.diag(box)
    tree = cKDTree(heads % lengths, boxsize=lengths)
    pairs = tree.query_pairs(float(CUTOFFS[-1]), output_type='ndarray')
    displacement = heads[pairs[:, 1]] - heads[pairs[:, 0]]
    displacement -= np.rint(displacement / lengths) * lengths
    distance = np.linalg.norm(displacement, axis=1)
    unit = directions / np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-12)
    alignment = np.sum(unit[pairs[:, 0]] * unit[pairs[:, 1]], axis=1)
    average = unit[pairs[:, 0]] + unit[pairs[:, 1]]
    average /= np.maximum(np.linalg.norm(average, axis=1)[:, None], 1e-12)
    tangent = np.abs(np.sum(average * displacement, axis=1)) / np.maximum(distance, 1e-12)
    return pairs, distance, alignment, tangent


def nesting(heads, labels):
    a, b = heads[labels == 0], heads[labels == 1]
    if min(len(a), len(b)) < 6:
        return 0.
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    _, ids = cKDTree(a / ra[:, None]).query(b / rb[:, None], k=6)
    return float((rb > np.median(ra[ids], axis=1)).mean())


def split_graph(heads, pairs):
    n = len(heads)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    count, components = connected_components(graph, directed=False)
    sizes = np.bincount(components)
    order = np.argsort(-sizes, kind='stable')
    label = np.full(n, -1, dtype=np.int8)
    coverage = sum(sizes[order[:2]]) / n if count >= 2 else 0.
    valid = False
    fraction = 0.
    if count >= 2 and min(sizes[order[:2]]) >= .1 * n and coverage >= .98:
        groups = [np.flatnonzero(components == i) for i in order[:2]]
        radius = [np.median(np.linalg.norm(heads[g], axis=1)) for g in groups]
        inner, outer = groups if radius[0] < radius[1] else groups[::-1]
        label[inner], label[outer] = 0, 1
        fraction = nesting(heads, label)
        valid = fraction >= .99
    if not valid:
        # Correct the old fallback: invalid partitions produce no candidate labels.
        label[:] = -1
    info = {'components': int(count), 'largest': int(sizes[order[0]]),
            'second': int(sizes[order[1]]) if count > 1 else 0,
            'two_group_coverage': float(coverage), 'nesting_fraction': fraction,
            'valid_surface_partition': bool(valid)}
    return label, components.astype(np.int16), info


def local_direction(heads, directions, labels, k):
    cosine = np.full(len(heads), np.nan)
    quality = np.full(len(heads), np.nan)
    for side in [0, 1]:
        ids, other = np.flatnonzero(labels == side), np.flatnonzero(labels == 1 - side)
        if len(ids) < k or len(other) < 1:
            continue
        _, neighbors = cKDTree(heads[ids]).query(heads[ids], k=k)
        patches = heads[ids][neighbors]
        patches -= patches.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', patches, patches) / k
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, :, 0]
        _, opposite = cKDTree(heads[other]).query(heads[ids])
        away = heads[ids] - heads[other][opposite]
        normal *= np.where(np.sum(normal * away, axis=1) >= 0, 1., -1.)[:, None]
        cosine[ids] = np.sum(normal * directions[ids], axis=1) / np.maximum(
            np.linalg.norm(directions[ids], axis=1), 1e-12)
        quality[ids] = values[:, 0] / np.maximum(values.sum(axis=1), 1e-12)
    return cosine, quality


def analyze(heads, directions, box, aware=True):
    pairs, distance, alignment, tangent = pairs_and_geometry(heads, directions, box)
    settings = [(r, a, t) for r in CUTOFFS for a in ALIGNMENTS for t in TANGENCIES] if aware else [(r, -2., 2.) for r in CUTOFFS]
    assignments, components, rows = [], [], []
    for cutoff, align_min, tangent_max in settings:
        keep = (distance <= cutoff) & (alignment >= align_min) & (tangent <= tangent_max)
        labels, groups, info = split_graph(heads, pairs[keep])
        rows.append({'cutoff_nm': float(cutoff), 'alignment_min': align_min,
                     'tangency_max': tangent_max, 'edges': int(keep.sum()), **info})
        assignments.append(labels)
        components.append(groups)
    assignments = np.stack(assignments)
    n_settings, n = assignments.shape
    inner, outer = (assignments == 0).sum(0), (assignments == 1).sum(0)
    votes = inner + outer
    agreement = np.maximum(inner, outer) / np.maximum(votes, 1)
    guess = (outer > inner).astype(np.int8)
    preliminary = np.full(n, -1, dtype=np.int8)
    stable = (votes >= np.ceil(.5 * n_settings)) & (agreement >= .95)
    for i in np.flatnonzero(stable):
        support = assignments[:, i] == guess[i]
        supported_settings = np.array(settings)[support]
        if np.ptp(supported_settings[:, 0]) < .2 - 1e-8:
            stable[i] = False
        if aware and (len(np.unique(supported_settings[:, 1])) < 2 or len(np.unique(supported_settings[:, 2])) < 2):
            stable[i] = False
    preliminary[stable] = guess[stable]
    cosines, qualities = [], []
    for k in [8, 12, 16]:
        cosine, quality = local_direction(heads, directions, preliminary, k)
        cosines.append(cosine)
        qualities.append(quality)
    cosines, qualities = np.stack(cosines), np.stack(qualities)
    supported_direction = np.all((cosines >= .2) & (qualities <= .1), axis=0)
    labels = preliminary.copy()
    labels[~supported_direction] = -1
    # Both flags are retained: graph stability and final combined support.
    return {'labels': labels, 'graph_labels': preliminary, 'assignments': assignments,
            'components': np.stack(components), 'rows': rows, 'votes': votes,
            'agreement': agreement, 'local_cosines': cosines,
            'local_qualities': qualities, 'local_direction_support': supported_direction}
