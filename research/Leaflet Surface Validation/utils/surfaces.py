import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.leaflet import LeafletFinder
from MDAnalysis.lib.mdamath import triclinic_box
from scipy.spatial import cKDTree


def make_universe(head_nm, box_nm):
    """LeafletFinder uses Angstroms; snapshot files retain native nanometers."""
    n = len(head_nm)
    universe = mda.Universe.empty(n, n_residues=n,
                                 atom_resindex=np.arange(n), trajectory=True)
    universe.add_TopologyAttr('names', ['PO4'] * n)
    universe.atoms.positions = head_nm * 10
    universe.dimensions = triclinic_box(*(box_nm * 10))
    return universe


def nesting_check(heads, labels):
    """Compare radii in matched angular neighborhoods; do not compare counts."""
    inner, outer = heads[labels == 0], heads[labels == 1]
    if min(len(inner), len(outer)) < 6:
        return 0., 0.
    ri, ro = np.linalg.norm(inner, axis=1), np.linalg.norm(outer, axis=1)
    tree = cKDTree(inner / ri[:, None])
    _, nearest = tree.query(outer / ro[:, None], k=6)
    gaps = ro - np.median(ri[nearest], axis=1)
    return float((gaps > 0).mean()), float(np.median(gaps))


def graph_assignment(universe, head_nm, cutoff_nm):
    """Run the published MDAnalysis graph method on all headgroups."""
    finder = LeafletFinder(universe, universe.atoms, cutoff=cutoff_nm * 10,
                          pbc=True, sparse=True)
    groups = sorted(finder.components, key=len, reverse=True)
    sizes = [len(g) for g in groups]
    labels = np.full(len(head_nm), -1, dtype=np.int8)
    components = np.full(len(head_nm), -1, dtype=np.int32)
    for i, group in enumerate(groups):
        components[group] = i
    positive_fraction = median_gap = 0.
    coverage = sum(sizes[:2]) / len(head_nm) if len(groups) >= 2 else 0.
    plausible = False
    if len(groups) >= 2:
        # Largest two groups are candidates only, not automatically accepted.
        a, b = groups[:2]
        ra = np.median(np.linalg.norm(head_nm[a], axis=1))
        rb = np.median(np.linalg.norm(head_nm[b], axis=1))
        inner, outer = (a, b) if ra < rb else (b, a)
        labels[inner], labels[outer] = 0, 1
        positive_fraction, median_gap = nesting_check(head_nm, labels)
        plausible = (coverage >= .99 and min(len(a), len(b)) >= .1 * len(head_nm)
                     and positive_fraction >= .99 and median_gap > 0)
    row = {
        'cutoff_nm': float(cutoff_nm), 'components': len(groups),
        'largest_component': sizes[0] if sizes else 0,
        'second_component': sizes[1] if len(sizes) > 1 else 0,
        'two_group_coverage': coverage,
        'candidate_inner': int((labels == 0).sum()),
        'candidate_outer': int((labels == 1).sum()),
        'outside_two_candidates': int((labels < 0).sum()),
        'nesting_positive_fraction': positive_fraction,
        'median_matched_radial_gap_nm': median_gap,
        'plausible_two_surface_candidate': bool(plausible),
    }
    return row, labels, components


def stable_plateau(rows, label_matrix, min_width=0.):
    """Require >=3 adjacent plausible cutoffs with exactly stable membership.

    Stability is a diagnostic acceptance rule, not established physical truth.
    """
    runs, current = [], []
    for i, row in enumerate(rows):
        if not row['plausible_two_surface_candidate']:
            if current:
                runs.append(current)
            current = []
            continue
        if current and not np.array_equal(label_matrix[current[-1]], label_matrix[i]):
            runs.append(current)
            current = []
        current.append(i)
    if current:
        runs.append(current)
    runs = [r for r in runs if len(r) >= 3 and
            rows[r[-1]]['cutoff_nm'] - rows[r[0]]['cutoff_nm'] >= min_width - 1e-8]
    if not runs:
        return []
    return max(runs, key=lambda r: (len(r), -r[0]))


def local_normals(heads, directions, labels):
    """Local PCA normal, oriented away from the opposing leaflet.

    The expected head-to-tail orientation check is positive on both leaflets
    because each normal points from the membrane interior toward its heads.
    """
    normals = np.full_like(heads, np.nan)
    cosine = np.full(len(heads), np.nan)
    nonplanarity = np.full(len(heads), np.nan)
    for side in [0, 1]:
        ids, opposite = np.flatnonzero(labels == side), np.flatnonzero(labels == 1 - side)
        if len(ids) < 12 or len(opposite) < 1:
            continue
        tree = cKDTree(heads[ids])
        _, neighbors = tree.query(heads[ids], k=12)
        patches = heads[ids][neighbors]
        patches = patches - patches.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', patches, patches) / 12
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, :, 0]
        _, paired = cKDTree(heads[opposite]).query(heads[ids])
        away = heads[ids] - heads[opposite][paired]
        sign = np.where(np.sum(normal * away, axis=1) >= 0, 1., -1.)
        normal *= sign[:, None]
        normals[ids] = normal
        cosine[ids] = np.sum(normal * directions[ids], axis=1) / np.maximum(
            np.linalg.norm(directions[ids], axis=1), 1e-12)
        nonplanarity[ids] = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-12)
    return normals, cosine, nonplanarity
