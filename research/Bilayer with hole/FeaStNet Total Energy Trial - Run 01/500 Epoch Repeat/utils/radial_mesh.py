"""Spherical connectivity with unscaled PO4 positions and per-face QC."""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

EPS = 1e-7  # nm, geometric contact tolerance
FACE_FLAGS = {'skinny': 1, 'long_edge': 2, 'steep': 4, 'sharp_fold': 8, 'interlayer_contact': 16}


def surface(vertices):
    radii = np.linalg.norm(vertices, axis=1)
    if not np.isfinite(vertices).all() or radii.min() <= EPS:
        raise ValueError('Invalid PO4 positions for radial triangulation')
    hull = ConvexHull(vertices/radii[:, None])
    faces = hull.simplices.copy()
    neighbors = hull.neighbors
    if len(hull.vertices) != len(vertices) or len(faces) != 2*len(vertices)-4:
        raise ValueError('Radial triangulation did not retain all lipid vertices')
    triangles = vertices[faces]
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    reverse = np.einsum('ij,ij->i', normal, triangles[:, 0]) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    normal[reverse] *= -1
    triangles = vertices[faces]
    area2 = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(area2[:, None], 1e-20)
    plane = np.einsum('ij,ij->i', normal, triangles[:, 0])
    edges = triangles[:, [1, 2, 0]]-triangles
    lengths = np.linalg.norm(edges, axis=2)
    angle = np.degrees(np.arctan2(area2[:, None], -np.sum(edges*edges[:, [2, 0, 1]], axis=2)))
    centroids = triangles.mean(axis=1)
    tilt_cos = np.einsum('ij,ij->i', normal, centroids)/np.linalg.norm(centroids, axis=1)
    fold_cos = np.einsum('ij,ikj->ik', normal, normal[neighbors])

    # Undirected edge incidence and balance of the two directed uses.
    start, end = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    low, high = np.minimum(start, end), np.maximum(start, end)
    order = np.argsort(low*len(vertices)+high)
    keys = (low*len(vertices)+high)[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]
    counts = np.diff(np.r_[starts, len(keys)])
    winding = np.add.reduceat(np.where(start[order] < end[order], 1, -1), starts)
    unique_lengths = lengths.ravel()[order[starts]]
    median_edge = float(np.median(unique_lengths))
    long_limit = 3*median_edge
    flags = np.zeros(len(faces), dtype=np.uint8)
    flags[angle.min(axis=1) < 15] |= FACE_FLAGS['skinny']
    flags[lengths.max(axis=1) > long_limit] |= FACE_FLAGS['long_edge']
    flags[tilt_cos < np.cos(np.deg2rad(75))] |= FACE_FLAGS['steep']
    flags[(fold_cos < -.5).any(axis=1)] |= FACE_FLAGS['sharp_fold']  # normals differ by >120 degrees
    graph = csr_matrix((np.ones(neighbors.size, dtype=np.uint8),
                       (np.repeat(np.arange(len(faces)), 3), neighbors.ravel())), shape=(len(faces), len(faces)))
    components = int(connected_components(graph, directed=False, return_labels=False))
    qc = {'vertices': len(vertices), 'faces': len(faces), 'edges': len(starts),
          'boundary_edges': int((counts == 1).sum()), 'nonmanifold_edges': int((counts > 2).sum()),
          'inconsistent_winding_edges': int(((counts == 2) & (winding != 0)).sum()),
          'components': components, 'euler': len(vertices)-len(starts)+len(faces),
          'degenerate_faces': int((area2 <= 1e-10).sum()),
          'minimum_angle_deg': float(angle.min()), 'median_edge_nm': median_edge,
          'maximum_edge_nm': float(unique_lengths.max()), 'long_edge_limit_nm': long_limit,
          'long_edges': int((unique_lengths > long_limit).sum()),
          'maximum_normal_turn_deg': float(np.degrees(np.arccos(np.clip(fold_cos.min(), -1, 1)))),
          'area_nm2': float(area2.sum()/2), 'volume_nm3': float(np.sum(plane*area2)/6)}
    # Every ray from the common center meets a single radial triangle patch.
    # Positive radial scaling preserves those disjoint angular triangle interiors.
    certified = (np.max(hull.equations[:, -1]) < -EPS and plane.min() > EPS
                 and qc['degenerate_faces'] == 0 and qc['boundary_edges'] == 0
                 and qc['nonmanifold_edges'] == 0 and qc['inconsistent_winding_edges'] == 0
                 and qc['euler'] == 2 and components == 1)
    qc['self_intersection_free_by_radial_construction'] = bool(certified)
    return faces.astype(np.uint16), flags, qc, triangles, plane


def overlap_along_axis(a, b, axes):
    first = np.einsum('nij,nj->ni', a, axes)
    second = np.einsum('nij,nj->ni', b, axes)
    tol = EPS*np.linalg.norm(axes, axis=1)
    return (first.max(axis=1)+tol >= second.min(axis=1)) & (second.max(axis=1)+tol >= first.min(axis=1))


def triangle_contacts(a, b):
    """Separating-axis test, including the in-plane axes for coplanar pairs."""
    ea, eb = a[:, [1, 2, 0]]-a, b[:, [1, 2, 0]]-b
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    hit = overlap_along_axis(a, b, na) & overlap_along_axis(a, b, nb)
    indices = np.flatnonzero(hit)
    if not len(indices):
        return hit
    a, b, ea, eb, na, nb = (array[indices] for array in (a, b, ea, eb, na, nb))
    still = np.ones(len(indices), dtype=bool)
    for i in range(3):
        still &= overlap_along_axis(a, b, np.cross(na, ea[:, i]))
        still &= overlap_along_axis(a, b, np.cross(nb, eb[:, i]))
        for j in range(3):
            still &= overlap_along_axis(a, b, np.cross(ea[:, i], eb[:, j]))
    hit[indices] = still
    return hit


def ray_distances(triangles, directions):
    """Find the shell radius along each unit direction using spherical face caps."""
    unit = triangles/np.linalg.norm(triangles, axis=2)[:, :, None]
    cap = unit.mean(axis=1)
    cap /= np.linalg.norm(cap, axis=1)[:, None]
    bound = np.linalg.norm(unit-cap[:, None], axis=2).max(axis=1)
    groups = cKDTree(cap).query_ball_point(directions, float(bound.max())+EPS)
    count = np.fromiter(map(len, groups), dtype=int)
    ray = np.repeat(np.arange(len(directions)), count)
    face = np.concatenate(groups).astype(int)
    cone_edges = np.cross(unit, unit[:, [1, 2, 0]])
    ok = (np.einsum('nij,nj->ni', cone_edges[face], directions[ray]) >= -1e-12).all(axis=1)
    face, ray = face[ok], ray[ok]
    a = triangles[face]
    normal = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0])
    distance = np.einsum('ij,ij->i', normal, a[:, 0])/np.einsum('ij,ij->i', normal, directions[ray])
    answer = np.full(len(directions), np.inf)
    np.minimum.at(answer, ray, distance)
    if not np.isfinite(answer).all() or (answer <= 0).any():
        raise ValueError('Ray is not covered by the certified radial mesh')
    return answer


def interlayer(inner, outer, outer_plane):
    """Conservative sphere/AABB pruning followed by a triangle contact test."""
    inner_rmax = np.linalg.norm(inner, axis=2).max(axis=1)
    if inner_rmax.max()+EPS < outer_plane.min():
        return np.empty((0, 2), dtype=int), 'nested_global_bound'
    a_ids = np.flatnonzero(inner_rmax+EPS >= outer_plane.min())
    b_ids = np.flatnonzero(outer_plane <= inner_rmax.max()+EPS)
    a, b = inner[a_ids], outer[b_ids]
    a_lo, a_hi = a.min(axis=1), a.max(axis=1)
    b_lo, b_hi = b.min(axis=1), b.max(axis=1)
    a_center, b_center = (a_lo+a_hi)/2, (b_lo+b_hi)/2
    a_half = ((a_hi-a_lo)/2).max(axis=1)
    b_half = ((b_hi-b_lo)/2).max(axis=1)
    result = []
    # Size buckets keep a few large triangles from inflating every query.
    for low, high in [(0., .65), (.65, 1.3), (1.3, np.inf)]:
        ids = np.flatnonzero((b_half >= low) & (b_half < high))
        if not len(ids):
            continue
        groups = cKDTree(b_center[ids]).query_ball_point(a_center, a_half+b_half[ids].max()+EPS, p=np.inf)
        count = np.fromiter(map(len, groups), dtype=int)
        ii = np.repeat(np.arange(len(a)), count)
        jj = ids[np.concatenate(groups).astype(int)]
        keep = ((a_lo[ii] <= b_hi[jj]+EPS) & (b_lo[jj] <= a_hi[ii]+EPS)).all(axis=1)
        ii, jj = ii[keep], jj[keep]
        keep = inner_rmax[a_ids[ii]]+EPS >= outer_plane[b_ids[jj]]
        ii, jj = ii[keep], jj[keep]
        hit = triangle_contacts(a[ii], b[jj])
        result.append(np.column_stack([a_ids[ii[hit]], b_ids[jj[hit]]]))
    contacts = np.concatenate(result) if result else np.empty((0, 2), dtype=int)
    if len(contacts):
        return contacts, 'surfaces_touch_or_intersect'
    direction = np.array([[1., 0., 0.]])
    nested = ray_distances(inner, direction)[0] < ray_distances(outer, direction)[0]
    return contacts, 'nested' if nested else 'reversed_nesting'
