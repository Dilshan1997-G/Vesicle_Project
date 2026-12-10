"""Local edge flips on the archived radial meshes, with fixed PO4 vertices."""
import numpy as np
from scipy.spatial import cKDTree

from main import face_metrics, intersect
from utils.radial_mesh import triangle_contacts


def contacts(pos, faces, inner, outer):
    return intersect(pos, faces, inner, outer)


def patches(faces, allowed, contact_counts, vertex_count):
    local = faces[allowed]
    rotated = local[:, [1, 2, 0]]
    opposite = local[:, [2, 0, 1]]
    low, high = np.minimum(local, rotated), np.maximum(local, rotated)
    keys = (low*vertex_count+high).ravel()
    idx = np.argsort(keys)
    assert (keys[idx][::2] == keys[idx][1::2]).all()
    first, second = idx[::2], idx[1::2]
    ia, ib = allowed[first//3], allowed[second//3]
    affected = contact_counts[ia]+contact_counts[ib] > 0
    first, second, ia, ib = (x[affected] for x in (first, second, ia, ib))
    a, b, c = local.ravel()[first], rotated.ravel()[first], opposite.ravel()[first]
    d = opposite.ravel()[second]
    diagonal = np.minimum(c,d)*vertex_count+np.maximum(c,d)
    good = ~np.isin(diagonal, keys)
    proposed = np.stack((np.column_stack((c, a, d)), np.column_stack((c, d, b))), axis=1)
    return ia[good], ib[good], proposed[good], diagonal[good]


def hit_counts(candidate, other):
    lo, hi = candidate.min(axis=1), candidate.max(axis=1)
    olo, ohi = other.min(axis=1), other.max(axis=1)
    c, oc = (lo+hi)/2, (olo+ohi)/2
    half, oh = ((hi-lo)/2).max(axis=1), ((ohi-olo)/2).max(axis=1)
    result = np.zeros(len(candidate), dtype=int)
    for low, high in ((0., .65), (.65, 1.3), (1.3, np.inf)):
        group = np.flatnonzero((oh >= low) & (oh < high))
        if not len(group):
            continue
        near = cKDTree(oc[group]).query_ball_point(c, half+oh[group].max()+1e-7, p=np.inf)
        i = np.repeat(np.arange(len(c)), [len(g) for g in near])
        j = group[np.concatenate(near).astype(int)]
        keep = ((lo[i] <= ohi[j]+1e-7) & (olo[j] <= hi[i]+1e-7)).all(axis=1)
        i, j = i[keep], j[keep]
        hit = triangle_contacts(candidate[i], other[j])
        np.add.at(result, i[hit], 1)
    return result


def flip_round(pos, faces, allowed, opposite, current, limit):
    counts = np.bincount(current.ravel(), minlength=len(faces))
    ia, ib, proposal, diagonal = patches(faces, allowed, counts, len(pos))
    if not len(ia):
        return 0
    xyz = pos[proposal]
    # Positive signed triple products keep both new faces in their angular disk.
    radial = (np.einsum('nki,nki->nk', xyz[:, :, 0],
                       np.cross(xyz[:, :, 1], xyz[:, :, 2])) > 1e-7).all(axis=1)
    lengths = np.linalg.norm(xyz[:, :, 0]-xyz[:, :, 2], axis=-1)[:, 0]
    good = radial & (lengths <= limit)
    ia, ib, proposal, diagonal = (x[good] for x in (ia, ib, proposal, diagonal))
    if not len(ia):
        return 0
    _, angles, _ = face_metrics(pos, proposal.reshape(-1,3))
    angles = angles.reshape(-1,2).min(axis=1)
    new = hit_counts(pos[proposal.reshape(-1,3)], pos[faces[opposite]]).reshape(-1,2).sum(axis=1)
    gain = counts[ia]+counts[ib]-new
    claimed, diagonals, changed = set(), set(), 0
    for idx in np.lexsort((-angles,-gain)):
        if gain[idx] <= 0:
            break
        a, b, key = ia[idx], ib[idx], diagonal[idx]
        if a in claimed or b in claimed or key in diagonals or angles[idx] < 3:
            continue
        faces[[a,b]] = proposal[idx]
        claimed.update((a,b))
        diagonals.add(key)
        changed += 1
    return changed


def repair(pos, faces, side, max_rounds=12):
    faces = faces.copy()
    groups = [np.flatnonzero(side[faces[:, 0]] == k) for k in (0,1)]
    limits = []
    for group in groups:
        f = faces[group]
        edges = np.unique(np.sort(np.column_stack((f.ravel(),f[:, [1,2,0]].ravel())),axis=1),axis=0)
        limits.append(3*np.median(np.linalg.norm(pos[edges[:,0]]-pos[edges[:,1]],axis=1)))
    current = contacts(pos, faces, *groups)
    original = len(current)
    total = 0
    for _ in range(max_rounds):
        moved = 0
        for j in (0,1):
            if not len(current):
                return faces, original, 0, total+moved
            changed = flip_round(pos, faces, groups[j], groups[1-j], current, limits[j])
            if changed:
                moved += changed
                current = contacts(pos, faces, *groups)
        total += moved
        if not moved:
            break
    return faces, original, len(current), total
