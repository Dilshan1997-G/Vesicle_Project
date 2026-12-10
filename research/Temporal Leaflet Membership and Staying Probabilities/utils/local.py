"""Local spatial cross-check on the 90 previously saved coordinate snapshots.

This is a consistency audit, not independent ground truth or a model input.
The target lipid is excluded from neighbor votes.
"""
import numpy as np
from scipy.spatial import cKDTree


def audit(heads, vectors, direction):
    _, nearest = cKDTree(heads).query(heads, k=17)
    nearest = nearest[:, 1:]  # Exclude the target itself.
    votes = []
    for k in [8, 12, 16]:
        labels = direction[nearest[:, :k]]
        valid = (labels >= 0).sum(axis=1)
        outer = np.full(len(heads), np.nan)
        np.divide((labels == 1).sum(axis=1), valid, out=outer, where=valid >= int(.75*k))
        votes.append(outer)
    cloud = heads[nearest[:, :12]]
    cloud = cloud-cloud.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', cloud, cloud)/12
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, :, 0]
    normal *= np.where(np.sum(normal*heads, axis=1) < 0, -1, 1)[:, None]
    cosine = np.sum(normal*vectors, axis=1)/np.maximum(np.linalg.norm(vectors, axis=1), 1e-12)
    planar = eigenvalues[:, 0]/np.maximum(eigenvalues.sum(axis=1), 1e-12)
    votes = np.asarray(votes)
    label = np.full(len(heads), -1, dtype=np.int8)
    label[(votes <= .2).all(axis=0) & (cosine <= -.2) & (planar <= .1)] = 0
    label[(votes >= .8).all(axis=0) & (cosine >= .2) & (planar <= .1)] = 1
    return votes, cosine, planar, label
