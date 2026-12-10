"""Triangulate two ordered rings using a minimum-angle objective."""
import numpy as np

from main import face_metrics


def quality_zipper(a, b, local):
    def ordered(ids):
        xy = local[ids, :2]
        return ids[np.argsort(np.arctan2(xy[:, 1],xy[:, 0]))]
    a, b = ordered(a), ordered(b)
    start_angle = np.arctan2(local[a[0],1],local[a[0],0])
    angle = np.arctan2(local[b,1],local[b,0])
    start = np.argmin(np.abs(np.angle(np.exp(1j*(angle-start_angle)))))
    b = np.roll(b,-start)
    na, nb = len(a),len(b)
    a, b = np.r_[a,a[0]],np.r_[b,b[0]]
    ii,jj = np.indices((na+1,nb+1))
    next_a = np.minimum(ii+1,na)
    next_b = np.minimum(jj+1,nb)
    a_step = np.stack((a[ii],a[next_a],b[jj]),axis=-1)
    b_step = np.stack((a[ii],b[next_b],b[jj]),axis=-1)
    qa = face_metrics(local,a_step.reshape(-1,3))[1].reshape(ii.shape)
    qb = face_metrics(local,b_step.reshape(-1,3))[1].reshape(ii.shape)
    phi = np.arctan2(local[:,1],local[:,0])
    # Bound the angular separation so the path cannot wrap around either loop.
    def restrict(tri, quality):
        delta = phi[tri]-phi[tri][..., [1,2,0]]
        quality[(np.abs(np.angle(np.exp(1j*delta))) > 1.15).any(axis=-1)] = -1
    restrict(a_step,qa)
    restrict(b_step,qb)
    scores = np.full(ii.shape,-1.)
    choices = np.zeros(ii.shape,dtype=np.uint8)
    scores[0,0] = 180.
    for i in range(na+1):
        for j in range(nb+1):
            if i and min(scores[i-1,j],qa[i-1,j]) > scores[i,j]:
                scores[i,j] = min(scores[i-1,j],qa[i-1,j])
                choices[i,j] = 1
            if j and min(scores[i,j-1],qb[i,j-1]) > scores[i,j]:
                scores[i,j] = min(scores[i,j-1],qb[i,j-1])
                choices[i,j] = 2
    if scores[na,nb] <= 0:
        raise ValueError('No local zipper within the allowed angular span')
    faces = []
    i,j = na,nb
    while i or j:
        if choices[i,j] == 1:
            i -= 1
            faces.append(a_step[i,j])
        else:
            j -= 1
            faces.append(b_step[i,j])
    return np.array(faces[::-1])
