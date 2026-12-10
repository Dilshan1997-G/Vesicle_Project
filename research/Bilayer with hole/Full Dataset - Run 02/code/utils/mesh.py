import json
import os.path as osp
from collections import defaultdict, deque

import numpy as np


def read_ply(filename):
    with open(filename) as stream:
        header = []
        for line in stream:
            header.append(line.strip())
            if line.strip() == 'end_header':
                break
        n = int(next(x for x in header
                     if x.startswith('element vertex ')).split()[-1])
        m = int(next(x for x in header
                     if x.startswith('element face ')).split()[-1])
        vertices = np.array([list(map(float, stream.readline().split()))
                             for _ in range(n)])
        triangles = np.array([list(map(int, stream.readline().split()))
                              for _ in range(m)])
    if vertices.shape[1] < 7 or triangles.shape != (m, 5):
        raise ValueError('Expected the original full-feature bilayer PLY.')
    return dict(pos=vertices[:, :3], resid=vertices[:, 3].astype(int),
                leaflet=vertices[:, 6].astype(int),
                cos_theta=vertices[:, 5], faces=triangles[:, 1:4],
                face_region=triangles[:, 4])


def write_json(filename, data):
    with open(filename, 'w') as stream:
        json.dump(data, stream, indent=2)


def write_ply(filename, data, comments):
    pos, faces = data['pos'], data['faces']
    header = ['ply', 'format ascii 1.0']
    header += ['comment {}'.format(x) for x in comments]
    header += ['comment leaflet 0=inner 1=outer 2=pore_support',
               'comment region assignment near pore is a geometric label',
               'comment cos_theta -2 means unavailable; mask orientation_valid=0',
               'element vertex {}'.format(len(pos)),
               'property float x', 'property float y', 'property float z',
               'property int resid', 'property float radial_distance',
               'property float cos_theta', 'property uchar leaflet',
               'property uchar pore_support', 'property uchar uncertain',
               'property uchar orientation_valid',
               'element face {}'.format(len(faces)),
               'property list uchar int vertex_indices',
               'property uchar leaflet', 'end_header']
    radial = np.linalg.norm(pos - data['center'], axis=1)
    with open(filename, 'w') as stream:
        stream.write('\n'.join(header) + '\n')
        for i, p in enumerate(pos):
            values = (*p, int(data['resid'][i]), radial[i],
                      data['cos_theta'][i], int(data['leaflet'][i]),
                      int(data['pore_support'][i]), int(data['uncertain'][i]),
                      int(data['orientation_valid'][i]))
            stream.write(('{:.6f} {:.6f} {:.6f} {} {:.6f} {:.6f} '
                          '{} {} {} {}\n').format(*values))
        for f, region in zip(faces, data['face_region']):
            stream.write('3 {} {} {} {}\n'.format(*f, int(region)))


def edge_map(faces):
    edges = defaultdict(list)
    for i, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edges[tuple(sorted((int(a), int(b))))].append(
                (i, 1 if a < b else -1))
    return edges


def orient_faces(pos, faces, center):
    edges = edge_map(faces)
    if any(len(pair) != 2 for pair in edges.values()):
        raise ValueError('Mesh has an open or nonmanifold edge.')
    adjacent = defaultdict(list)
    for pair in edges.values():
        (a, sa), (b, sb) = pair
        adjacent[a].append((b, -sa * sb))
        adjacent[b].append((a, -sa * sb))
    sign = np.zeros(len(faces), dtype=int)
    components = []
    for seed in range(len(faces)):
        if sign[seed]:
            continue
        sign[seed] = 1
        queue, component = deque([seed]), []
        while queue:
            a = queue.popleft()
            component.append(a)
            for b, relation in adjacent[a]:
                expected = sign[a] * relation
                if sign[b] and sign[b] != expected:
                    raise ValueError('Mesh orientation is inconsistent.')
                if not sign[b]:
                    sign[b] = expected
                    queue.append(b)
        components.append(np.array(component))
    result = faces.copy()
    result[sign < 0] = result[sign < 0][:, [0, 2, 1]]
    for indices in components:
        q = pos[result[indices]] - center
        volume = np.einsum('ij,ij->i', q[:, 0],
                           np.cross(q[:, 1], q[:, 2])).sum() / 6
        if volume < 0:
            result[indices] = result[indices][:, [0, 2, 1]]
    return result, len(components)


def measure(pos, faces):
    q = pos[faces]
    normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    twice_area = np.linalg.norm(normal, axis=1)
    if np.any(twice_area <= 1e-10):
        raise ValueError('A triangle has zero area.')
    edges = np.array(list(edge_map(faces)))
    length = np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=1)
    square_sum = sum(np.sum((q[:, i] - q[:, j]) ** 2, axis=1)
                     for i, j in ((0, 1), (1, 2), (2, 0)))
    quality = 2 * np.sqrt(3) * twice_area / square_sum
    return dict(area_A2=float(twice_area.sum() / 2),
                minimum_triangle_area_A2=float(twice_area.min() / 2),
                median_edge_A=float(np.median(length)),
                minimum_edge_A=float(length.min()),
                maximum_edge_A=float(length.max()),
                minimum_triangle_quality=float(quality.min()))


def validate(pos, faces, expected_components):
    if faces.min() < 0 or faces.max() >= len(pos):
        raise ValueError('Triangle indices are outside the vertex array.')
    if len(np.unique(faces)) != len(pos):
        raise ValueError('Some nodes are not connected to triangles.')
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError('Duplicate triangles found.')
    _, components = orient_faces(pos, faces, pos.mean(axis=0))
    if components != expected_components:
        raise ValueError('Unexpected number of connected surfaces.')
    links = defaultdict(list)
    for a, b, c in faces:
        links[a].append((b, c))
        links[b].append((c, a))
        links[c].append((a, b))
    for pairs in links.values():
        graph = defaultdict(set)
        for a, b in pairs:
            graph[a].add(b)
            graph[b].add(a)
        if any(len(x) != 2 for x in graph.values()):
            raise ValueError('A vertex neighborhood is not a closed ring.')
        visited, queue = set(), [next(iter(graph))]
        while queue:
            a = queue.pop()
            if a not in visited:
                visited.add(a)
                queue.extend(graph[a] - visited)
        if len(visited) != len(graph):
            raise ValueError('A pinched vertex was found.')
    stats = measure(pos, faces)
    stats.update(vertices=len(pos), triangles=len(faces),
                 edges=len(edge_map(faces)), connected_components=components,
                 boundary_edges=0, nonmanifold_edges=0,
                 euler_characteristic=len(pos) - len(edge_map(faces))
                 + len(faces), vertex_links_valid=True)
    return stats


def ray_hits(pos, faces, origin, direction):
    q = pos[faces] - origin
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    p = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum('ij,ij->i', e1, p)
    ids = np.flatnonzero(np.abs(det) > 1e-10)
    inv, s = 1 / det[ids], -q[ids, 0]
    u = np.einsum('ij,ij->i', s, p[ids]) * inv
    cross = np.cross(s, e1[ids])
    v = np.dot(cross, direction) * inv
    t = np.einsum('ij,ij->i', e2[ids], cross) * inv
    valid = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    return ids[valid & (t > 1e-8)]


def curvature(pos, faces):
    q = pos[faces]
    area2 = np.linalg.norm(np.cross(q[:, 1] - q[:, 0],
                                    q[:, 2] - q[:, 0]), axis=1)
    area = np.zeros(len(pos))
    laplace = np.zeros_like(pos)
    for k in range(3):
        np.add.at(area, faces[:, k], area2 / 6)
        i, j = (k + 1) % 3, (k + 2) % 3
        cot = np.einsum('ij,ij->i', q[:, i] - q[:, k],
                        q[:, j] - q[:, k]) / area2
        diff = cot[:, None] * (q[:, i] - q[:, j])
        np.add.at(laplace, faces[:, i], diff)
        np.add.at(laplace, faces[:, j], -diff)
    return np.linalg.norm(laplace, axis=1) / (4 * area)
