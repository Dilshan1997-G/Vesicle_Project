"""Split one saved vesicle into two closed bilayer shells. Run: python main.py"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SOURCE = Path(r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026\Separate Leaflet Meshes and Quality Checks\results\run_20261108_184458')


def load_layer(run, stage, frame, layer):
    with h5py.File(run / stage / (layer + '.h5'), 'r') as archive:
        row = np.flatnonzero(archive['frame'][:] == frame)
        if len(row) != 1:
            raise ValueError('Frame not found uniquely in archive')
        row = int(row[0])
        return (archive['vertices_nm'][row].astype(float),
                archive['faces'][row].astype(int), archive['resids'][:].astype(int))


def clip_layer(vertices, faces, resids, side):
    """Clip triangles to side*x >= 0; reuse each edge-plane intersection."""
    points = vertices.tolist()
    ids = resids.tolist()
    cache = {}
    triangles = []

    def intersection(a, b):
        key = tuple(sorted((a, b)))
        if key not in cache:
            t = -vertices[a, 0] / (vertices[b, 0] - vertices[a, 0])
            p = vertices[a] + t * (vertices[b] - vertices[a])
            p[0] = 0.
            cache[key] = len(points)
            points.append(p.tolist())
            ids.append(-1)  # New geometric boundary point, not a new lipid.
        return cache[key]

    if np.any(np.abs(vertices[:, 0]) < 1e-10):
        raise ValueError('A vertex lies on the plane; choose another cut axis/offset')
    for face in faces:
        polygon = []
        for a, b in zip(face, np.roll(face, -1)):
            inside_a, inside_b = side * vertices[a, 0] > 0, side * vertices[b, 0] > 0
            if inside_a:
                polygon.append(int(a))
            if inside_a != inside_b:
                polygon.append(intersection(int(a), int(b)))
        for j in range(1, len(polygon) - 1):
            triangles.append([polygon[0], polygon[j], polygon[j + 1]])
    triangles = np.array(triangles, dtype=int)
    used, inverse = np.unique(triangles, return_inverse=True)
    points = np.array(points)[used]
    triangles = inverse.reshape(-1, 3)
    ids = np.array(ids)[used]
    edges, counts = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    boundary = edges[counts == 1]
    loop = np.unique(boundary)
    assert len(boundary) == len(loop) and np.all(np.bincount(boundary.ravel(), minlength=len(points))[loop] == 2)
    assert np.max(np.abs(points[loop, 0])) < 1e-10
    angle = np.mod(np.arctan2(points[loop, 2], points[loop, 1]), 2*np.pi)
    loop = loop[np.argsort(angle)]
    # Angular order must follow the actual boundary, rather than shortcut it.
    ordered_edges = np.sort(np.column_stack([loop, np.roll(loop, -1)]), axis=1)
    assert {tuple(e) for e in ordered_edges} == {tuple(e) for e in boundary}
    return points, triangles, ids, loop


def close_half(inner, outer, side):
    iv, it, ir, il = inner
    ov, ot, ore, ol = outer
    vertices = np.vstack([ov, iv])
    il = il + len(ov)
    # Sweep two nested, star-shaped polygon loops to triangulate their annulus.
    a = np.mod(np.arctan2(vertices[ol, 2], vertices[ol, 1]), 2*np.pi)
    b = np.mod(np.arctan2(vertices[il, 2], vertices[il, 1]), 2*np.pi)
    a = np.r_[a, a[0] + 2*np.pi]
    b = np.r_[b, b[0] + 2*np.pi]
    cap = []
    i = j = 0
    while i < len(ol) or j < len(il):
        if j == len(il) or (i < len(ol) and a[i+1] <= b[j+1]):
            cap.append([ol[i % len(ol)], ol[(i+1) % len(ol)], il[j % len(il)]])
            i += 1
        else:
            cap.append([ol[i % len(ol)], il[(j+1) % len(il)], il[j % len(il)]])
            j += 1
    cap = np.array(cap)
    cap_cross = np.cross(vertices[cap[:, 1]]-vertices[cap[:, 0]], vertices[cap[:, 2]]-vertices[cap[:, 0]])[:, 0]
    assert np.all(cap_cross > 1e-12) or np.all(cap_cross < -1e-12), 'Annular triangles overlap or reverse'
    if np.sign(cap_cross[0]) != -side:
        cap = cap[:, [0, 2, 1]]
    faces = np.vstack([ot, it[:, ::-1] + len(ov), cap])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert mesh.euler_number == 2 and len(mesh.split(only_watertight=False)) == 1
    assert mesh.area_faces.min() > 1e-12
    regions = np.r_[np.zeros(len(ot), int), np.ones(len(it), int), np.full(len(cap), 2)]
    info = dict(vertices=len(vertices), triangles=len(faces), cut_triangles=len(cap),
                boundary_nodes=len(ol)+len(il), closed=bool(mesh.is_watertight),
                consistent_winding=bool(mesh.is_winding_consistent), euler=int(mesh.euler_number),
                volume_nm3=float(mesh.volume), minimum_triangle_area_nm2=float(mesh.area_faces.min()))
    return mesh, np.r_[ore, ir], regions, info


def write_ply(path, halves, exploded=False):
    colors = [(65, 145, 220), (240, 165, 75), (205, 80, 145)]
    with path.open('w', encoding='ascii') as out:
        out.write('ply\nformat ascii 1.0\ncomment Units: nanometers\ncomment part_id: 0 negative x, 1 positive x\ncomment region: 0 outer, 1 inner, 2 cut closure\ncomment lipid_id -1: interpolated edge point\n')
        out.write(f'element vertex {sum(len(h[0].vertices) for h in halves)}\nproperty double x\nproperty double y\nproperty double z\nproperty int lipid_id\nproperty uchar part_id\n')
        out.write(f'element face {sum(len(h[0].faces) for h in halves)}\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar part_id\nproperty uchar region\nend_header\n')
        for part, (mesh, ids, _, _) in enumerate(halves):
            shift = (2*part-1)*3 if exploded else 0
            for p, lipid in zip(mesh.vertices, ids):
                out.write(f'{p[0]+shift:.12g} {p[1]:.12g} {p[2]:.12g} {lipid} {part}\n')
        offset = 0
        for part, (mesh, _, regions, _) in enumerate(halves):
            for face, region in zip(mesh.faces+offset, regions):
                r, g, b = colors[region]
                out.write(f'3 {face[0]} {face[1]} {face[2]} {r} {g} {b} {part} {region}\n')
            offset += len(mesh.vertices)


def preview(halves, path):
    fig = plt.figure(figsize=(16, 6))
    for panel in range(3):
        ax = fig.add_subplot(1, 3, panel+1, projection='3d')
        for part, (mesh, _, regions, _) in enumerate(halves):
            if panel and part != panel-1:
                continue
            points = mesh.vertices.copy()
            colors = np.array(['#4191dc', '#f0a54b', '#cd5091'])[regions]
            collection = Poly3DCollection(points[mesh.faces], facecolor=colors, edgecolor='#333333', linewidth=.15, alpha=1.)
            ax.add_collection3d(collection)
        limit = 14
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), xlabel='X (nm)', ylabel='Y (nm)', zlabel='Z (nm)')
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=15, azim=[-65, -25, 155][panel])
        ax.set_title(['Both parts in original positions', 'Part 1: looking into the hollow shell', 'Part 2: looking into the hollow shell'][panel])
    fig.suptitle('Step 6.2, frame 30 | Blue: outer leaflet; gold: inner; pink: closed cut edge')
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight', pad_inches=.3)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--stage', default='step6.2_equilibration')
    parser.add_argument('--frame', type=int, default=30)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inner = load_layer(args.source, args.stage, args.frame, 'inner')
    outer = load_layer(args.source, args.stage, args.frame, 'outer')
    halves = [close_half(clip_layer(*inner, side), clip_layer(*outer, side), side) for side in [-1, 1]]
    original_volume = trimesh.Trimesh(outer[0], outer[1], process=False).volume - trimesh.Trimesh(inner[0], inner[1], process=False).volume
    assert np.isclose(sum(h[0].volume for h in halves), original_volume, rtol=1e-9)
    original_ids = np.sort(np.r_[inner[2], outer[2]])
    kept_ids = np.sort(np.concatenate([h[1][h[1] >= 0] for h in halves]))
    assert np.array_equal(original_ids, kept_ids), 'Lipid IDs must occur once across the two parts'
    write_ply(args.output/'vesicle_two_closed_halves.ply', halves)
    write_ply(args.output/'vesicle_two_halves_separated_preview.ply', halves, exploded=True)
    # Independently reload both exported PLYs without welding coincident cut nodes.
    for name in ['vesicle_two_closed_halves.ply', 'vesicle_two_halves_separated_preview.ply']:
        exported = trimesh.load(args.output/name, process=False)
        components = exported.split(only_watertight=False)
        assert len(components) == 2 and all(c.is_watertight and c.is_winding_consistent for c in components)
    report = dict(stage=args.stage, frame=args.frame, units='nm', cut_plane='x = 0, through saved vesicle center',
                  source=str(args.source), original_lipids=len(original_ids),
                  original_shell_volume_nm3=float(original_volume),
                  combined_volume_nm3=sum(h[0].volume for h in halves),
                  halves=[h[3] for h in halves],
                  note='Two disconnected components have coincident cut caps in the original-position file. New cut points are geometric vertices, not extra lipids. No lipid coordinates were moved in that file.')
    (args.output/'quality_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    preview(halves, args.output/'preview.png')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
