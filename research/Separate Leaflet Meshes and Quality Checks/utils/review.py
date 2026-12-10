import csv
from pathlib import Path

import h5py
import numpy as np

from .mesh import FACE_FLAGS


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def read_mesh(path, frame):
    with h5py.File(path, 'r') as archive:
        rows = np.flatnonzero(archive['frame'][:] == frame)
        if len(rows) != 1:
            raise ValueError(f'Frame {frame} is unavailable in {path}')
        i = int(rows[0])
        return archive['vertices_nm'][i], archive['faces'][i], archive['face_flags'][i], archive['resids'][:]


def write_ply(path, vertices, faces, flags, resids, layer):
    vertex_rows = np.empty(len(vertices), dtype=[('xyz', '<f4', (3,)), ('resid', '<i4')])
    vertex_rows['xyz'], vertex_rows['resid'] = vertices, resids
    face_rows = np.empty(len(faces), dtype=[('n', 'u1'), ('ids', '<i4', (3,)), ('qc', 'u1')])
    face_rows['n'], face_rows['ids'], face_rows['qc'] = 3, faces, flags
    header = ('ply\nformat binary_little_endian 1.0\ncomment coordinates_nm_relative_to_shared_center\n'
              f'comment layer {layer}\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\n'
              f'property float z\nproperty int resid\nelement face {len(faces)}\n'
              'property list uchar int vertex_indices\nproperty uchar qc_flags\nend_header\n')
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        vertex_rows.tofile(stream)
        face_rows.tofile(stream)


def export_frame(run, stage, frame, output, all_rows=None):
    from visualization import plot_meshes

    stage_dir = run/stage
    rows = all_rows if all_rows is not None else read_rows(stage_dir/'frame_qc.csv')
    by_layer = {row['layer']: row for row in rows if int(row['frame']) == frame}
    layers = ['inner', 'outer']
    meshes = [read_mesh(stage_dir/(layer+'.h5'), frame) for layer in layers]
    output.mkdir(parents=True, exist_ok=False)
    for layer, (vertices, faces, flags, resids) in zip(layers, meshes):
        write_ply(output/(layer+'.ply'), vertices, faces, flags, resids, layer)
        with (output/(layer+'_flagged_faces.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['face_index', 'resid_1', 'resid_2', 'resid_3', 'flag_mask', 'flags', 'x_nm', 'y_nm', 'z_nm'])
            for index in np.flatnonzero(flags):
                face = faces[index]
                flags_text = '|'.join(name for name, bit in FACE_FLAGS.items() if flags[index] & bit)
                writer.writerow([index, *resids[face], flags[index], flags_text, *vertices[face].mean(axis=0)])
    plot_meshes(stage, frame, meshes, [by_layer[layer] for layer in layers], output/'mesh_review.png')


def create_review(output, summaries):
    reviewed = []
    for stage in dict.fromkeys(row['stage'] for row in summaries):
        rows = read_rows(output/stage/'frame_qc.csv')
        by_contacts = max(rows, key=lambda row: int(row['interlayer_contact_pairs']))
        by_angle = min(rows, key=lambda row: float(row['minimum_angle_deg']))
        by_edge = max(rows, key=lambda row: float(row['maximum_edge_nm'])/float(row['long_edge_limit_nm']))
        by_shape = min(rows, key=lambda row: float(row['volume_nm3'])**(2/3)/float(row['area_nm2']))
        choices = [(int(rows[0]['frame']), 'first_mesh'), (int(by_contacts['frame']), 'most_contact_pairs'),
                   (int(by_angle['frame']), 'smallest_triangle_angle'), (int(by_edge['frame']), 'largest_relative_edge'),
                   (int(by_shape['frame']), 'lowest_sphericity')]
        chosen = {}
        for frame, reason in choices:
            chosen.setdefault(frame, []).append(reason)
        for frame, reasons in chosen.items():
            folder = output/'review'/stage/f'frame_{frame:05d}'
            export_frame(output, stage, frame, folder, all_rows=rows)
            reviewed.append((stage, frame, '|'.join(reasons), folder.relative_to(output).as_posix()))
    with (output/'review_index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stage', 'frame', 'selection_reason', 'review_folder'])
        writer.writerows(reviewed)
