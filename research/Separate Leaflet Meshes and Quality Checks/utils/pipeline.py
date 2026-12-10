import csv
import json
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from .dataset import STAGES, load_stage, open_trajectory, source_record
from .geometry import center_heads
from .mesh import FACE_FLAGS, EPS, interlayer, ray_distances, surface

LAYERS = ['inner', 'outer']


def mesh_frame(heads, box, layer_indices):
    center, relative = center_heads(heads, box)
    # Check the same coordinates that are saved in the mesh archive.
    relative = relative.astype(np.float32).astype(float)
    results = []
    for indices in layer_indices:
        vertices = relative[indices]
        faces, flags, qc, triangles, plane = surface(vertices)
        results.append([vertices.astype(np.float32), faces, flags, qc, triangles, plane])
    inner, outer = results
    certified = all(item[3]['self_intersection_free_by_radial_construction'] for item in results)
    outside_examples = 0
    if certified:
        contacts, status = interlayer(inner[4], outer[4], outer[5])
        if len(contacts):
            inner[2][contacts[:, 0]] |= FACE_FLAGS['interlayer_contact']
            outer[2][contacts[:, 1]] |= FACE_FLAGS['interlayer_contact']
            vertices = inner[0][np.unique(inner[1][contacts[:, 0]])].astype(float)
            radii = np.linalg.norm(vertices, axis=1)
            outside_examples = int((radii > ray_distances(outer[4], vertices/radii[:, None])+EPS).sum())
    else:
        contacts = np.empty((0, 2), dtype=int)
        status = 'uncertified_surface'
    for vertices, faces, flags, qc, triangles, plane in results:
        for key, bit in FACE_FLAGS.items():
            qc[key+'_faces'] = int(np.count_nonzero(flags & bit))
    return center, [item[:4] for item in results], len(contacts), status, outside_examples


def mesh_batch(batch, layer_indices):
    results = []
    for index, heads, box in batch:
        try:
            results.append(mesh_frame(heads, box, layer_indices))
        except Exception as error:
            raise RuntimeError(f'Mesh or QC failed at source frame {index}') from error
    return results


def make_archive(path, indices, identities, frames, times, steps, stage, layer):
    archive = h5py.File(path, 'w')
    archive.attrs.update(stage=stage, layer=layer, units='nm', vertex_basis='PO4 relative to shared frame center',
                         face_flags=json.dumps(FACE_FLAGS), index_base=0)
    n, v = len(frames), len(indices)
    f = 2*v-4
    archive['frame'] = frames
    archive['time_ps'] = times
    archive['simulation_step'] = steps
    archive['resids'] = identities[indices, 1]
    archive['residue_indices'] = identities[indices, 0]
    archive['po4_atom_indices'] = identities[indices, 2]
    archive.create_dataset('center_nm', (n, 3), dtype='f8')
    archive.create_dataset('box_nm', (n, 3, 3), dtype='f4')
    for name, shape, dtype in [('vertices_nm', (n, v, 3), 'f4'), ('faces', (n, f, 3), 'u2'),
                               ('face_flags', (n, f), 'u1')]:
        archive.create_dataset(name, shape, dtype=dtype, chunks=(min(8, n), *shape[1:]),
                               compression='lzf', shuffle=True)
    return archive


def fixed_reference(directory):
    path = directory/'reference_labels.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    columns = ['residue_index_0based', 'resid', 'po4_atom_index_0based',
               'c3a_atom_index_0based', 'c3b_atom_index_0based']
    identities = np.array([[int(row[column]) for column in columns] for row in rows])
    labels = np.array([int(row['label_code']) for row in rows])
    if len(rows) != 3549 or len(np.unique(identities[:, 1])) != 3549 or set(labels) != {0, 1}:
        raise ValueError('Unexpected fixed reference identities or labels')
    layer_indices = [np.flatnonzero(labels == code) for code in [0, 1]]
    if [len(item) for item in layer_indices] != [1430, 2119]:
        raise ValueError('Unexpected fixed reference counts')
    return identities, layer_indices


def read_batch(trajectory, indices, frames, times, steps):
    batch = []
    for frame, time, step in zip(frames, times, steps):
        data = trajectory.read()
        if data.step != step or not np.isclose(data.time, time, rtol=0, atol=1e-4):
            raise ValueError(f'Trajectory metadata differs from the inventory at frame {frame}')
        batch.append((int(frame), data.x[indices].astype(float), data.box.astype(float).copy()))
    return batch


def write_batch(archives, results, batch, frames, times, offset):
    end = offset+len(results)
    rows = []
    for code, archive in enumerate(archives):
        for key, item_index in [('vertices_nm', 0), ('faces', 1), ('face_flags', 2)]:
            archive[key][offset:end] = np.stack([item[1][code][item_index] for item in results])
        archive['center_nm'][offset:end] = np.stack([item[0] for item in results])
        archive['box_nm'][offset:end] = np.stack([item[2] for item in batch])
    for index, (_, layers, contacts, status, outside) in enumerate(results, start=offset):
        for code, (_, _, _, qc) in enumerate(layers):
            rows.append({'frame': int(frames[index]), 'time_ps': float(times[index]), 'layer': LAYERS[code],
                         **qc, 'interlayer_contact_pairs': contacts, 'nesting_status': status,
                         'inner_vertices_outside_among_contact_face_vertices': outside})
    return rows


def run_stage(args, output, stage, identities, layer_indices, pool):
    info = load_stage(args.data_dir, stage)
    np.testing.assert_array_equal(info['identities'], identities, err_msg=f'{stage} identity mismatch')
    source_before = [source_record(info[key]) for key in ['topology', 'trajectory']]
    with np.load(args.fixed_run/stage/'fixed_labels.npz') as fixed:
        np.testing.assert_array_equal(fixed['identities'], identities)
        start = 30 if stage == 'step6.2_equilibration' else 0
        stop = start+args.max_frames if args.max_frames else None
        frames, times, steps = [fixed[key][start:stop] for key in ['frame', 'time_ps', 'simulation_step']]
    if len(frames) == 0 or not np.array_equal(frames, np.arange(start, start+len(frames))):
        raise ValueError(f'Expected consecutive archived source frames in {stage}')
    folder = output/stage
    folder.mkdir()
    print(f'{stage}: {len(frames):,} frames, {frames[0]}–{frames[-1]}', flush=True)
    archives = [make_archive(folder/(name+'.h5'), indices, identities, frames, times, steps, stage, name)
                for name, indices in zip(LAYERS, layer_indices)]
    rows, pending = [], deque()

    def finish_next():
        offset, batch, future = pending.popleft()
        results = future.result() if pool else future
        rows.extend(write_batch(archives, results, batch, frames, times, offset))
        done = offset+len(batch)
        if done == len(frames) or done % 512 == 0:
            print(f'  {stage}: {done:,}/{len(frames):,} frames saved', flush=True)

    try:
        with open_trajectory(info['trajectory']) as trajectory:
            if start:
                trajectory.seek(start)
            for offset in range(0, len(frames), 16):
                end = offset+16
                batch = read_batch(trajectory, identities[:, 2], frames[offset:end], times[offset:end], steps[offset:end])
                future = pool.submit(mesh_batch, batch, layer_indices) if pool else mesh_batch(batch, layer_indices)
                pending.append((offset, batch, future))
                if len(pending) >= 2*args.workers:
                    finish_next()
            while pending:
                finish_next()
    finally:
        for archive in archives:
            archive.close()
    if source_before != [source_record(info[key]) for key in ['topology', 'trajectory']]:
        raise RuntimeError(f'Source changed during {stage}')
    write_csv(folder/'frame_qc.csv', rows)
    stage_summary = []
    for layer in LAYERS:
        selected = [row for row in rows if row['layer'] == layer]
        stage_summary.append({'stage': stage, 'layer': layer, 'frames': len(selected),
            'first_frame': int(frames[0]), 'last_frame': int(frames[-1]),
            'vertices_per_frame': selected[0]['vertices'], 'faces_per_frame': selected[0]['faces'],
            'frames_with_uncertified_surface': sum(not r['self_intersection_free_by_radial_construction'] for r in selected),
            'frames_with_interlayer_contact': sum(r['interlayer_contact_pairs'] > 0 for r in selected),
            'frames_with_reversed_nesting': sum(r['nesting_status'] == 'reversed_nesting' for r in selected),
            'frames_with_detected_outside_inner_vertices': sum(r['inner_vertices_outside_among_contact_face_vertices'] > 0 for r in selected),
            **{f'frames_with_{flag}': sum(r[flag+'_faces'] > 0 for r in selected) for flag in FACE_FLAGS if flag != 'interlayer_contact'},
            'maximum_edge_nm': max(r['maximum_edge_nm'] for r in selected),
            'minimum_angle_deg': min(r['minimum_angle_deg'] for r in selected)})
    return stage_summary


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    identities, layer_indices = fixed_reference(args.fixed_run)
    stages = args.stages or STAGES[2:]
    output = args.output_dir/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True)
    shutil.copy2(args.fixed_run/'reference_labels.csv', output/'reference_labels.csv')
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(first_source_frame_step62=30, face_flags=FACE_FLAGS, coordinate_units='nm',
                    source_reference='fixed IDs from step6.0 frame 0', contacts_include_touching=True)
    (output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    summaries = []
    if args.workers == 1:
        for stage in stages:
            summaries.extend(run_stage(args, output, stage, identities, layer_indices, None))
            write_csv(output/'stage_summary.csv', summaries)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for stage in stages:
                summaries.extend(run_stage(args, output, stage, identities, layer_indices, pool))
                write_csv(output/'stage_summary.csv', summaries)
    from .review import create_review
    create_review(output, summaries)
    (args.output_dir/'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(f'Finished {sum(row["frames"] for row in summaries):,} separate layer meshes in {output}', flush=True)
