"""Screen, repair, export and verify full-trajectory bilayer pore meshes."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main import (STAGES, LABELS, axes_for, check_pore, face_metrics, intersect,
                  plot_frame, pore_geometry, read_frame, write_table)
from repair import repair
from utils.mesh import edge_map, validate
from zipper import quality_zipper


VERTEX = np.dtype([('x', '<f8'), ('y', '<f8'), ('z', '<f8'), ('resid', '<i4'),
                   ('leaflet', 'u1'), ('pore_support', 'u1')])
FACE = np.dtype([('count', 'u1'), ('vertex_indices', '<i4', (3,)), ('region', 'u1')])
HULL = 'hold_coordinate_protrusion'
REPAIR = 'hold_local_repair_incomplete'
RIM = 'hold_rim_quality'
PASS = 'passed'


def face_adjacency(faces, vertex_count):
    a, b = faces.ravel(), faces[:, [1,2,0]].ravel()
    keys = np.minimum(a,b)*vertex_count+np.maximum(a,b)
    order = np.argsort(keys)
    if len(order) % 2 or not (keys[order][::2] == keys[order][1::2]).all():
        raise ValueError('Open or nonmanifold mesh')
    uses = order.reshape(-1,2)//3
    return uses, np.column_stack((a[order[::2]], b[order[::2]]))


def rim_quality(pos, faces, region, limit):
    uses, edges = face_adjacency(faces, len(pos))
    patch = region == 2
    edited = patch[uses].any(axis=1)
    areas, angles, _ = face_metrics(pos, faces[patch])
    triangles = pos[faces]
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20)
    turns = (normal[uses[edited,0]]*normal[uses[edited,1]]).sum(axis=1)
    lengths = np.linalg.norm(pos[edges[edited,0]]-pos[edges[edited,1]],axis=1)
    return dict(rim_minimum_angle_deg=float(angles.min()),
                rim_maximum_edge_nm=float(lengths.max()),
                rim_maximum_fold_deg=float(np.degrees(np.arccos(np.clip(turns.min(),-1,1)))),
                rim_skinny_faces=int((angles < 15).sum()),
                rim_long_edges=int((lengths > limit).sum()),
                rim_sharp_folds=int((turns < -.5).sum()),
                rim_degenerate_faces=int((areas < 1e-7).sum()))


def try_rim(pos, faces, side, flags):
    _, edges = face_adjacency(faces,len(pos))
    limit = 3*np.median(np.linalg.norm(pos[edges[:,0]]-pos[edges[:,1]],axis=1))
    choices, checked = [], 0
    axes = axes_for(pos, faces, flags)
    # Start with the original neck setting. Then try phase and diameter
    # variants at directions that had the most promising first-pass shape.
    ranked = []
    for index, axis in enumerate(axes):
        try:
            c = pore_geometry(pos, faces, side, axis)
        except ValueError:
            continue
        rank = -face_metrics(c[0],c[1][len(c[3]):])[1].min()
        ranked.append((rank,index,c))
    ranked.sort(key=lambda x: (x[0],x[1]))
    flags_to_gate = ('rim_skinny_faces','rim_long_edges','rim_sharp_folds','rim_degenerate_faces')
    def assess(candidate):
        nonlocal checked
        checked += 1
        pos1, f, _, _, region, *_ = candidate
        # The archive points both leaflets outward. The joined surface needs
        # inward normals on the inner leaflet. The zipper winds its first
        # (inner) loop forward and last (outer) loop backward, so flip it too.
        oriented = f.copy()
        reverse = region != 1
        oriented[reverse] = f[reverse][:,[0,2,1]]
        q = rim_quality(pos1,oriented,region,limit)
        nbad = sum(q[key] for key in flags_to_gate)
        key = (q['rim_degenerate_faces'], q['rim_sharp_folds'], q['rim_long_edges'],
               q['rim_skinny_faces'], -q['rim_minimum_angle_deg'])
        choices.append((key,candidate,q))
        if nbad:
            return None
        try:
            result, _, _ = check_pore(pos, faces, np.empty((0,2),dtype=int), candidate)
        except ValueError:
            return None
        final_q = rim_quality(result[0],result[1],result[4],limit)
        return (result,final_q) if not any(final_q[k] for k in flags_to_gate) else None
    for _, _, candidate in ranked[:32]:
        got = assess(candidate)
        if got is not None:
            return got, checked, limit, True
    for _, index, _ in ranked[:28]:
        for phase, diameter in ((0.,.9),(-.30,.9),(.30,.9),(-.40,1.05),(.40,1.05),
                                (-.25,.75),(.25,.75),(0.,1.08),(0.,.72)):
            try:
                candidate = pore_geometry(pos, faces, side, axes[index], phase=phase,
                                          neck_limit=diameter, join=quality_zipper)
            except ValueError:
                continue
            got = assess(candidate)
            if got is not None:
                return got, checked, limit, True
    choices.sort(key=lambda item:item[0])
    for _,candidate,q in choices[:32]:
        try:
            result, _, _ = check_pore(pos, faces, np.empty((0,2),dtype=int), candidate)
        except ValueError:
            continue
        final_q = rim_quality(result[0],result[1],result[4],limit)
        return (result,final_q),checked,limit,not any(final_q[k] for k in flags_to_gate)
    return (None, {} if not choices else choices[0][2]), checked, limit, False


def binary_ply(path, pos, faces, ids, side, region, rim):
    vertices = np.empty(len(pos),dtype=VERTEX)
    for key, values in zip(VERTEX.names, (*pos.T, ids, side, np.isin(np.arange(len(pos)),rim))):
        vertices[key] = values
    triangles = np.empty(len(faces),dtype=FACE)
    triangles['count'], triangles['vertex_indices'], triangles['region'] = 3,faces,region
    header = f"""ply
format binary_little_endian 1.0
comment units nanometers
comment leaflet 0 inner and 1 outer
comment region 2 is the synthetic pore patch
element vertex {len(pos)}
property double x
property double y
property double z
property int resid
property uchar leaflet
property uchar pore_support
element face {len(faces)}
property list uchar int vertex_indices
property uchar region
end_header
"""
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        stream.write(header.encode('ascii'))
        vertices.tofile(stream)
        triangles.tofile(stream)
    restored_v,restored_f = read_binary(temp)
    if not np.array_equal(vertices,restored_v) or not np.array_equal(triangles,restored_f):
        raise ValueError('Binary PLY round-trip mismatch')
    temp.replace(path)


def read_binary(path):
    counts = {}
    with path.open('rb') as stream:
        assert stream.readline() == b'ply\n'
        assert stream.readline() == b'format binary_little_endian 1.0\n'
        for line in stream:
            if line.startswith(b'element '):
                _,key,n = line.split()
                counts[key] = int(n)
            elif line == b'end_header\n':
                break
        v = np.fromfile(stream,dtype=VERTEX,count=counts[b'vertex'])
        f = np.fromfile(stream,dtype=FACE,count=counts[b'face'])
        assert not stream.read(1)
    assert len(v)==counts[b'vertex'] and len(f)==counts[b'face']
    return v,f


def process(archive,out,row):
    stage,frame = row['stage'],row['frame']
    pos, faces, flags, ids, side, _ = read_frame(archive/stage,frame)
    assert len(np.unique(ids)) == 3549 and np.bincount(side).tolist() == [1430,2119]
    if row['source_contact_pairs']:
        faces,before,after,flips = repair(pos,faces,side)
        assert before == row['source_contact_pairs'], (stage,frame,before,row['source_contact_pairs'])
        row.update(contacts_after_repair=after, local_edge_flips=flips)
        if after:
            row['status'] = REPAIR
            return row
        flags[:] = 0
    else:
        face_side = side[faces[:,0]]
        assert not len(intersect(pos,faces,np.flatnonzero(face_side==0),np.flatnonzero(face_side==1)))
        row.update(contacts_after_repair=0,local_edge_flips=0)
    # Retain the archive's radial topology and verify the repaired shell topology.
    validate(pos,faces,2)
    (result,quality), checked,limit,passes = try_rim(pos,faces,side,flags)
    row.update(quality, rim_candidates_checked=checked, rim_long_edge_cutoff_nm=limit)
    if result is None:
        row['status'] = RIM
        return row
    edited,final,rim,kept,region,basis,neck,z = result
    original_side = side[faces[:,0]]
    mixed = np.ptp(side[final],axis=1)>0
    assert (region[mixed]==2).all() and np.isin(final[mixed],rim).all()
    assert not any(sum(sign for _,sign in e)!=0 for e in edge_map(final).values())
    folder = out/('passed' if passes else 'review/rim_quality')/stage
    folder.mkdir(parents=True,exist_ok=True)
    name = f'frame_{frame:05d}'
    intact_path, pore_path = folder/(name+'_intact.ply'), folder/(name+'_pore50.ply')
    binary_ply(intact_path,pos,faces,ids,side,original_side,[])
    binary_ply(pore_path,edited,final,ids,side,region,rim)
    row.update(status=PASS if passes else RIM,neck_diameter_nm=neck,new_contacts=0,
               intact_ply=intact_path.relative_to(out).as_posix(),
               pore_ply=pore_path.relative_to(out).as_posix(),
               pore_axis_x=basis[0,2],pore_axis_y=basis[1,2],pore_axis_z=basis[2,2],
               rim_lipid_ids=' '.join(map(str,ids[rim])))
    return row


def jobs(archive,out):
    with (out/'reports'/'hull_screen.csv').open(newline='') as stream:
        hull = {(r['stage'],int(r['frame'])):r for r in csv.DictReader(stream)}
    rows = []
    for stage in STAGES:
        with (archive/stage/'frame_qc.csv').open(newline='') as stream:
            source = list(csv.DictReader(stream))
        for inner,outer in zip(source[::2],source[1::2]):
            assert inner['layer']=='inner' and outer['layer']=='outer' and inner['frame']==outer['frame']
            assert inner['self_intersection_free_by_radial_construction']=='True'
            assert outer['self_intersection_free_by_radial_construction']=='True'
            frame = int(inner['frame'])
            h = hull.pop((stage,frame))
            count = int(h['outer_hull_protruding_inner_vertices'])
            row = dict(stage=stage,frame=frame,time_ps=float(inner['time_ps']),
                       status=HULL if count else '',source_contact_pairs=int(inner['interlayer_contact_pairs']),
                       outer_hull_protruding_inner_vertices=count,
                       max_signed_hull_plane_distance_nm=float(h['max_signed_hull_plane_distance_nm']),
                       most_protruding_inner_resid=int(h['most_protruding_inner_resid']),
                       source_skinny_faces=sum(int(r['skinny_faces']) for r in (inner,outer)),
                       source_long_edges=sum(int(r['long_edges']) for r in (inner,outer)),
                       source_steep_faces=sum(int(r['steep_faces']) for r in (inner,outer)),
                       source_sharp_fold_faces=sum(int(r['sharp_fold_faces']) for r in (inner,outer)))
            rows.append(row)
    assert len(rows)==34937 and not hull
    return rows


def write_manifest(path,rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(out,rows):
    groups = [Counter(r['status'] for r in rows if r['stage']==stage) for stage in STAGES]
    summary = [dict(stage=stage,frames=sum(g.values()),**{status:g[status] for status in
                    (PASS,HULL,REPAIR,RIM)}) for stage,g in zip(STAGES,groups)]
    write_table(out/'reports'/'stage_totals.csv',summary)
    fig, ax = plt.subplots(figsize=(11,5),layout='constrained')
    y = np.arange(len(STAGES))
    bottom = np.zeros(len(y))
    for status,label,color in [(PASS,'Passed','#17827a'),(RIM,'Rim quality','#815ca4'),
                               (REPAIR,'Crossings remained after repair','#c98a33'),
                               (HULL,'Fixed coordinates cannot nest','#53698b')]:
        counts = np.array([g[status] for g in groups])
        # Show composition on a linear percentage axis, with stage sample sizes.
        pct = counts/np.array([sum(g.values()) for g in groups])*100
        ax.barh(y,pct,left=bottom,label=label,color=color)
        bottom += pct
    ax.set(yticks=y,yticklabels=[f'{name}  ({sum(g.values()):,})' for name,g in zip(LABELS,groups)],
           xlim=(0,100),xlabel='Share of stage frames (%)',title='Full trajectory pore screening')
    ax.invert_yaxis()
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncols=2,frameon=False)
    fig.savefig(out/'reports'/'stage_outcomes.png',dpi=160)
    plt.close(fig)
    print(json.dumps(dict(sum(groups,Counter()))),flush=True)


def run(archive,out,workers):
    rows = jobs(archive,out)
    queue = [i for i,r in enumerate(rows) if not r['status']]
    print(f'{len(queue):,} frames eligible for connectivity repair or pore construction.',flush=True)
    # Ordered collection makes the results reproducible. The archive is read-only.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process,archive,out,rows[i]) for i in queue]
        for done,(i,task) in enumerate(zip(queue,futures),1):
            rows[i] = task.result()
            if done<=5 or done%25==0:
                print(f'{done}/{len(queue)} {rows[i]["stage"]} {rows[i]["frame"]} {rows[i]["status"]}',flush=True)
    write_manifest(out/'reports'/'frame_manifest.csv',rows)
    report(out,rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    if (args.output/'reports'/'frame_manifest.csv').exists():
        parser.error('Choose a new run folder')
    run(args.archive,args.output,args.workers)
