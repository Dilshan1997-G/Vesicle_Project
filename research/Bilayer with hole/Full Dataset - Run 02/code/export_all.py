"""Export one connected 50-node pore mesh for each readable archived frame."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from full_run import binary_ply, rim_quality, write_manifest
from main import STAGES, face_metrics, pore_geometry
from utils.mesh import ray_hits
from utils.radial_mesh import triangle_contacts


def sample_axes(count, offset=.5):
    phi = np.arange(count)*np.pi*(3-np.sqrt(5)) + offset
    z = 1-2*(np.arange(count)+.5)/count
    r = np.sqrt(1-z*z)
    return np.column_stack((r*np.cos(phi),r*np.sin(phi),z))


AXES = np.vstack((np.eye(3), -np.eye(3), sample_axes(74)))
RETRY_AXES = sample_axes(300,.21)
TOL = 1e-7


def ordered_axes(pos, faces, flags, previous):
    contact = pos[faces[(flags & 16) != 0]].mean(axis=1)
    axes = AXES if previous is None else np.vstack((previous,AXES))
    if not len(contact):
        return axes
    directions = contact/np.linalg.norm(contact,axis=1,keepdims=True)
    clear = cKDTree(directions).query(axes)[0]
    # Try the previous direction first if it is among the cleaner local patches.
    if previous is not None and clear[0] >= .80*clear.max():
        clear[0] = clear.max()+1
    return axes[np.argsort(-clear)]


def orient_and_topology(faces, region, side, rim, n):
    result = faces.copy()
    reverse = region != 1
    result[reverse] = result[reverse][:,[0,2,1]]
    x,y = result.ravel(),result[:,[1,2,0]].ravel()
    key = np.minimum(x,y)*n+np.maximum(x,y)
    idx = np.argsort(key)
    edges = key[idx].reshape(-1,2)
    if ((edges[:,0]!=edges[:,1]).any() or (edges[1:,0]==edges[:-1,0]).any()
            or (x[idx][::2]!=y[idx][1::2]).any() or (y[idx][::2]!=x[idx][1::2]).any()):
        raise ValueError('Boundary, nonmanifold edge, or inconsistent winding')
    if not np.bincount(result.ravel(),minlength=n).all():
        raise ValueError('Disconnected vertex')
    neighbors = idx.reshape(-1,2)//3
    graph = csr_matrix((np.ones(len(neighbors),np.uint8),neighbors.T),
                       shape=(len(result),len(result)))
    components = connected_components(graph,directed=False,return_labels=False)
    euler = n-len(neighbors)+len(result)
    # For an oriented edge-manifold with connected face adjacency, splitting
    # any pinched vertex would raise Euler characteristic above 2. Thus Euler
    # 2 here also rules out a disconnected vertex link.
    if components!=1 or euler!=2:
        raise ValueError('Unexpected connected surface topology')
    mixed = np.ptp(side[result],axis=1)>0
    patch = region==2
    if not (patch[mixed].all() and np.isin(result[mixed],rim).all()
            and (side[result[~patch]] == region[~patch,None]).all()):
        raise ValueError('Unintended cross-layer triangle')
    return result,int(mixed.sum())


def clear_rays(pos, faces, basis, diameter):
    local = pos @ basis
    triangles = local[faces]
    bound = diameter*.35
    lo,hi = triangles.min(axis=1),triangles.max(axis=1)
    central = (hi[:,2] > 0) & (lo[:,:2] <= bound).all(axis=1) & (hi[:,:2] >= -bound).all(axis=1)
    faces = faces[central]
    origins = np.r_[np.zeros((1,2)), bound*np.column_stack(
        (np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)))]
    return sum(len(ray_hits(local,faces,np.r_[xy,0.],np.array([0.,0.,1.])))==0
               for xy in origins)


def contacts(pos, faces, first, second, self_check=False):
    if not len(first) or not len(second):
        return 0
    xyz = pos[faces]
    a,b = xyz[first],xyz[second]
    lo,hi = a.min(axis=1),a.max(axis=1)
    blo,bhi = b.min(axis=1),b.max(axis=1)
    center,bc = (lo+hi)/2,(blo+bhi)/2
    half,bh = ((hi-lo)/2).max(axis=1),((bhi-blo)/2).max(axis=1)
    count=0
    for low,high in ((0.,.65),(.65,1.3),(1.3,np.inf)):
        bucket=np.flatnonzero((bh>=low)&(bh<high))
        if not len(bucket):
            continue
        groups=cKDTree(bc[bucket]).query_ball_point(center,half+bh[bucket].max()+TOL,p=np.inf)
        i=np.repeat(np.arange(len(a)),[len(group) for group in groups])
        j=bucket[np.concatenate(groups).astype(int)]
        keep=((lo[i]<=bhi[j]+TOL)&(blo[j]<=hi[i]+TOL)).all(axis=1)
        if self_check:
            # Patch/patch pairs appear twice. Patch/original pairs appear once.
            keep &= (second[j]<first[0]) | (first[i]<second[j])
        i,j=i[keep],j[keep]
        x,y=a[i].copy(),b[j].copy()
        if self_check:
            adjacent=(faces[first[i],:,None]==faces[second[j],None,:]).any(axis=(1,2))
            x[adjacent]+=1e-5*(x[adjacent].mean(axis=1,keepdims=True)-x[adjacent])
            y[adjacent]+=1e-5*(y[adjacent].mean(axis=1,keepdims=True)-y[adjacent])
        count+=int(triangle_contacts(x,y).sum())
    return count


def retained_contacts(pos, faces, kept, flags, side, source_contacts):
    removed=np.ones(len(faces),dtype=bool)
    removed[kept]=False
    flagged=(flags & 16)!=0
    if not (removed & flagged).any():
        return source_contacts
    inner,outer=flagged & (side[faces[:,0]]==0),flagged & (side[faces[:,0]]==1)
    discarded=contacts(pos,faces,np.flatnonzero(inner & removed),np.flatnonzero(outer))
    discarded+=contacts(pos,faces,np.flatnonzero(inner & ~removed),np.flatnonzero(outer & removed))
    if discarded>source_contacts:
        raise ValueError('Contact disagreement with archive')
    return source_contacts-discarded


def candidate(pos,faces,side,axis,neck):
    data=pore_geometry(pos,faces,side,axis,neck_limit=neck)
    edited,raw,rim,kept,region,basis,diameter,_=data
    if len(np.unique(rim))!=50 or len(raw)!=2*len(pos)-4:
        raise ValueError('Unexpected pore size')
    if not np.array_equal(edited[~np.isin(np.arange(len(pos)),rim)],
                          pos[~np.isin(np.arange(len(pos)),rim)]):
        raise ValueError('Non-rim vertex moved')
    patch=region==2
    area,angles,edges=face_metrics(edited,raw[patch])
    if area.min()<1e-9:
        raise ValueError('Degenerate new face')
    rays=clear_rays(edited,raw,basis,diameter)
    if rays!=9:
        raise ValueError('Pore passage is obstructed')
    oriented,mixed=orient_and_topology(raw,region,side,rim,len(pos))
    new=contacts(edited,oriented,np.flatnonzero(patch),np.arange(len(oriented)),self_check=True)
    return (edited,oriented,rim,kept,region,basis,diameter),new,mixed,float(angles.min()),float(edges.max())


def choose_pore(pos,faces,side,flags,previous,refine=False):
    best=None
    reasons=Counter()
    usable=0
    for axes,necks in ((ordered_axes(pos,faces,flags,previous),(.9,)),
                       (RETRY_AXES,(.72,1.08))):
        for axis in axes:
            for neck in necks:
                try:
                    got=candidate(pos,faces,side,axis,neck)
                except ValueError as exc:
                    reasons[str(exc)]+=1
                    continue
                usable+=1
                # Use a clean candidate immediately. After several valid
                # placements, keep the best flagged candidate if necessary.
                key=(got[1],max(0.,9.-got[3]),got[4])
                if best is None or key<best[0]:
                    best=(key,got)
                if got[1]==0 or (usable>=4 and not refine):
                    return best[1]
        if best is not None and not refine:
            return best[1]
    if best is not None:
        return best[1]
    raise ValueError(str(dict(reasons)))


def open_rows(stage, start, stop):
    values=[]
    for name in ('inner','outer'):
        with h5py.File(stage/(name+'.h5')) as h:
            values.append((h['vertices_nm'][start:stop],h['faces'][start:stop].astype(np.int32),
                           h['face_flags'][start:stop],h['resids'][:],
                           h['frame'][start:stop],h['time_ps'][start:stop]))
    a,b=values
    assert np.array_equal(a[4],b[4]) and np.array_equal(a[5],b[5])
    ids=np.r_[a[3],b[3]]
    side=np.r_[np.zeros(len(a[3]),np.int8),np.ones(len(b[3]),np.int8)]
    assert len(np.unique(ids))==3549 and np.bincount(side).tolist()==[1430,2119]
    return (np.concatenate((a[0],b[0]),axis=1),np.concatenate((a[1],b[1]+len(a[3])),axis=1),
            np.concatenate((a[2],b[2]),axis=1),ids,side,a[4],a[5])


def do_chunk(archive,out,reference,stage,start,stop,source_counts,clean_rows,median_edges,
             contact_limit=None):
    folder=out/'ply'/stage
    folder.mkdir(exist_ok=True,parents=True)
    positions,meshes,flags,ids,side,indices,times=open_rows(archive/stage,start,stop)
    rows=[]
    previous=None
    for i,(p,f,bits,frame,time) in enumerate(zip(positions,meshes,flags,indices,times)):
        frame=int(frame)
        base=int(source_counts[i])
        row=dict(stage=stage,frame=frame,time_ps=float(time),source_contact_pairs=base)
        try:
            old=clean_rows.get(frame)
            if old:
                # Reuse the exact strict-passing pore from Run 01. Its intact
                # connectivity can include coordinate-preserving edge flips.
                from full_run import read_binary
                v,g=read_binary(reference/old['pore_ply'])
                edited=np.column_stack([v[k] for k in ('x','y','z')])
                face,region,rim=g['vertex_indices'],g['region'],np.flatnonzero(v['pore_support'])
                assert np.array_equal(v['resid'],ids) and np.array_equal(v['leaflet'],side)
                untouched=~np.isin(np.arange(len(ids)),rim)
                assert np.array_equal(p[untouched],edited[untouched])
                assert len(rim)==50 and np.bincount(side[rim]).tolist()==[25,25]
                axis=np.array([float(old['pore_axis_'+x]) for x in 'xyz'])
                diameter=float(old['neck_diameter_nm'])
                mixed=int((np.ptp(side[face],axis=1)>0).sum())
                new,inherited=0,0
                mode='verified_run_01'
            else:
                p=p.astype(float)
                (edited,face,rim,kept,region,basis,diameter),new,mixed,_,_=choose_pore(
                    p,f,side,bits,previous,refine=contact_limit is not None)
                if contact_limit is not None and new>=contact_limit:
                    rows.append(dict(stage=stage,frame=frame,status='unchanged'))
                    continue
                axis=basis[:,2]
                inherited=retained_contacts(p,f,kept,bits,side,base)
                mode='all_frame_search'
            path=folder/f'frame_{frame:05d}_pore50.ply'
            q=rim_quality(edited,face,region,3*float(median_edges[i]))
            binary_ply(path,edited,face,ids,side,region,rim)
            previous=axis
            row.update(status='written',method=mode,vertices=len(ids),triangles=len(face),
                       rim_nodes=len(rim),boundary_edges=0,components=1,
                       intentional_mixed_triangles=mixed,wrong_mixed_triangles=0,
                       clear_passage_rays=9,inherited_contact_pairs=inherited,
                       detected_new_patch_contact_pairs=new,
                       neck_diameter_nm=round(diameter,6),
                       pore_axis_x=axis[0],pore_axis_y=axis[1],pore_axis_z=axis[2],
                       pore_lipid_ids=' '.join(map(str,ids[rim])),
                       ply=path.relative_to(out).as_posix(),**q)
        except ValueError as exc:
            row.update(status='needs_retry',reason=str(exc))
        rows.append(row)
    return rows


def submit(archive,out,reference,workers,maximum=None):
    run01=reference/'reports'/'frame_manifest.csv'
    with run01.open(newline='') as stream:
        clean={(r['stage'],int(r['frame'])):r for r in csv.DictReader(stream)
               if r['status']=='passed'}
    args=[]
    for stage in STAGES:
        with (archive/stage/'frame_qc.csv').open(newline='') as stream:
            full=list(csv.DictReader(stream))
        before=full[::2]
        for a,b in zip(before,full[1::2]):
            assert a['layer']=='inner' and b['layer']=='outer' and a['frame']==b['frame']
            assert a['self_intersection_free_by_radial_construction']=='True'
            assert b['self_intersection_free_by_radial_construction']=='True'
        if maximum:
            middle=len(before)//2
            starts=[(middle,min(middle+maximum,len(before)))]
        else:
            starts=[(start,min(start+64,len(before))) for start in range(0,len(before),64)]
        for start,stop in starts:
            counts=[int(r['interlayer_contact_pairs']) for r in before[start:stop]]
            typical=[float(r['median_edge_nm']) for r in before[start:stop]]
            ok={int(r['frame']):clean[stage,int(r['frame'])] for r in before[start:stop]
                if (stage,int(r['frame'])) in clean}
            args.append((archive,out,reference,stage,start,stop,counts,ok,typical))
    rows=[]
    checkpoint=out/'checkpoints'
    checkpoint.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(do_chunk,*a):a for a in args}
        for n,result in enumerate(as_completed(pending),1):
            got=result.result()
            a=pending[result]
            write_manifest(checkpoint/f'{a[3]}_{a[4]:05d}.csv',got)
            rows.extend(got)
            if n<=3 or n%15==0 or n==len(args):
                stats=Counter(r['status'] for r in rows)
                print(f'{n}/{len(args)} blocks, {len(rows)} frames, {dict(stats)}',flush=True)
    rows.sort(key=lambda r:(STAGES.index(r['stage']),r['frame']))
    reports=out/'reports'
    reports.mkdir(exist_ok=True)
    assert len(rows)==len({(r['stage'],r['frame']) for r in rows})
    if maximum is None:
        assert len(rows)==34937
    write_manifest(reports/'frame_manifest.csv',rows)
    print(Counter(r['status'] for r in rows),flush=True)


def refine_contacts(archive,out,reference,workers):
    manifest=out/'reports'/'frame_manifest.csv'
    with manifest.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    sources={}
    for stage in STAGES:
        with (archive/stage/'frame_qc.csv').open(newline='') as stream:
            sources[stage]={int(r['frame']):(i,r) for i,r in enumerate(
                r for r in csv.DictReader(stream) if r['layer']=='inner')}
    selected=[i for i,r in enumerate(rows) if r['status']=='written'
              and int(r['detected_new_patch_contact_pairs'])>0]
    print(f'Trying additional pore directions on {len(selected)} flagged frames.',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={}
        for i in selected:
            row=rows[i]
            stage,frame=row['stage'],int(row['frame'])
            index,source=sources[stage][frame]
            job=pool.submit(do_chunk,archive,out,reference,stage,index,index+1,
                            [int(source['interlayer_contact_pairs'])],{},
                            [float(source['median_edge_nm'])],
                            int(row['detected_new_patch_contact_pairs']))
            jobs[job]=i
        improved=0
        for job in as_completed(jobs):
            candidate,=job.result()
            if candidate['status']=='written':
                rows[jobs[job]]=candidate
                improved+=1
    temp=manifest.with_suffix('.tmp')
    write_manifest(temp,rows)
    temp.replace(manifest)
    print(f'Improved {improved} of {len(selected)} flagged frames.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--sample-per-stage',type=int)
    p.add_argument('--refine-contacts',action='store_true')
    args=p.parse_args()
    reference=args.reference or args.output.parent/'Full Dataset - Run 01'
    if args.refine_contacts:
        refine_contacts(args.archive,args.output,reference,args.workers)
    else:
        if args.output.exists() and any(args.output.iterdir()):
            p.error('Choose a new or empty run directory')
        submit(args.archive,args.output,reference,args.workers,args.sample_per_stage)
