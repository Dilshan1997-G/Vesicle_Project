"""Prepare matching frame geometry, scalar energy and leakage-aware splits."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np


STAGES = [f'step6.{i}_equilibration' for i in range(2, 7)]
VTX = np.dtype([('x','<f8'),('y','<f8'),('z','<f8'),('resid','<i4'),
                ('leaflet','u1'),('pore_support','u1')])
FACE = np.dtype([('count','u1'),('indices','<i4',(3,)),('region','u1')])


def csv_rows(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_ply(path):
    n={}
    with path.open('rb') as stream:
        if stream.readline()!=b'ply\n' or stream.readline()!=b'format binary_little_endian 1.0\n':
            raise ValueError(f'Unexpected PLY format in {path}')
        for line in stream:
            if line.startswith(b'element '):
                _,key,count=line.split()
                n[key]=int(count)
            if line.strip()==b'end_header':
                break
        v=np.fromfile(stream,dtype=VTX,count=n[b'vertex'])
        f=np.fromfile(stream,dtype=FACE,count=n[b'face'])
        assert not stream.read(1)
    assert len(v)==3549 and len(f)==7094 and (f['count']==3).all()
    return v,f


def xyz(v):
    return np.column_stack((v['x'],v['y'],v['z']))


def total_energy(pos, side, coefficients):
    radii=np.linalg.norm(pos.astype(np.float64),axis=1)
    rin,rout=(float(radii[side==k].mean()) for k in (0,1))
    if not (0<rin<rout):
        raise ValueError('Invalid mean leaflet radius ordering')
    radius,h=(rout+rin)/2,(rout-rin)/2
    m=(int((side==1).sum())-int((side==0).sum()))/(2*len(side))
    a,b=h/radius-m,h-coefficients['h0_nm']
    total=4*np.pi*radius**2*(4*coefficients['Ka_kBT_nm2']*a*a
               +.5*coefficients['Kh_kBT_nm4']*b*b+coefficients['K_ah_kBT_nm3']*a*b)
    return total,rin,rout


def split_for(index, n, stage):
    a,b=int(.64*n),int(.82*n)
    if (stage!=STAGES[0] and index<3) or a-2<=index<a+2 or b-2<=index<b+2:
        return 'excluded_gap'
    if index<a:
        return 'train'
    return 'validation' if index<b else 'test'


def prepare(root,pore,archive,energy):
    dest=root/'inputs'
    dest.mkdir(exist_ok=True)
    manifest=csv_rows(pore/'reports'/'frame_manifest.csv')
    coefficients=json.loads((energy/'inputs'/'input_manifest.json').read_text())['parameters']
    labels=json.loads((energy/'inputs'/'fixed_leaflet_assignment.json').read_text())
    rows,positions,faces,regions,rims=[],[],[],[],[]
    id_ref=None
    prev_boundary=None
    checks=[]
    for stage in STAGES:
        selected=[r for r in manifest if r['stage']==stage]
        legacy={int(r['stage_frame_index']):r for r in csv_rows(
            energy/'results'/f'{stage}_three_term_timeseries.csv')}
        with (h5py.File(archive/stage/'inner.h5') as a,h5py.File(archive/stage/'outer.h5') as b):
            frame=a['frame'][:]
            assert np.array_equal(frame,b['frame'][:])
            assert np.array_equal(frame,np.array([int(r['frame']) for r in selected]))
            orig=np.concatenate((a['vertices_nm'][:],b['vertices_nm'][:]),axis=1)
            ids=np.r_[a['resids'][:],b['resids'][:]]
            side=np.r_[np.zeros(len(a['resids']),dtype=np.int8),
                       np.ones(len(b['resids']),dtype=np.int8)]
            times=a['time_ps'][:]
            assert np.array_equal(times,b['time_ps'][:])
        assert len(np.unique(ids))==3549 and np.bincount(side).tolist()==[1430,2119]
        if id_ref is None:
            id_ref=ids.copy()
        assert np.array_equal(id_ref,ids)
        if prev_boundary is not None:
            checks.append(dict(stage=stage,frame=int(frame[0]),
                               max_difference_nm=float(np.abs(orig[0]-prev_boundary).max()),
                               split=split_for(0,len(selected),stage)))
        prev_boundary=orig[-1]
        for i,r in enumerate(selected):
            key=int(r['frame'])
            v,f=read_ply(pore/r['ply'])
            rim=v['pore_support'].astype(bool)
            pos=xyz(v)
            assert r['status']=='written' and int(r['clear_passage_rays'])==9
            assert np.array_equal(v['resid'],ids) and np.array_equal(v['leaflet'],side)
            assert np.bincount(side[rim]).tolist()==[25,25]
            assert np.array_equal(pos[~rim],orig[i,~rim])
            assert abs(float(r['time_ps'])-float(times[i]))<1e-6
            assert abs(float(legacy[key]['raw_time_ps'])-float(times[i]))<1e-6
            total,rin,rout=total_energy(orig[i],side,coefficients)
            pore_energy,_,_=total_energy(pos,side,coefficients)
            rows.append(dict(row=len(rows),stage=stage,frame=key,time_ps=float(times[i]),
                             split=split_for(i,len(selected),stage),total_energy_kBT=total,
                             formula_on_pore_kBT=pore_energy,intact_inner_radius_nm=rin,
                             intact_outer_radius_nm=rout,source_ply=r['ply'],
                             inherited_contacts=int(r['inherited_contact_pairs']),
                             rim_skinny_faces=int(r['rim_skinny_faces'])))
            positions.append(pos.astype('float32'))
            faces.append(f['indices'].astype('uint16'))
            regions.append(f['region'])
            rims.append(rim)
    assert len(rows)==475
    write_csv(dest/'frame_energy_and_splits.csv',rows)
    write_csv(dest/'stage_boundary_check.csv',checks)
    np.savez_compressed(dest/'trial_meshes.npz',pos=positions,faces=faces,region=regions,
                        rim=rims,resid=id_ref,side=side)
    provenance=dict(archive=str(archive),pore_run=str(pore),legacy_energy=str(energy),
                    old_leaflet_counts=[labels['N_inner_fixed'],labels['N_outer_fixed']],
                    new_leaflet_counts=[1430,2119],m=(2119-1430)/(2*3549),
                    parameters=coefficients,energy_target='intact geometry; one total per frame',
                    split='64%/82% stage-relative cuts; 2 frames each side of each cut and first 3 at later stage boundaries excluded')
    (dest/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('Verified 475 PLYs, frame times and fixed IDs.',flush=True)


def mesh_edges(faces):
    edges=np.sort(np.stack((faces,faces[:,[1,2,0]]),axis=2).reshape(-1,2),axis=1)
    edges=np.unique(edges,axis=0)
    assert len(edges)==10641
    return np.concatenate((edges,edges[:,::-1])).T.astype('int64')


class TrialData:
    def __init__(self,root,device):
        import torch

        self.rows=csv_rows(root/'inputs'/'frame_energy_and_splits.csv')
        with np.load(root/'inputs'/'trial_meshes.npz') as a:
            self.pos=a['pos']
            self.faces=a['faces']
            self.region=a['region']
            self.rim=a['rim']
            self.resid=a['resid']
            self.side=a['side']
        self.device=device
        self.groups={split:np.array([i for i,r in enumerate(self.rows) if r['split']==split])
                     for split in ('train','validation','test')}
        self.energy=np.array([float(r['total_energy_kBT']) for r in self.rows])
        t=self.groups['train']
        self.reference=self.pos[t].astype(float).mean(axis=0).astype('float32')
        self.mean=float(self.energy[t].mean())
        self.std=float(self.energy[t].std())
        self.coord_scale2=float(np.mean(np.sum((self.pos[t]-self.reference)**2,axis=-1)))
        self.x=torch.as_tensor(self.pos,device=device)
        self.edges=torch.as_tensor(np.stack([mesh_edges(f) for f in self.faces]),device=device)
        self.side_tensor=torch.as_tensor(self.side,device=device,dtype=torch.long)
        self.rim_tensor=torch.as_tensor(self.rim,device=device)
        self.y=torch.as_tensor((self.energy-self.mean)/self.std,device=device,dtype=torch.float32)
        self.index=torch.arange(len(self.resid),device=device)

    def batches(self,indices,batch_size):
        import torch
        from torch_geometric.data import Data

        for start in range(0,len(indices),batch_size):
            take=torch.as_tensor(indices[start:start+batch_size],device=self.device)
            batch_size_now=len(take)
            n=len(self.index)
            p=self.x[take].reshape(-1,3)
            side=self.side_tensor.repeat(batch_size_now)
            rim=self.rim_tensor[take].flatten()
            x=torch.cat((p,side[:,None].float(),rim[:,None].float()),dim=1)
            local=self.edges[take]+(torch.arange(batch_size_now,device=self.device)*n)[:,None,None]
            edge=local.transpose(0,1).reshape(2,-1).contiguous()
            yield Data(x=x,pos=p,edge_index=edge,side=side,rim=rim,
                       batch=torch.arange(batch_size_now,device=self.device).repeat_interleave(n),
                       node_id=self.index.repeat(batch_size_now),y=self.y[take],
                       frame_rows=take,num_graphs=batch_size_now)
