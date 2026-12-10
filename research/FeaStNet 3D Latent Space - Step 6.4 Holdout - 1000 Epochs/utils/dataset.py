import csv




import numpy as np


TARGETS=("half_thickness_nm","mismatch_count","curvature_inv_nm")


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


def mesh_edges(faces):
    edges=np.sort(np.stack((faces,faces[:,[1,2,0]]),axis=2).reshape(-1,2),axis=1)
    edges=np.unique(edges,axis=0)
    assert len(edges)==10641
    return np.concatenate((edges,edges[:,::-1])).T.astype('int64')


def radial_properties(pos,side):
    # The mesh archive is already centered in the original vesicle frame.
    radius=np.linalg.norm(pos.astype(float),axis=-1)
    inner=radius[...,side==0].mean(axis=-1)
    outer=radius[...,side==1].mean(axis=-1)
    return np.stack(((outer-inner)/2,2/(inner+outer)),axis=-1)


class TrialData:
    def __init__(self,root,device):
        import torch

        self.rows=csv_rows(root/'inputs'/'frame_targets_and_splits.csv')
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
        self.targets=np.array([[float(r[key]) for key in TARGETS] for r in self.rows])
        t=self.groups['train']
        self.reference=self.pos[t].astype(float).mean(axis=0).astype('float32')
        self.mean=self.targets[t].mean(axis=0)
        self.std=self.targets[t].std(axis=0)
        if not np.isfinite(self.targets).all() or (self.std<=0).any():
            raise ValueError("Targets must be finite and vary across training frames")
        self.pore_geometry=radial_properties(self.pos,self.side)
        self.coord_scale2=float(np.mean(np.sum((self.pos[t]-self.reference)**2,axis=-1)))
        self.x=torch.as_tensor(self.pos,device=device)
        self.edges=torch.as_tensor(np.stack([mesh_edges(f) for f in self.faces]),device=device)
        self.side_tensor=torch.as_tensor(self.side,device=device,dtype=torch.long)
        self.rim_tensor=torch.as_tensor(self.rim,device=device)
        self.y=torch.as_tensor((self.targets-self.mean)/self.std,device=device,dtype=torch.float32)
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

