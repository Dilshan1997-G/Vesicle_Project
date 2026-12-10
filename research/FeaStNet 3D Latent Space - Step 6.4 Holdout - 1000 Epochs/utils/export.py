"""Write test reconstructions with their original graph and screen contacts."""
import numpy as np
from scipy.spatial import cKDTree

from .dataset import FACE,VTX,write_csv,read_ply
from .radial_mesh import triangle_contacts


def ply(path,pos,faces,region,resid,side,rim):
    vertices=np.empty(len(pos),dtype=VTX)
    for key,value in zip(VTX.names,(*pos.T,resid,side,rim)):
        vertices[key]=value
    tris=np.empty(len(faces),dtype=FACE)
    tris['count'],tris['indices'],tris['region']=3,faces,region
    header=f"""ply
format binary_little_endian 1.0
comment predicted positions in nanometers
comment leaflet 0 inner and 1 outer
comment pore_support 1 marks a rim vertex
comment face region 2 is the pore patch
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
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        vertices.tofile(stream)
        tris.tofile(stream)
    v,f=read_ply(path)
    assert np.array_equal(vertices,v) and np.array_equal(tris,f)


def intersections(pos,faces,region):
    tri=pos[faces].astype(float)
    lo,hi=tri.min(axis=1),tri.max(axis=1)
    center=(lo+hi)/2
    radius=((hi-lo)/2).max(axis=1)
    total=np.zeros(3,dtype=int)
    for low,high in ((0.,.65),(.65,1.3),(1.3,np.inf)):
        second=np.flatnonzero((radius>=low)&(radius<high))
        if not len(second):
            continue
        tree=cKDTree(center[second])
        longest=radius[second].max()
        for start in range(0,len(faces),1024):
            stop=min(start+1024,len(faces))
            neighbors=tree.query_ball_point(center[start:stop],radius[start:stop]+longest+1e-7,p=np.inf)
            i=np.repeat(np.arange(start,stop),[len(x) for x in neighbors])
            j=second[np.concatenate(neighbors).astype(int)]
            keep=(i<j)&((lo[i]<=hi[j]+1e-7)&(lo[j]<=hi[i]+1e-7)).all(axis=1)
            i,j=i[keep],j[keep]
            keep=~(faces[i,:,None]==faces[j,None,:]).any(axis=(1,2))
            i,j=i[keep],j[keep]
            hit=triangle_contacts(tri[i],tri[j])
            a,b=region[i[hit]],region[j[hit]]
            patch=(a==2)|(b==2)
            total+=np.array([np.sum((a!=b)&~patch),np.sum(patch),np.sum((a==b)&~patch)])
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
    return dict(interleaflet_contacts=int(total[0]),pore_patch_contacts=int(total[1]),
                same_leaflet_contacts=int(total[2]),degenerate_faces=int((area<1e-9).sum()))


def export_reconstructions(root,output,test,checkpoint):
    with np.load(root/'inputs'/'trial_meshes.npz') as src:
        originals={k:src[k] for k in src.files}
    with np.load(output/'joint'/(checkpoint+'_test_reconstructions.npz')) as src:
        estimates={i:p for i,p in zip(src['row'],src['pos'])}
    assert set(estimates)=={int(r['row']) for r in test}
    out=output/'joint'/(checkpoint+'_reconstructed_ply')
    qc=[]
    for row in test:
        i=int(row['row'])
        folder=out/row['stage']
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/f"frame_{int(row['frame']):05d}_reconstructed.ply"
        f=originals['faces'][i]
        region=originals['region'][i]
        geom=estimates[i]
        assert np.isfinite(geom).all()
        ply(path,geom,f,region,originals['resid'],originals['side'],originals['rim'][i])
        qc.append(dict(stage=row['stage'],frame=row['frame'],
                       reconstructed_ply=path.relative_to(output).as_posix(),
                       **intersections(geom,f,region)))
    write_csv(output/'joint'/(checkpoint+'_reconstruction_geometry_qc.csv'),qc)
    return originals,estimates,qc

