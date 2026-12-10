"""Audit full export coverage, independently check sample geometry, and report."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from finish_run import coords, frame_basis
from full_run import read_binary
from main import LABELS, STAGES, intersect, plot_frame, write_table
from utils.mesh import edge_map, ray_hits, validate


def read_manifest(root):
    with (root/'reports'/'frame_manifest.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def coverage(root,archive,rows):
    keys=set()
    for stage in STAGES:
        with (archive/stage/'frame_qc.csv').open(newline='') as stream:
            keys.update((stage,int(row['frame'])) for row in csv.DictReader(stream)
                        if row['layer']=='inner')
    assert len(keys)==len(rows)==len({(r['stage'],int(r['frame'])) for r in rows})==34937
    assert keys=={(r['stage'],int(r['frame'])) for r in rows}
    expected={r['ply'] for r in rows if r['status']=='written'}
    actual={p.relative_to(root).as_posix() for p in (root/'ply').rglob('*.ply')}
    assert expected==actual and len(expected)==sum(r['status']=='written' for r in rows)
    sizes=Counter(p.stat().st_size for p in (root/'ply').rglob('*.ply'))
    assert len(sizes)==1 and min(sizes)>200000
    return sum(size*count for size,count in sizes.items())


def audit_frame(root,row):
    v,f=read_binary(root/row['ply'])
    pos,faces,region=coords(v),f['vertex_indices'],f['region']
    side,rim=v['leaflet'],v['pore_support']==1
    assert len(v)==3549 and len(np.unique(v['resid']))==3549
    assert len(f)==7094 and (f['count']==3).all()
    assert np.bincount(side).tolist()==[1430,2119]
    assert np.bincount(side[rim]).tolist()==[25,25]
    assert set(v['resid'][rim])==set(np.fromstring(row['pore_lipid_ids'],dtype=int,sep=' '))
    mixed=np.ptp(side[faces],axis=1)>0
    patch=region==2
    assert patch[mixed].all() and rim[faces[mixed]].all()
    assert np.all(side[faces[~patch]]==region[~patch,None])
    stats=validate(pos,faces,1)
    assert stats['boundary_edges']==0 and stats['euler_characteristic']==2
    assert all(sum(sign for _,sign in e)==0 for e in edge_map(faces).values())
    axis=np.array([float(row['pore_axis_'+i]) for i in 'xyz'])
    basis=frame_basis(axis)
    d=float(row['neck_diameter_nm'])
    for t in np.arange(8)*np.pi/4:
        origin=.35*d*(np.cos(t)*basis[:,0]+np.sin(t)*basis[:,1])
        assert not len(ray_hits(pos,faces,origin,axis))
    assert not len(ray_hits(pos,faces,np.zeros(3),axis))
    inherited=len(intersect(pos,faces,np.flatnonzero(region==0),np.flatnonzero(region==1)))
    added=len(intersect(pos,faces,np.flatnonzero(patch),np.arange(len(faces)),shared=True))
    assert inherited==int(row['inherited_contact_pairs']), (row['ply'],inherited)
    assert added==int(row['detected_new_patch_contact_pairs']), (row['ply'],added)
    return dict(stage=row['stage'],frame=row['frame'],vertices=len(v),faces=len(f),
                connected_components=1,boundary_edges=0,wrong_cross_layer_triangles=0,
                clear_passage_rays=9,inherited_contacts=inherited,new_patch_contacts=added)


def summarize(rows):
    result=[]
    for stage in STAGES:
        stage_rows=[r for r in rows if r['stage']==stage]
        written=[r for r in stage_rows if r['status']=='written']
        result.append(dict(stage=stage,frames=len(stage_rows),written=len(written),
                           incomplete=len(stage_rows)-len(written),
                           no_detected_contact_frames=sum(int(r['inherited_contact_pairs'])==0
                               and int(r['detected_new_patch_contact_pairs'])==0 for r in written),
                           inherited_contact_frames=sum(int(r['inherited_contact_pairs'])>0 for r in written),
                           new_patch_contact_frames=sum(int(r['detected_new_patch_contact_pairs'])>0 for r in written),
                           skinny_rim_frames=sum(int(r['rim_skinny_faces'])>0 for r in written),
                           long_rim_edge_frames=sum(int(r['rim_long_edges'])>0 for r in written),
                           sharp_rim_fold_frames=sum(int(r['rim_sharp_folds'])>0 for r in written)))
    return result


def make_figure(path,summary):
    count=np.array([r['frames'] for r in summary])
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    y=np.arange(len(summary))
    values=np.array([r['inherited_contact_frames'] for r in summary])
    new=np.array([r['new_patch_contact_frames'] for r in summary])
    ax.barh(y+.16,values/count*100,.30,label='Inherited contacts',color='#506989')
    ax.barh(y-.16,new/count*100,.30,label='New patch contacts',color='#ca843b')
    ax.set(yticks=y,yticklabels=[f'{label}  ({n:,})' for label,n in zip(LABELS,count)],
           xlim=(0,103),xlabel='Share of frames (%)',title='Geometric contacts after pore export')
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.16)
    ax.legend(loc='lower right',frameon=False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def finish(root,archive,reference):
    rows=read_manifest(root)
    total_bytes=coverage(root,archive,rows)
    report=root/'reports'
    sample=[]
    for stage in STAGES:
        good=[r for r in rows if r['stage']==stage and r['status']=='written']
        if good:
            sample.extend((good[0],good[len(good)//2],good[-1],
                           max(good,key=lambda r:int(r['detected_new_patch_contact_pairs']))))
    unique={r['ply']:r for r in sample}
    audits=[audit_frame(root,r) for r in unique.values()]
    write_table(report/'sample_readback_audit.csv',audits)
    summary=summarize(rows)
    write_table(report/'stage_totals.csv',summary)
    make_figure(report/'geometric_contacts.png',summary)
    from main import read_frame
    from full_run import read_binary
    first=next(r for r in rows if r['status']=='written')
    last=next(r for r in reversed(rows) if r['status']=='written')
    for name,row in [('first_frame',first),('last_frame',last)]:
        stage,frame=row['stage'],int(row['frame'])
        v,f=read_binary(root/row['ply'])
        base,base_faces,_,_,side,_=read_frame(archive/stage,frame)
        if row['method']=='verified_run_01':
            intact,faces=read_binary(reference/stage/f'frame_{frame:05d}_intact.ply')
            base,base_faces=coords(intact),faces['vertex_indices']
        axis=np.array([float(row['pore_axis_'+i]) for i in 'xyz'])
        basis=frame_basis(axis)
        xyz=coords(v)
        rim=np.flatnonzero(v['pore_support'])
        z=xyz[rim]@axis
        result=(xyz,f['vertex_indices'],rim,np.flatnonzero(f['region']!=2),f['region'],
                basis,float(row['neck_diameter_nm']),(z.min(),z.max()))
        before=int(row['source_contact_pairs'])
        after=int(row['inherited_contact_pairs'])+int(row['detected_new_patch_contact_pairs'])
        plot_frame(report/(name+'_pore.png'),f'{stage}, frame {frame}',base,base_faces,side,
                   result,before,after)
    n=sum(r['written'] for r in summary)
    counts={key:sum(r[key] for r in summary) for key in summary[0] if key!='stage'}
    status=Counter(r['status'] for r in rows)
    text=['# Bilayer with hole | Full Dataset - Run 02','',
          f'Wrote **{n:,} binary pore PLYs** for **{len(rows):,} readable frames** from Step 6.2 frame 30 through the final archived production frame. The PLYs occupy {total_bytes/1e9:.2f} GB.',
          '', '[Frame manifest](reports/frame_manifest.csv) · [Stage totals](reports/stage_totals.csv) · [Contact chart](reports/geometric_contacts.png) · [Readback audit](reports/sample_readback_audit.csv)',
          '', '| Stage | Frames | PLYs | Inherited contacts | New patch contacts |',
          '|---|---:|---:|---:|---:|']
    for label,row in zip(LABELS,summary):
        text.append(f'| {label} | {row["frames"]:,} | {row["written"]:,} | {row["inherited_contact_frames"]:,} | {row["new_patch_contact_frames"]:,} |')
    text.extend(['',
        'The contact columns count frames and can overlap. Geometric contacts were recorded separately from how the triangles connect.',
        '',
        '## Mesh checks',
        '',
        '- Each saved mesh has 3,549 lipid vertices and 7,094 triangles. The 50 rim nodes come from 25 original inner and 25 original outer IDs. Non-rim coordinates are unchanged.',
        '- Each PLY has one connected, closed surface with zero boundary edges. Every face using both original leaflet labels is in the intended pore wall and uses rim nodes only. The center ray and eight offset rays pass through the opening.',
        '- The generator read back every binary PLY and checked its serialized data. An independent readback rechecked the topology, passage, and intersections on '
        f'{len(audits)} sampled PLYs spanning all stages.',
        '- Inherited contacts are between triangles retained from the source leaflets. New patch contacts involve the new rim or the seam with the source mesh. The geometric screen is numerical. It uses a small inward offset for triangles that share an edge or vertex.',
        '- The manifest also records skinny triangles below 15°, sharp folds above 120°, and rim edges longer than three times the archived inner-leaflet median edge. Those geometric flags do not change the topology requirements.',
        '- Rim location and lipid IDs can vary by frame. Each PLY stores the original lipid ID and leaflet label, plus a separate pore support flag. Face region 2 is the edited patch.',
        '- The 34 stricter meshes from Run 01 were reused. Some use the coordinate-preserving repaired intact connectivity from that run.',
        '', '## Open the outputs', '',
        '- `ply/<stage>/frame_<index>_pore50.ply` contains the binary PLYs in nanometers.',
        '- `reports/` contains the full manifest, stage totals, an independent readback table, and representative before-and-after images.',
        '- `code/` contains the scripts and VS Code instructions.',
        '', '![Representative pore cross-section](reports/first_frame_pore.png)'])
    (root/'README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(dict(status),counts,'sample readbacks:',len(audits),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reference',required=True,type=Path,help='Run 01 passed folder')
    args=p.parse_args()
    finish(args.output,args.archive,args.reference)
