"""Read back the binary PLYs and create selected review figures and a report."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from full_run import HULL, PASS, REPAIR, RIM, binary_ply, read_binary, rim_quality
from main import LABELS, STAGES, intersect, plot_frame, read_frame
from repair import repair
from utils.mesh import edge_map, ray_hits, validate


def coords(vertices):
    return np.column_stack([vertices[k] for k in ('x','y','z')])


def frame_basis(axis):
    ex = np.cross(np.eye(3)[np.argmin(np.abs(axis))],axis)
    ex /= np.linalg.norm(ex)
    return np.column_stack((ex,np.cross(axis,ex),axis))


def verify(root,row):
    v,f = read_binary(root/row['intact_ply'])
    w,g = read_binary(root/row['pore_ply'])
    pos,edited = coords(v),coords(w)
    source,final = f['vertex_indices'],g['vertex_indices']
    side,region = v['leaflet'],g['region']
    rim = w['pore_support'] == 1
    assert len(v)==len(w)==3549 and len(f)==7090 and len(g)==7094
    assert (f['count']==3).all() and (g['count']==3).all()
    assert (v['resid']==w['resid']).all() and (v['leaflet']==w['leaflet']).all()
    assert len(np.unique(v['resid']))==3549
    assert np.bincount(side).tolist()==[1430,2119]
    assert np.bincount(side[rim]).tolist()==[25,25]
    assert set(w['resid'][rim])==set(np.fromstring(row['rim_lipid_ids'],sep=' ',dtype=int))
    assert np.array_equal(v[~rim],w[~rim])
    patch = region==2
    kept = ~rim[source].any(axis=1)
    assert np.array_equal(np.sort(source[kept],axis=1),np.sort(final[~patch],axis=1))
    assert np.all(side[source]==f['region'][:,None])
    mixed = np.ptp(side[final],axis=1)>0
    assert patch[mixed].all() and rim[final[mixed]].all()
    assert validate(pos,source,2)['euler_characteristic']==4
    assert validate(edited,final,1)['euler_characteristic']==2
    assert all(sum(sign for _,sign in e)==0 for e in edge_map(final).values())
    assert not len(intersect(pos,source,np.flatnonzero(f['region']==0),np.flatnonzero(f['region']==1)))
    assert not len(intersect(edited,final,np.flatnonzero(patch),np.arange(len(final)),shared=True))
    axis = np.array([float(row['pore_axis_'+key]) for key in 'xyz'])
    basis = frame_basis(axis)
    diameter = float(row['neck_diameter_nm'])
    for phi in np.arange(8)*np.pi/4:
        origin = .35*diameter*(np.cos(phi)*basis[:,0]+np.sin(phi)*basis[:,1])
        assert not len(ray_hits(edited,final,origin,axis))
    assert not len(ray_hits(edited,final,np.zeros(3),axis))
    if row['status']==PASS:
        q = rim_quality(edited,final,region,float(row['rim_long_edge_cutoff_nm']))
        assert not any(q[k] for k in ('rim_skinny_faces','rim_long_edges',
                                       'rim_sharp_folds','rim_degenerate_faces'))
    z = (edited[rim]@axis)
    result = edited,final,np.flatnonzero(rim),np.flatnonzero(kept),region,basis,diameter,(z.min(),z.max())
    return pos,source,side,result


def source_example(archive,root,row):
    stage,frame = row['stage'],int(row['frame'])
    pos,faces,_,ids,side,_ = read_frame(archive/stage,frame)
    region = side[faces[:,0]]
    folder = root/'review'/'inherited_crossings'/stage
    folder.mkdir(parents=True,exist_ok=True)
    name = f'frame_{frame:05d}'
    binary_ply(folder/(name+'_source_intact.ply'),pos,faces,ids,side,region,[])
    inner,outer = pos[side==0],pos[side==1]
    planes = ConvexHull(outer).equations
    distance = inner@planes[:,:3].T+planes[:,3]
    ii,jj = np.unravel_index(distance.argmax(),distance.shape)
    # The supporting plane separates the exposed PO4 from every outer vertex.
    normal, offset = planes[jj,:3],planes[jj,3]
    basis = frame_basis(normal)
    tangent = basis[:,0]
    fig,ax = plt.subplots(figsize=(7.2,4.8),layout='constrained')
    ax.scatter(outer@tangent,outer@normal+offset,s=5,alpha=.24,color='#db7e31',label='Outer PO4')
    ax.scatter(inner@tangent,inner@normal+offset,s=5,alpha=.22,color='#2c79a0',label='Inner PO4')
    ax.scatter(inner[ii]@tangent,distance[ii,jj],s=80,facecolor='#2c79a0',edgecolor='white',
               zorder=4,label='Most exposed inner PO4')
    ax.axhline(0,color='#182e45',lw=1,ls='--',label='Outer convex hull supporting plane')
    ax.set(title=f'{stage}, frame {frame}',xlabel='Position along supporting plane (nm)',
           ylabel='Signed distance from plane (nm)')
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(folder/(name+'_hull_check.png'),dpi=160)
    plt.close(fig)


def repair_example(archive,root,row):
    stage,frame = row['stage'],int(row['frame'])
    pos,faces,_,ids,side,_ = read_frame(archive/stage,frame)
    result,before,after,_ = repair(pos,faces,side)
    assert before==int(row['source_contact_pairs']) and after==int(row['contacts_after_repair'])
    folder = root/'review'/'remaining_crossings'/stage
    folder.mkdir(parents=True,exist_ok=True)
    name = f'frame_{frame:05d}'
    for suffix,mesh in (('source_intact',faces),('after_local_repair',result)):
        binary_ply(folder/(name+'_'+suffix+'.ply'),pos,mesh,ids,side,side[mesh[:,0]],[])
    return stage,frame,before,after


def plot_repairs(root,examples):
    if not examples:
        return
    fig,ax = plt.subplots(figsize=(9,4.4),layout='constrained')
    x=np.arange(len(examples))
    ax.bar(x-.18,[v[2] for v in examples],.36,label='Original mesh',color='#506883')
    ax.bar(x+.18,[v[3] for v in examples],.36,label='After local repair',color='#c98a33')
    ax.set(xticks=x,xticklabels=[f'{LABELS[STAGES.index(v[0])]}\nFrame {v[1]}' for v in examples],
           ylabel='Triangle contact pairs',title='Selected frames with remaining crossings')
    ax.legend(frameon=False)
    fig.savefig(root/'reports'/'repair_examples.png',dpi=160)
    plt.close(fig)


def finish(archive,root):
    with (root/'reports'/'frame_manifest.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==len({(r['stage'],r['frame']) for r in rows})==34937
    count = Counter(r['status'] for r in rows)
    verified = 0
    stage_samples = set()
    for row in rows:
        if not row.get('pore_ply'):
            assert row['status']!=PASS
            continue
        pos,faces,side,result=verify(root,row)
        verified += 1
        sample_key = (row['stage'],row['status'])
        if sample_key not in stage_samples:
            stage_samples.add(sample_key)
            path = (root/row['pore_ply']).with_suffix('.png')
            plot_frame(path,f"{row['stage']}, frame {row['frame']}",pos,faces,side,result,0,0)
    repair_examples = []
    for stage in STAGES:
        held = [r for r in rows if r['stage']==stage and r['status']==HULL]
        if held:
            example = sorted(held,key=lambda r:float(r['max_signed_hull_plane_distance_nm']))[len(held)//2]
            source_example(archive,root,example)
        incomplete = [r for r in rows if r['stage']==stage and r['status']==REPAIR]
        if incomplete:
            example = sorted(incomplete,key=lambda r:int(r['contacts_after_repair']))[len(incomplete)//2]
            repair_examples.append(repair_example(archive,root,example))
    plot_repairs(root,repair_examples)
    approved = [r for r in rows if r['status']==PASS]
    repaired = sum(r['contacts_after_repair']=='0' and int(r['source_contact_pairs'])>0 for r in rows)
    diag = verified-count[PASS]
    stats = ['# Bilayer with hole | Full Dataset - Run 01','',
             f'Screened **{len(rows):,} unique frames** from Step 6.2 frame 30 through the last readable production file. '
             f'**{count[PASS]} frame pairs passed** all export gates. **{diag} additional pairs** are under rim review. '
             f'All {verified} written intact and pore PLY pairs were reopened and verified.','',
             '[Frame manifest](reports/frame_manifest.csv) · [Stage totals](reports/stage_totals.csv) · [Stage chart](reports/stage_outcomes.png)','',
             '| Stage | Screened | Passed | Inner PO4 outside outer hull | Crossings after repair | Rim quality |',
             '|---|---:|---:|---:|---:|---:|']
    for stage,label in zip(STAGES,LABELS):
        c=Counter(r['status'] for r in rows if r['stage']==stage)
        stats.append(f'| {label} | {sum(c.values()):,} | {c[PASS]:,} | {c[HULL]:,} | {c[REPAIR]:,} | {c[RIM]:,} |')
    stats.extend(['',f'- **{count[HULL]:,} frames** have an inner PO4 beyond a supporting plane of the outer PO4 convex hull, by more than 0.00001 nm. A closed triangular outer surface built from those same outer vertices lies inside that hull, so changing edges alone cannot enclose those inner points.',
                  f'- **{count[REPAIR]:,} frames** remained intersecting after a bounded local edge-flip search. This search tested up to 12 rounds and can stop at a local minimum. **{repaired} originally intersecting frames** were repaired to zero detected contacts without moving coordinates.',
                  f'- **{count[RIM]:,} nested starting pairs** missed the rim quality gates. A candidate is available in review when it still met the topology and contact checks.',
                  '- The export gates require two nested intact surfaces, one closed pore surface, nine open-passage rays, zero unintended cross-leaflet connections, and zero detected intersections near the edited patch. At and around the rim, the cutoff is 15° minimum triangle angle, 120° maximum fold, and three times the intact median edge length for long edges. Original face flags are tracked separately in the manifest. Numerical intersection tests use a small inward offset for incident faces.',
                  '- Each pore repurposes 25 inner and 25 outer vertices. Rim placement and lipid IDs are selected independently by frame. The manifest records all 50 IDs for every exported pore. The files represent synthetic pore geometry and no new energy labels were calculated.',
                  '', '## Files','',
                  '- `passed/` contains binary PLY pairs that passed all gates, grouped by stage.',
                  '- `review/rim_quality/` contains selected pore variants with geometry flags and their matching intact PLYs.',
                  '- `review/inherited_crossings/` contains representative intact source PLYs and diagrams of the outer hull check.',
                  '- `review/remaining_crossings/` contains matched source and locally retriangulated review examples. [Contact comparison](reports/repair_examples.png).',
                  '- `reports/` contains the per-frame manifest, per-stage counts, chart, and raw hull audit.',
                  '- `code/` contains the Python scripts for `feast-gpu`.',
                  '', 'All PLY coordinates are in nanometers. A vertex stores its original lipid ID and leaflet label, plus a separate rim flag. Face region 2 marks the pore patch.'])
    if approved:
        sample=approved[0]
        stats.extend(['',f'First passing example is **{sample["stage"]}, frame {sample["frame"]}**.',
                      f'![Before and after pore creation]({Path(sample["pore_ply"]).with_suffix(".png").as_posix()})'])
    (root/'README.md').write_text('\n'.join(stats)+'\n',encoding='utf-8')
    print(f'Verified {verified} binary pairs, including {count[PASS]} accepted pairs. Repaired {repaired} source frames.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    finish(args.archive,args.output)
