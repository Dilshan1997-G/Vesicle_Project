"""Build and audit local 50-node pores using the archived fixed-label meshes."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.spatial import cKDTree

from utils.mesh import orient_faces, ray_hits, validate
from utils.radial_mesh import triangle_contacts


STAGES = ['step6.2_equilibration', 'step6.3_equilibration', 'step6.4_equilibration',
          'step6.5_equilibration', 'step6.6_equilibration', 'step7_production',
          'step7_production_longrun', 'step7_production_longrun_again',
          'step7_production_longrun_3rd']
LABELS = ['6.2', '6.3', '6.4', '6.5', '6.6', '7', '7 long', '7 again', '7 third']
RIM_COUNT = 50
TOL = 1e-7


def read_frame(archive, frame):
    pos, faces, flags, ids, side = [], [], [], [], []
    for layer, name in enumerate(('inner', 'outer')):
        with h5py.File(archive / (name + '.h5')) as h:
            index = np.searchsorted(h['frame'][:], frame)
            if h['frame'][index] != frame:
                raise ValueError('Frame index missing')
            faces.append(h['faces'][index].astype(int) + sum(map(len, pos)))
            flags.append(h['face_flags'][index])
            pos.append(h['vertices_nm'][index].astype(float))
            ids.append(h['resids'][:])
            side.append(np.full(len(ids[-1]), layer))
            time = float(h['time_ps'][index])
    return tuple(map(np.concatenate, (pos, faces, flags, ids, side))) + (time,)


def join_loops(a, b, local):
    """Walk two polar-angle-ordered cycles, including the seam at angle zero."""
    def ordered(ids):
        points = local[ids]
        phi = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2*np.pi)
        order = np.argsort(phi)
        return ids[order], phi[order]
    a, phi_a = ordered(a)
    b, phi_b = ordered(b)
    i, j, faces = -1, -1, []
    while i < len(a)-1 or j < len(b)-1:
        advance_a = j == len(b)-1 or (i < len(a)-1 and phi_a[i+1] <= phi_b[j+1])
        if advance_a:
            faces.append((a[i], a[i+1], b[j]))
            i += 1
        else:
            faces.append((a[i], b[j+1], b[j]))
            j += 1
    return np.array(faces)


def intersect(pos, faces, first, second, shared=False):
    """AABB candidates, then SAT including coplanar contact."""
    triangles = pos[faces]
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    center = (lo + hi)/2
    span = ((hi-lo)/2).max(axis=1)
    tree = cKDTree(center[second])
    groups = tree.query_ball_point(center[first], span[first]+span[second].max()+TOL, p=np.inf)
    a = np.repeat(first, [len(group) for group in groups])
    b = second[np.concatenate(groups).astype(int)]
    pair = np.unique(np.sort(np.column_stack((a, b)), axis=1), axis=0)
    a, b = pair.T
    keep = (a != b) & ((lo[a] <= hi[b]+TOL) & (lo[b] <= hi[a]+TOL)).all(axis=1)
    a, b = a[keep], b[keep]
    adjacent = (faces[a, :, None] == faces[b, None, :]).any(axis=(1, 2))
    if not shared:
        a, b = a[~adjacent], b[~adjacent]
        return np.column_stack((a, b))[triangle_contacts(triangles[a], triangles[b])]
    x, y = triangles[a].copy(), triangles[b].copy()
    # Remove expected point/edge contacts for incident faces. This probes
    # overlap beyond the shared boundary at a finite numerical tolerance.
    x[adjacent] += 1e-5*(x[adjacent].mean(axis=1, keepdims=True)-x[adjacent])
    y[adjacent] += 1e-5*(y[adjacent].mean(axis=1, keepdims=True)-y[adjacent])
    return np.column_stack((a, b))[triangle_contacts(x, y)]


def face_metrics(pos, faces):
    tri = pos[faces]
    edge = tri[:, [1, 2, 0]]-tri
    cross = np.cross(edge[:, 0], edge[:, 1])
    area2 = np.linalg.norm(cross, axis=1)
    angles = np.degrees(np.arctan2(area2[:, None],
                                 -np.sum(edge*edge[:, [2, 0, 1]], axis=2)))
    return area2/2, angles.min(axis=1), np.linalg.norm(edge, axis=2).max(axis=1)


def patch_boundary(removed_faces, local):
    edges = np.stack((removed_faces, removed_faces[:, [1, 2, 0]]), axis=2)
    edges = np.sort(edges.reshape(-1, 2), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    boundary = edges[count == 1]
    ids, degree = np.unique(boundary, return_counts=True)
    if len(ids) < 3 or (degree != 2).any():
        raise ValueError('The patch is not a single star-shaped opening')
    phi = np.arctan2(local[ids, 1], local[ids, 0])
    ids = ids[np.argsort(phi)]
    cycle = np.sort(np.column_stack((ids, np.roll(ids, -1))), axis=1)
    if not np.array_equal(cycle[np.lexsort((cycle[:, 1], cycle[:, 0]))], boundary):
        raise ValueError('The patch is not a single star-shaped opening')
    return ids


def pore_geometry(pos, faces, side, axis, fixed=None, phase=0., neck_limit=.9,
                  join=join_loops):
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    ex = np.cross(helper, axis)
    ex /= np.linalg.norm(ex)
    basis = np.column_stack((ex, np.cross(axis, ex), axis))
    local = pos @ basis
    radius = np.linalg.norm(local, axis=1)
    layer = side[faces[:, 0]]
    groups = [np.flatnonzero(side == s) for s in (0, 1)]
    groups = ([ids[np.argsort(-(local[ids, 2]/radius[ids]))[:25]] for ids in groups]
              if fixed is None else fixed)
    rim = np.concatenate(groups)
    removed = np.isin(faces, rim).any(axis=1)
    kept = np.flatnonzero(~removed)
    loops = [patch_boundary(faces[removed & (layer == s)], local) for s in (0, 1)]
    lip_r = np.array([.88*np.linalg.norm(local[loop, :2], axis=1).min() for loop in loops])
    shell_r = np.array([np.median(radius[group]) for group in groups])
    if (lip_r < .85).any() or (lip_r >= shell_r).any():
        raise ValueError('Patch too narrow for a well-shaped rim')
    z = np.sqrt(shell_r**2-lip_r**2)
    if z[1]-z[0] < .75:
        raise ValueError('Insufficient axial separation')
    # Keep the 25 supports from each leaflet split across its two nearest rings.
    rings = [groups[0][:12], groups[0][12:], groups[1][12:], groups[1][:12]]
    neck_r = min(neck_limit, .72*lip_r.min())
    edited = pos.copy()
    for ring, r, height in zip(rings, (lip_r[0], neck_r, neck_r, lip_r[1]),
                               np.linspace(z[0], z[1], 4)):
        phi = (np.arange(len(ring))+.5+phase)*2*np.pi/len(ring)
        edited[ring] = np.column_stack((r*np.cos(phi), r*np.sin(phi),
                                       np.full(len(ring), height))) @ basis.T
    new_local = edited @ basis
    added = [join(a, b, new_local) for a, b in
             zip([loops[0], *rings], [*rings, loops[1]])]
    final = np.vstack((faces[kept], *added))
    region = np.r_[layer[kept], np.repeat(2, sum(map(len, added)))]
    return edited, final, rim, kept, region, basis, 2*neck_r*np.cos(np.pi/13), z


def axes_for(pos, faces, flags):
    bad = pos[faces[(flags & 16) != 0]].mean(axis=1)
    phi = np.arange(144)*np.pi*(3-np.sqrt(5))
    z = 1-2*(np.arange(144)+.5)/144
    axes = np.vstack(([0, 0, 1], np.column_stack(
        (np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))))
    if len(bad):
        directions = bad/np.linalg.norm(bad, axis=1, keepdims=True)
        clearance = cKDTree(directions).query(axes)[0]
        axes = axes[np.argsort(-clearance)]
    return axes


def check_pore(pos, faces, source_contacts, candidate):
    edited, final, rim, kept, region, basis, diameter, z = candidate
    start = len(kept)
    contacts = intersect(edited, final, np.arange(start, len(final)),
                         np.arange(len(final)), shared=True)
    if len(contacts):
        raise ValueError('Rim introduces triangle intersections')
    final, count = orient_faces(edited, final, np.zeros(3))
    stats = validate(edited, final, 1)
    if count != 1 or stats['euler_characteristic'] != 2:
        raise ValueError('Unexpected topology')
    # Probe the axis and eight offset rays from the cavity toward the opening.
    origins = np.vstack((np.zeros(2), diameter*.35*np.column_stack(
        (np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)))))
    if any(len(ray_hits(edited, final, basis[:, :2] @ xy, basis[:, 2])) for xy in origins):
        raise ValueError('Pore passage obstructed')
    if not np.array_equal(edited[np.setdiff1d(np.arange(len(pos)), rim)],
                          pos[np.setdiff1d(np.arange(len(pos)), rim)]):
        raise ValueError('A non-rim vertex moved')
    retained = int(np.isin(source_contacts, kept).all(axis=1).sum())
    return (edited, final, rim, kept, region, basis, diameter, z), retained, stats


def best_pore(pos, faces, flags, side, source_contacts):
    candidates = []
    for axis in axes_for(pos, faces, flags):
        try:
            candidate = pore_geometry(pos, faces, side, axis)
        except ValueError:
            continue
        edited, final, _, kept, *_ = candidate
        area, angle, edge = face_metrics(edited, final[len(kept):])
        if area.min() < 1e-7:
            continue
        removed_contacts = np.any(~np.isin(source_contacts, kept), axis=1).sum()
        # Prefer a patch away from existing contacts, with balanced triangles.
        key = (removed_contacts, -np.percentile(angle, 10), -angle.min(), edge.max())
        candidates.append((key, candidate))
    reasons = {}
    for _, candidate in sorted(candidates, key=lambda pair: pair[0])[:32]:
        try:
            return check_pore(pos, faces, source_contacts, candidate)
        except ValueError as exc:
            reasons[str(exc)] = reasons.get(str(exc), 0)+1
    raise ValueError(f'No valid rim in {len(candidates)} eligible locations. {reasons}')


def save_ply(path, pos, faces, ids, side, rim, region, comment):
    support = np.isin(np.arange(len(pos)), rim).astype(int)
    with path.open('w', encoding='ascii', newline='\n') as file:
        file.write(f"""ply
format ascii 1.0
comment coordinates in nanometers
comment leaflet 0 inner and 1 outer preserve the original labels
comment pore_support 1 marks a synthetic rim vertex
comment face region 0 inner 1 outer 2 pore patch
comment {comment}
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
""")
        np.savetxt(file, np.column_stack((pos, ids, side, support)),
                   fmt=['%.10f']*3+['%d']*3)
        np.savetxt(file, np.column_stack((np.full(len(faces), 3), faces, region)),
                   fmt='%d')
    with path.open(encoding='ascii') as file:
        for line in file:
            if line.strip() == 'end_header':
                break
        vertices = np.loadtxt(file, max_rows=len(pos))
        triangles = np.loadtxt(file, dtype=int)
    if not (np.allclose(vertices[:, :3], pos, atol=6e-11, rtol=0)
            and np.array_equal(vertices[:, 3:], np.column_stack((ids, side, support)))
            and np.array_equal(triangles[:, 1:4], faces)
            and np.array_equal(triangles[:, 4], region)):
        raise ValueError('PLY round-trip verification failed')


def section(triangles):
    result = []
    for t in triangles:
        ends = np.roll(t, -1, axis=0)
        mask = (t[:, 1] >= 0) != (ends[:, 1] >= 0)
        a, b = t[mask], ends[mask]
        if len(a) == 2:
            result.append((a + ((-a[:, 1]/(b[:, 1]-a[:, 1]))[:, None])*(b-a))[:, [0, 2]])
    return result


def plot_frame(path, name, pos, faces, side, result, before, retained):
    edited, final, rim, kept, region, basis, diameter, z = result
    local, current = pos @ basis, edited @ basis
    colors = ['#287ca0', '#de8739', '#853e9b']
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), layout='constrained')
    for ax, xyz, triangles, layers, title in [
            (axs[0], local, faces, side[faces[:, 0]], 'Intact bilayer'),
            (axs[1], current, final, region, 'Bilayer with pore')]:
        for layer, color in enumerate(colors):
            ax.add_collection(LineCollection(section(xyz[triangles[layers == layer]]),
                                             colors=color, linewidths=1.5))
        ax.set(xlim=(-6, 6), ylim=(z[0]-2, z[1]+2), title=title,
               xlabel='Across pore (nm)', ylabel='Along pore axis (nm)')
        ax.set_aspect('equal')
        ax.grid(alpha=.18)
    patch = current[final[len(kept):], :2]
    axs[2].add_collection(LineCollection(patch[:, [0, 1, 2, 0]],
                                        colors=colors[2], linewidths=.55, alpha=.5))
    axs[2].scatter(*current[rim, :2].T, s=9, c=colors[2])
    axs[2].add_patch(plt.Circle((0, 0), diameter/2, fill=False, color='#16292d', ls='--'))
    axs[2].set(xlim=(-5, 5), ylim=(-5, 5), title='View down the pore',
               xlabel='Local x (nm)', ylabel='Local y (nm)')
    axs[2].set_aspect('equal')
    fig.suptitle(f'{name}   |   Neck {diameter:.2f} nm   |   Contact pairs {before} to {retained}')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_table(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def ranked_frames(folder, stage):
    with (folder/'frame_qc.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    pairs = list(zip(rows[::2], rows[1::2]))
    ranked = []
    for a, b in pairs:
        assert a['layer'] == 'inner' and b['layer'] == 'outer' and a['frame'] == b['frame']
        frame = int(a['frame'])
        rank = (int(a['interlayer_contact_pairs']),
                max(float(x['maximum_edge_nm']) for x in (a, b)),
                sum(int(x['sharp_fold_faces']) for x in (a, b)))
        ranked.append((frame, rank))
    midpoint = (ranked[0][0]+ranked[-1][0])/2
    # Keep the first requested frame, and use separate temporal halves elsewhere.
    for index, subset in enumerate(([x for x in ranked if x[0] <= midpoint],
                                    [x for x in ranked if x[0] > midpoint])):
        ordered = sorted(subset, key=lambda x: (x[1], x[0]))
        if stage == STAGES[0] and index == 0:
            ordered.sort(key=lambda x: x[0] != 30)
        yield ordered[:8]


def summarize(out, rows):
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), layout='constrained', sharex=True)
    x = np.arange(len(rows))
    axs[0].bar(x-.18, [r['source_contact_pairs'] for r in rows], .36, label='Intact')
    axs[0].bar(x+.18, [r['retained_contact_pairs'] for r in rows], .36, label='With pore')
    axs[0].set(ylabel='Triangle contact pairs', yscale='symlog')
    axs[0].legend(loc='upper left')
    axs[1].bar(x, [r['neck_diameter_nm'] for r in rows], color='#853e9b')
    axs[1].set(ylabel='Clear neck (nm)')
    axs[2].bar(x, [r['area_change_percent'] for r in rows], color='#287ca0')
    axs[2].axhline(0, color='#40515d', lw=.8)
    axs[2].set(ylabel='Area change (%)', xticks=x,
               xticklabels=[f"{LABELS[STAGES.index(r['stage'])]}\n{r['frame']}" for r in rows],
               xlabel='Stage and zero-based frame index')
    fig.suptitle('50-node pore pilot | Geometry and inherited contacts')
    fig.savefig(out/'pilot_overview.png', dpi=180)
    plt.close(fig)


def run(archive, out, stages):
    out.mkdir(parents=True, exist_ok=True)
    rows, attempts, identities, transfer = [], [], [], []
    pilot = None
    for stage in stages:
        folder = archive/stage
        for group in ranked_frames(folder, stage):
            for frame, rank in group:
                try:
                    pos, faces, flags, ids, side, time = read_frame(folder, frame)
                    if len(np.unique(ids)) != 3549 or np.bincount(side).tolist() != [1430, 2119]:
                        raise ValueError('Unexpected original lipid IDs')
                    face_side = side[faces[:, 0]]
                    source = intersect(pos, faces, np.flatnonzero(face_side == 0),
                                       np.flatnonzero(face_side == 1))
                    result, retained, stats = best_pore(pos, faces, flags, side, source)
                except ValueError as exc:
                    attempts.append(dict(stage=stage, frame=frame, outcome=str(exc)))
                    continue
                edited, final, rim, kept, region, basis, diameter, z = result
                if pilot is None:
                    pilot = (ids[rim].copy(), stage, frame)
                else:
                    lookup = {resid: idx for idx, resid in enumerate(ids)}
                    fixed = np.array([lookup[resid] for resid in pilot[0]]).reshape(2, 25)
                    axis = (pos[fixed]/np.linalg.norm(pos[fixed], axis=2, keepdims=True)).mean((0, 1))
                    axis /= np.linalg.norm(axis)
                    try:
                        trial = pore_geometry(pos, faces, side, axis, fixed)
                        check_pore(pos, faces, source, trial)
                        reason = 'passes local checks after retriangulating the rim'
                    except ValueError as exc:
                        reason = str(exc)
                    transfer.append(dict(stage=stage, frame=frame, pilot_stage=pilot[1],
                                         pilot_frame=pilot[2], outcome=reason))
                status = 'clean_pilot' if len(source) == 0 else 'diagnostic_inherited_contact'
                path = out/status/stage
                path.mkdir(parents=True, exist_ok=True)
                name = f'frame_{frame:05d}'
                save_ply(path/(name+'_intact.ply'), pos, faces, ids, side, [], face_side,
                         f'{stage} {frame} original fixed-label geometry')
                save_ply(path/(name+'_pore50.ply'), edited, final, ids, side, rim, region,
                         f'{stage} {frame} synthetic geometry {status}')
                plot_frame(path/(name+'_comparison.png'), f'{stage}, frame {frame}',
                           pos, faces, side, result, len(source), retained)
                area0, _, _ = face_metrics(pos, faces)
                area1, angle1, edge1 = face_metrics(edited, final)
                rows.append(dict(stage=stage, frame=frame, time_ps=time, status=status,
                                 vertices=stats['vertices'], faces=stats['triangles'],
                                 components=stats['connected_components'],
                                 boundary_edges=stats['boundary_edges'],
                                 nonmanifold_edges=stats['nonmanifold_edges'],
                                 euler=stats['euler_characteristic'], rim_nodes=len(rim),
                                 original_contact_pairs_csv=rank[0], source_contact_pairs=len(source),
                                 retained_contact_pairs=retained, new_contact_pairs=0,
                                 neck_diameter_nm=round(diameter, 5),
                                 area_change_percent=round(100*(area1.sum()/area0.sum()-1), 5),
                                 rim_min_angle_deg=round(angle1[len(kept):].min(), 4),
                                 rim_max_edge_nm=round(edge1[len(kept):].max(), 5),
                                 retained_faces=len(kept), clear_passage_rays=9,
                                 max_rim_node_movement_nm=round(np.linalg.norm(
                                     edited[rim]-pos[rim], axis=1).max(), 5),
                                 pore_axis_x=basis[0, 2], pore_axis_y=basis[1, 2],
                                 pore_axis_z=basis[2, 2],
                                 ply=str((path/(name+'_pore50.ply')).relative_to(out))))
                identities.extend(dict(stage=stage, frame=frame, resid=int(ids[i]),
                                       original_leaflet=int(side[i])) for i in rim)
                attempts.append(dict(stage=stage, frame=frame, outcome=status))
                print(stage, frame, status, 'contacts', len(source), '->', retained, flush=True)
                break
    write_table(out/'pilot_qc.csv', rows)
    write_table(out/'frame_selection.csv', attempts)
    write_table(out/'rim_lipid_ids.csv', identities)
    write_table(out/'pilot_rim_id_transfer.csv', transfer)
    if rows:
        summarize(out, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new or empty output directory')
    run(args.archive, args.output, args.stages)
