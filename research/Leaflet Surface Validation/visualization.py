import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


COLORS = {0: '#2478b4', 1: '#d87926', -1: '#888888'}


def plot_diagnostic(sample, labels, local_cosine, scan, plateau, chosen, path):
    heads, tails = sample['head_nm'], sample['tail_nm']
    unknown = sample['baseline_labels'] < 0
    disputed = unknown | ((labels >= 0) & (labels != sample['orientation_labels']))
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(2, 2, 1, projection='3d')
    for label, title in [(0, 'Candidate inner'), (1, 'Candidate outer'), (-1, 'Other components')]:
        part = heads[labels == label]
        if len(part):
            ax.scatter(*part.T, s=2, alpha=.25, color=COLORS[label], label=title)
    if unknown.any():
        ax.scatter(*heads[unknown].T, s=7, alpha=.8, color='#9d258f', label='Original uncertain')
    ax.set(title='3D headgroups at {:.1f} nm cutoff{}'.format(
        scan[chosen]['cutoff_nm'], '' if plateau else ' — NOT accepted'),
           xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)')
    ax.set_box_aspect((1, 1, 1))
    ax.legend(fontsize=7, loc='upper left')
    ax.view_init(elev=22, azim=35)
    ax = fig.add_subplot(2, 2, 2, projection='3d')
    ids = np.flatnonzero(disputed)
    if not len(ids):
        ids = np.array([0])
    # Show the densest disputed patch, not a visually selected favorable case.
    tree = cKDTree(heads[ids])
    counts = tree.query_ball_point(heads[ids], 2., return_length=True)
    seed = ids[int(np.argmax(counts))]
    nearby = np.linalg.norm(heads - heads[seed], axis=1) < 2.5
    for label in [0, 1, -1]:
        keep = nearby & (labels == label)
        ax.scatter(*heads[keep].T, s=12, alpha=.6, color=COLORS[label])
    arrows = np.flatnonzero(nearby & disputed)
    arrows = arrows[::max(1, int(np.ceil(len(arrows) / 60)))]
    if len(arrows):
        direction = heads[arrows] - tails[arrows]
        ax.quiver(*tails[arrows].T, *direction.T, color='#167f41',
                  normalize=False, arrow_length_ratio=.2, linewidth=.8)
        ax.scatter(*heads[arrows].T, s=20, color='#9d258f')
    ax.set(title='Disputed patch near resid {}: tail → head'.format(int(sample['resids'][seed])),
           xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)')
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=45)
    ax = fig.add_subplot(2, 2, 3)
    for label in [0, 1, -1]:
        keep = labels == label
        ax.scatter(sample['radius_nm'][keep], sample['cosine'][keep], s=5,
                   alpha=.35, color=COLORS[label])
    ax.axvline(float(sample['radial_threshold_nm']), ls='--', color='black', label='Original radial split')
    ax.axhline(0, color='black', lw=.7)
    ax.set(xlabel='PO4 radius from center (nm)', ylabel='Global tail-to-head direction cosine',
           title='Graph colors compared with global radius/direction')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    ax = fig.add_subplot(2, 2, 4)
    x = [r['cutoff_nm'] for r in scan]
    ax.plot(x, [r['largest_component'] for r in scan], 'o-', label='Largest component')
    ax.plot(x, [r['second_component'] for r in scan], 'o-', label='Second component')
    ax.plot(x, [r['outside_two_candidates'] for r in scan], 'o-', label='Outside two candidates')
    if plateau:
        ax.axvspan(x[plateau[0]], x[plateau[-1]], alpha=.15, color='green', label='Stable plateau')
    ax.set(xlabel='Headgroup connection cutoff (nm)', ylabel='Lipids', title='All cutoffs retained, including failed splits')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.suptitle('{} — frame {} — {:.3f} ps | {} original uncertain | diagnostic only'.format(
        str(sample['stage']), int(sample['frame']), float(sample['time_ps']), int(unknown.sum())), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .97])
    fig.savefig(path, dpi=135)
    plt.close(fig)


def plot_summary(rows, path):
    labels = [r['stage'].replace('step', '').replace('_equilibration', ' eq').replace('_production', ' prod')
              + ':' + str(r['frame']) for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.barh(y + .18, [r['baseline_uncertain'] for r in rows], height=.35,
            color='#888888', label='Original uncertain cases')
    ax.barh(y - .18, [r['uncertain_with_graph_and_local_direction_support'] for r in rows], height=.35,
            color='#2478b4', label='With stable graph + local direction support')
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel='Lipids in the selected snapshot', title='Selected-frame diagnostic: supporting evidence is not physical ground truth')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
