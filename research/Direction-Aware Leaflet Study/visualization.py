import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_frame(sample, original, distance, aware, path, aware_title='Direction-aware + local checks'):
    fig = plt.figure(figsize=(15, 5))
    heads = sample['head_nm']
    for j, (labels, title) in enumerate([(original, 'Original radius + direction'),
                                        (distance, 'Distance-only ensemble'),
                                        (aware, aware_title)]):
        ax = fig.add_subplot(1, 3, j + 1, projection='3d')
        for value, color, name in [(0, '#2478b4', 'Inner'), (1, '#d87926', 'Outer'), (-1, '#9d258f', 'Unresolved')]:
            points = heads[labels == value]
            ax.scatter(*points.T, s=3 if value >= 0 else 10,
                       alpha=.3 if value >= 0 else .9, color=color,
                       label='{}: {}'.format(name, len(points)))
        ax.set(title=title, xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)')
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=35)
        ax.legend(fontsize=7, loc='upper left')
    fig.suptitle('{} frame {} | supported labels are provisional'.format(str(sample['stage']), int(sample['frame'])))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(rows, path):
    rows = [r for r in rows if r['split'] != 'temporal_probe']
    names = [r['stage'].replace('step', '').replace('_equilibration', ' eq').replace('_production', ' prod')
             + ':' + str(r['frame']) + (' *' if r['split'].startswith('heldout') else '') for r in rows]
    fig, ax = plt.subplots(figsize=(13, 12))
    y = np.arange(len(rows))
    ax.barh(y + .18, [r['distance_unresolved'] for r in rows], height=.35, label='Distance only', color='#888888')
    ax.barh(y - .18, [r['aware_unresolved'] for r in rows], height=.35, label='Direction-aware + local checks', color='#2478b4')
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set(xlabel='Unresolved lipids per snapshot (all 3,549 retained)',
           title='Coverage comparison; * additional holdout frame; fewer unresolved does not prove accuracy')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_temporal(block, summaries, name, center, path):
    rows = [next(r for r in summaries if r['stage'] == name and r['frame'] == f)
            for f in range(center - 2, center + 3)]
    times = [r['time_ps'] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, title, color in [(0, 'Supported inner', '#2478b4'), (1, 'Supported outer', '#d87926'), (-1, 'Unresolved', '#9d258f')]:
        ax.plot(times, (block == label).sum(1), 'o-', color=color, label=title)
    ax.set(xlabel='Actual stage-local time (ps)', ylabel='Lipids',
           title='{} frames {}–{}; no temporal labels forced'.format(name, center-2, center+2))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
