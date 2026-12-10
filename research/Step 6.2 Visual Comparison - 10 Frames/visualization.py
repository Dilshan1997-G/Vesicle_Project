import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


BLUE, ORANGE, GRAY, PURPLE, GREEN = '#2478b4', '#d87926', '#9b9b9b', '#a12190', '#198145'


def cloud(ax, heads, labels, title, limit):
    for value, color, name in [(0, BLUE, 'Inner'), (1, ORANGE, 'Outer'), (-1, GRAY, 'Weak / unavailable')]:
        keep = labels == value
        if keep.any():
            ax.scatter(*heads[keep].T, s=3, alpha=.3, color=color,
                       label='{}: {}'.format(name, int(keep.sum())))
    ax.scatter(0, 0, 0, color='black', marker='*', s=35, label='Frame PO4 center')
    ax.set(title=title, xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)',
           xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=35)
    ax.legend(fontsize=7, loc='upper left')


def arrow_subset(indices, maximum):
    return indices[::max(1, int(np.ceil(len(indices)/maximum)))]


def plot_frame(row, heads, directions, result, resids, limit, path):
    fig = plt.figure(figsize=(19, 13))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, .24], hspace=.30, wspace=.22)
    radius, cosine, threshold = result['radius'], result['cosine'], row['candidate_radius_threshold_nm']
    ax = fig.add_subplot(grid[0, 0])
    h = result['histogram']
    width = row['hist_bin_width_nm']
    ax.bar(h['centers'], h['counts'], width=width, color='#aecddd', alpha=.7, label='Raw lipid counts')
    ax.plot(h['centers'], h['smooth'], color=BLUE, label='Light smoothing')
    if result['candidate_available']:
        ax.axvline(threshold, color=PURPLE, ls='--', label='Candidate {:.3f} nm'.format(threshold))
        ax.axvspan(threshold-.15, threshold+.15, color=PURPLE, alpha=.1, label='+/-0.15 nm review band')
        ax.plot([result['candidate']['inner_peak_nm'], result['candidate']['outer_peak_nm']],
                np.interp([result['candidate']['inner_peak_nm'], result['candidate']['outer_peak_nm']], h['centers'], h['smooth']),
                'o', color='black', ms=4, label='Selected peaks')
    else:
        ax.text(.5, .8, 'No two-peak candidate\nRadius split unavailable', ha='center', transform=ax.transAxes, color=PURPLE)
    ax.set(title='Radius distribution: candidate only', xlabel='PO4 radius from this frame center (nm)',
           ylabel='Lipids per {:.2f} nm bin'.format(width))
    ax.legend(fontsize=7)
    ax.grid(alpha=.15)
    cloud(fig.add_subplot(grid[0, 1], projection='3d'), heads, result['radial'],
          'Radius-only candidate layers', limit)
    cloud(fig.add_subplot(grid[0, 2], projection='3d'), heads, result['direction'],
          'Direction-only layers (|cosine| >= 0.2)', limit)
    ax = fig.add_subplot(grid[1, 0], projection='3d')
    ax.scatter(*heads.T, s=2, color=GRAY, alpha=.12)
    mismatch = result['mismatch']
    if mismatch.any():
        ax.scatter(*heads[mismatch].T, s=12, color=PURPLE, alpha=.9, label='Mismatch: {}'.format(int(mismatch.sum())))
        arrows = arrow_subset(np.flatnonzero(mismatch), 40)
        tails = heads[arrows]-directions[arrows]
        ax.quiver(*tails.T, *directions[arrows].T, color=GREEN,
                  normalize=False, arrow_length_ratio=.2, linewidth=.7, label='Tail → head (up to 40)')
    if result['weak'].any():
        ax.scatter(*heads[result['weak']].T, s=8, color='black', alpha=.6, label='Weak direction')
    ax.set(title='Mismatch map + actual direction arrows' if result['candidate_available'] else 'Mismatch unavailable: no radius candidate',
           xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)',
           xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=35)
    if mismatch.any() or result['weak'].any():
        ax.legend(fontsize=7, loc='upper left')
    ax = fig.add_subplot(grid[1, 1])
    for value, color, title in [(0, BLUE, 'Radius inner'), (1, ORANGE, 'Radius outer'), (-1, GRAY, 'Radius unavailable')]:
        keep = (result['radial'] == value) & ~mismatch
        if keep.any():
            ax.scatter(radius[keep], cosine[keep], s=5, alpha=.3, color=color, label=title)
    if mismatch.any():
        ax.scatter(radius[mismatch], cosine[mismatch], s=10, alpha=.8, color=PURPLE, label='Opposite labels')
    if result['candidate_available']:
        ax.axvline(threshold, color='black', ls='--', lw=.8)
    ax.axhspan(-.2, .2, color=GRAY, alpha=.12, label='Weak direction band')
    ax.axhline(0, color='black', lw=.6)
    ax.set(title='Where radius and direction disagree', xlabel='Radius (nm)', ylabel='Tail-to-head radial cosine', ylim=(-1.08, 1.08))
    ax.legend(fontsize=7)
    ax.grid(alpha=.15)
    ax = fig.add_subplot(grid[1, 2], projection='3d')
    candidates = np.flatnonzero(mismatch if mismatch.any() else result['weak'])
    if not len(candidates):
        candidates = np.array([0])
    density = cKDTree(heads[candidates]).query_ball_point(heads[candidates], 2., return_length=True)
    seed = candidates[int(np.argmax(density))]
    nearby = np.linalg.norm(heads-heads[seed], axis=1) < 2.5
    for label, color in [(0, BLUE), (1, ORANGE), (-1, GRAY)]:
        keep = nearby & (result['radial'] == label)
        if keep.any():
            ax.scatter(*heads[keep].T, s=12, alpha=.5, color=color)
    highlight = nearby & (mismatch if mismatch.any() else result['weak'])
    ax.scatter(*heads[highlight].T, s=22, color=PURPLE, alpha=.9)
    arrows = arrow_subset(np.flatnonzero(highlight), 35)
    if len(arrows):
        ax.quiver(*(heads[arrows]-directions[arrows]).T, *directions[arrows].T,
                  color=GREEN, normalize=False, arrow_length_ratio=.2, linewidth=.9)
    ax.set(title='Magnified patch near resid {}'.format(int(resids[seed])),
           xlabel='x (nm)', ylabel='y (nm)', zlabel='z (nm)')
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=45)
    table_ax = fig.add_subplot(grid[2, :])
    table_ax.axis('off')
    names = ['Total', 'Radius inner*', 'Radius outer*', 'Direction inner', 'Direction outer', 'Weak direction', 'Mismatch*', 'Candidate radius*']
    number = lambda x: str(x) if x != '' else 'N/A'
    values = [row['total_lipids'], number(row['radius_inner']), number(row['radius_outer']),
              row['direction_inner'], row['direction_outer'], row['weak_direction'], number(row['mismatch']),
              '{:.3f} nm'.format(threshold) if np.isfinite(threshold) else 'N/A']
    table = table_ax.table(cellText=[values], colLabels=names, loc='upper center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor('#e5edf2')
    means = ['R-inner {:.3f}'.format(row['mean_radius_radius_inner_nm']),
             'R-outer {:.3f}'.format(row['mean_radius_radius_outer_nm']),
             'D-inner {:.3f}'.format(row['mean_radius_direction_inner_nm']),
             'D-outer {:.3f}'.format(row['mean_radius_direction_outer_nm'])]
    table_ax.text(.5, .23, 'Mean radii (nm): '+ ' | '.join(means), ha='center', fontsize=10, transform=table_ax.transAxes)
    table_ax.text(.5, -.12, '*Illustrative candidate only; full-frame valley test failed. Mismatch is a subset, not an extra lipid category.\n'
                  'Blue = inner; orange = outer; magenta = mismatch; gray/black = weak or unavailable; green = tail-to-head arrows.',
                  ha='center', fontsize=10, transform=table_ax.transAxes)
    fig.suptitle('Step 6.2 — frame {} — {:.1f} ps | Radius/direction comparison, not final leaflet assignments'.format(row['frame'], row['time_ps']), fontsize=17, y=.985)
    fig.subplots_adjust(left=.035, right=.985, top=.93, bottom=.07)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overview(snapshots, path):
    fig, axes = plt.subplots(5, 2, figsize=(14, 20))
    for ax, (row, heads, directions, result, ids) in zip(axes.flat, snapshots):
        h = result['histogram']
        ax.bar(h['centers'], h['counts'], width=row['hist_bin_width_nm'], color='#aecddd', alpha=.7)
        ax.plot(h['centers'], h['smooth'], color=BLUE)
        threshold = row['candidate_radius_threshold_nm']
        if np.isfinite(threshold):
            ax.axvline(threshold, color=PURPLE, ls='--')
            label = 'candidate {:.3f} nm; mismatch {}'.format(threshold, row['mismatch'])
        else:
            label = 'no two-peak candidate; mismatch unavailable'
        ax.set(title='Frame {} | {}'.format(row['frame'], label),
               xlabel='Radius (nm)', ylabel='Lipids / bin')
        ax.grid(alpha=.15)
    fig.suptitle('Step 6.2: ten individual distributions — thresholds shown are provisional', fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, .97])
    fig.savefig(path, dpi=140)
    plt.close(fig)
