import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_frame(sample, cog, com, row, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, result, title in zip(axes[:2], [cog, com], ['PO4 center of geometry', 'All-DLPC-bead center of mass']):
        h = result['histograms'][2]  # 0.15 nm bins, 0.10 nm smoothing
        ax.bar(h['centers'], h['counts'], width=.15, color='#a9c9dd', alpha=.7, label='Raw counts')
        ax.plot(h['centers'], h['smooth'], color='#2463a6', lw=1.5, label='Lightly smoothed')
        for threshold in result['thresholds']:
            ax.axvline(threshold, color='#9d258f', alpha=.25, lw=.8)
        if result['valid_settings']:
            ax.axvline(result['threshold'], color='#9d258f', ls='--',
                       label='Valley median{}'.format(' (accepted)' if result['usable'] else ' (not accepted)'))
        ax.axvline(float(sample['old_midpoint_threshold_nm']), color='#d87926', ls=':', label='Earlier group-mean midpoint')
        ax.set(title='{}\nclear valley: {}, {} / 6 settings'.format(title, result['usable'], result['valid_settings']),
               xlabel='PO4 radius from this center (nm)', ylabel='Lipids per 0.15 nm bin')
        ax.legend(fontsize=7)
        ax.grid(alpha=.15)
    ax = axes[2]
    for label, color, title in [(0, '#2478b4', 'Inner'), (1, '#d87926', 'Outer'), (-1, '#9d258f', 'Undefined')]:
        keep = cog['labels'] == label
        ax.scatter(cog['radius'][keep], cog['cosine'][keep], s=5, alpha=.35,
                   color=color, label='{}: {}'.format(title, int(keep.sum())))
    ax.axhline(0, color='black', lw=.7)
    if cog['valid_settings']:
        ax.axvline(cog['threshold'], color='black', ls='--')
    ax.set(xlabel='Radius from primary PO4 center (nm)', ylabel='Tail-to-head radial cosine',
           title='Combined radius + direction labels\nprovisional; all lipid IDs retained')
    ax.legend(fontsize=8)
    ax.grid(alpha=.15)
    fig.suptitle('{} frame {} | centers differ {:.4f} nm | 3,549 lipids'.format(
        str(sample['stage']), int(sample['frame']), row['center_difference_nm']))
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_summary(rows, path):
    names = [r['stage'].replace('step', '').replace('_equilibration', ' eq').replace('_production', ' prod')
             + ':' + str(r['frame']) for r in rows]
    fig, ax = plt.subplots(figsize=(13, 15))
    y = np.arange(len(rows))
    ax.barh(y+.18, [r['po4_cog_undefined'] for r in rows], height=.35, label='PO4 center', color='#2478b4')
    ax.barh(y-.18, [r['lipid_com_undefined'] for r in rows], height=.35, label='Lipid mass center', color='#d87926')
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set(xlabel='Undefined lipids; 3,549 means no accepted separation', title='Actual histogram valley + direction: selected-frame diagnostic')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
