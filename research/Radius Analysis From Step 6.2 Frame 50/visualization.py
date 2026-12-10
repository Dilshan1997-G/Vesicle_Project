import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_arrays(arrays, row, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for j, prefix in enumerate(['po4_cog', 'lipid_com']):
        bins = int(arrays['hist_bins'][j, 2])
        x = arrays['hist_start_nm'][j, 2] + (np.arange(bins)+.5)*.15
        axes[j].bar(x, arrays['hist_counts'][j, 2, :bins], width=.15, alpha=.65,
                    color='#a9c9dd', label='Raw counts')
        axes[j].plot(x, arrays['hist_smooth'][j, 2, :bins], color='#2463a6', label='Light smoothing')
        if np.isfinite(float(row[prefix+'_threshold_nm'])):
            axes[j].axvline(float(row[prefix+'_threshold_nm']), color='#9d258f', ls='--', label='Valley median')
        axes[j].set(title='{} | accepted: {}'.format(prefix, row[prefix+'_clear_valley']),
                    xlabel='PO4 radius (nm)', ylabel='Lipids per 0.15 nm bin')
        axes[j].legend(fontsize=8)
        axes[j].grid(alpha=.15)
    for label, color, title in [(0, '#2478b4', 'Inner'), (1, '#d87926', 'Outer'), (-1, '#9d258f', 'Undefined')]:
        mask = arrays['labels'][0] == label
        axes[2].scatter(arrays['radii_nm'][0, mask], arrays['cosines'][0, mask],
                        s=4, alpha=.4, color=color, label='{} {}'.format(title, int(mask.sum())))
    axes[2].set(xlabel='Radius from primary center (nm)', ylabel='Direction cosine', title='Combined provisional labels')
    axes[2].legend(fontsize=8)
    axes[2].axhline(0, color='black', lw=.5)
    fig.suptitle('{} frame {} | 3,549 lipids'.format(row['stage'], row['frame']))
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(path, dpi=125)
    plt.close(fig)


def plot_summary(rows, stages, path):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [1, 1.7, .35]})
    y = np.arange(len(stages))
    axes[0].barh(y+.17, [float(s['po4_cog_clear_valley_percent']) for s in stages], height=.34, label='PO4 center')
    axes[0].barh(y-.17, [float(s['lipid_com_clear_valley_percent']) for s in stages], height=.34, label='Lipid mass center')
    axes[0].set_yticks(y, [s['stage'].replace('step', '') for s in stages], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set(xlabel='Frames passing the stated valley criteria (%)', xlim=(0, 105))
    axes[0].legend(loc='lower right')
    x = np.arange(len(rows))
    accepted = np.array([str(r['po4_cog_clear_valley']).lower() == 'true' for r in rows])
    undefined = np.array([int(r['po4_cog_undefined']) for r in rows], dtype=float)
    undefined[~accepted] = np.nan
    axes[1].plot(x, undefined, lw=.5, color='#9d258f')
    axes[2].scatter(x[~accepted], np.zeros((~accepted).sum()), marker='|', s=30, color='#b33c34')
    start = 0
    for stage in stages:
        axes[1].axvline(start, ls='--', color='black', alpha=.2, lw=.5)
        axes[2].axvline(start, ls='--', color='black', alpha=.2, lw=.5)
        start += int(stage['frames'])
    axes[1].set(ylabel='Undefined lipids on accepted frames', title='Rejected frames are shown separately below; they do not imply lipid loss')
    axes[2].set(xlabel='Selected stage-ordered frame index (not continuous time)', ylabel='Rejected\nframes', yticks=[], ylim=(-1, 1))
    for ax in axes:
        ax.grid(alpha=.15)
    fig.suptitle('Radius + direction study from step 6.2 source frame index 50')
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(path, dpi=150)
    plt.close(fig)
