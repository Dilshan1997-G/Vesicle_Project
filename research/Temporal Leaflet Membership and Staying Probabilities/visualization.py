"""Simple one-axis figures and a small table."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_track(stage, resid, time, outer, lower, upper, mismatch, fraction, labels, path):
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=150)
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.29)
    ax.plot(time, 1-outer, color='#2478b4', lw=1.5, label='Inner model probability')
    ax.plot(time, outer, color='#d87926', lw=1.5, label='Outer model probability')
    ax.fill_between(time, lower, upper, color='#d87926', alpha=.2, label='Outer: prior sensitivity')
    ax.scatter(time[mismatch], outer[mismatch], color='#aa168f', s=12, zorder=4, label='Mismatch observations')
    ax.set(xlabel='Stage-local time (ns)', ylabel='Estimated membership probability', ylim=(-.04, 1.04))
    ax.grid(alpha=.18)
    ax.legend(loc='best', fontsize=8)
    fig.suptitle(f'{stage} | lipid resid {resid}\nExploratory model estimates', fontsize=13)
    table_ax = fig.add_axes([.09, .105, .88, .09])
    table_ax.axis('off')
    count = int(mismatch.sum())
    values = [len(time), count, int((mismatch & (labels == 0)).sum()),
              int((mismatch & (labels == 1)).sum()), int((mismatch & (labels < 0)).sum())]
    table = table_ax.table(cellText=[values], colLabels=['Frames', 'Mismatch', 'Candidate inner', 'Candidate outer', 'Unresolved'], cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    fig.text(.5, .035, 'Model probabilities are not calibrated physical certainty. Purple points are lipid-frame observations.', ha='center', fontsize=9)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def plot_staying(stage, rows, path):
    selected = [r for r in rows if r['evidence'] == 'strict_previous_radius_direction'
                and r['status'] == 'available' and r['observed_persistence'] != '']
    fig, ax = plt.subplots(figsize=(10, 7.4), dpi=150)
    fig.subplots_adjust(left=.11, right=.96, top=.81, bottom=.41)
    for name, color in [('inner', '#2478b4'), ('outer', '#d87926')]:
        data = [r for r in selected if r['leaflet'] == name]
        if data:
            ax.plot([r['actual_lag_ns'] for r in data], [r['observed_persistence'] for r in data],
                    'o-', c=color, label=name.title())
    ax.set_xscale('log')
    ax.set(xlabel='Lag time (ns)', ylabel='Observed label persistence', ylim=(0, 1.03))
    ax.grid(alpha=.2)
    if selected:
        ax.legend()
    else:
        ax.text(.5, .5, 'No evaluable strict-label windows\nProbability unavailable', transform=ax.transAxes, ha='center')
    fig.suptitle(stage+'\nStaying proxy: unchanged strict labels at every saved snapshot', fontsize=12)
    table_rows = []
    for lag in sorted(set(r['requested_lag_ns'] for r in selected)):
        pair = {r['leaflet']: r for r in selected if r['requested_lag_ns'] == lag}
        values = [f'{lag:g}']
        for name in ['inner', 'outer']:
            values.append(f"{100*pair[name]['observed_persistence']:.3f}%" if name in pair else 'N/A')
        for name in ['inner', 'outer']:
            values.append(f"{100*pair[name]['path_coverage']:.1f}%" if name in pair else 'N/A')
        table_rows.append(values)
    if not table_rows:
        table_rows = [['N/A', 'N/A', 'N/A', 'N/A', 'N/A']]
    table_ax = fig.add_axes([.07, .105, .9, .20])
    table_ax.axis('off')
    table = table_ax.table(cellText=table_rows,
        colLabels=['Lag (ns)', 'Inner staying', 'Outer staying', 'Inner coverage', 'Outer coverage'],
        cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    fig.text(.5, .065, 'Coverage: fraction of starting opportunities with every saved label evaluable.', ha='center', fontsize=9)
    fig.text(.5, .035, 'Observed label persistence; unknown windows excluded. Not a measured physical flip-flop rate.', ha='center', fontsize=9)
    fig.savefig(path, facecolor='white')
    plt.close(fig)
