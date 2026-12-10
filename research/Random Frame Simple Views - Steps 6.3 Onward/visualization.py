"""One vesicle view and one count table, with no diagnostic panels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_frame(heads, groups, row, limit, path):
    fig = plt.figure(figsize=(10, 10), dpi=170)
    ax = fig.add_axes([.05, .23, .90, .69], projection='3d')
    # All heads are displayed. Smaller translucent agreement points leave
    # mismatch/weak markers visible; camera and limits are fixed per stage.
    for group, color, name, size, alpha in [
        (1, '#d87926', 'Outer', 5, .35), (0, '#2478b4', 'Inner', 6, .60),
        (3, '#777777', 'Weak / unavailable', 16, .95),
        (2, '#aa168f', 'Mismatch', 20, 1.0)]:
        xyz = heads[groups == group]
        ax.scatter(*xyz.T, c=color, s=size, alpha=alpha, label=name, depthshade=False)
    for setter in [ax.set_xlim, ax.set_ylim, ax.set_zlim]:
        setter(-limit, limit)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=35)
    ax.set_xlabel('x (nm)')
    ax.set_ylabel('y (nm)')
    ax.set_zlabel('z (nm)')
    ax.legend(loc='upper left', fontsize=10, frameon=False)
    fig.suptitle(f"{row['stage']}\nFrame {row['frame']} | {row['time_ps']:g} ps", fontsize=16, y=.97)
    table_ax = fig.add_axes([.055, .115, .89, .085])
    table_ax.axis('off')
    values = [row[k] for k in ['total', 'inner_agreement', 'outer_agreement', 'mismatch', 'weak_or_unavailable']]
    table = table_ax.table(cellText=[values], colLabels=['Total', 'Inner*', 'Outer*', 'Mismatch', 'Weak / N/A'],
                           cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.8)
    threshold = row['candidate_radius_nm']
    threshold_text = f'{threshold:.3f} nm' if np.isfinite(threshold) else 'unavailable'
    status = 'passed' if row['previous_full_valley_pass'] else 'failed'
    fig.text(.5, .089, '*Inner/outer: candidate radius and strong direction agree.', ha='center', fontsize=10)
    fig.text(.5, .067, 'Inner + outer + mismatch + weak/N/A = total. Candidate labels, not final assignments.', ha='center', fontsize=9)
    fig.text(.5, .041, f'Candidate radius: {threshold_text} | Earlier full-valley test: {status}', ha='center', fontsize=10)
    fig.savefig(path, facecolor='white')
    plt.close(fig)
