"""Review two separate mesh panels with the same camera and scale."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_meshes(stage, frame, meshes, qc_rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), dpi=150, subplot_kw={'projection': '3d'})
    fig.subplots_adjust(left=.025, right=.975, top=.86, bottom=.23, wspace=.05)
    limit = 1.03*max(np.abs(vertices).max() for vertices, _, _, _ in meshes)
    review_direction = None
    for flag in [16, 8, 2, 1]:
        for vertices, faces, flags, _ in meshes:
            selected = np.flatnonzero(flags & flag)
            if len(selected):
                review_direction = vertices[faces[selected[0]]].mean(axis=0)
                break
        if review_direction is not None:
            break
    azim, elev = 40, 20
    if review_direction is not None:
        x, y, z = review_direction
        azim = np.degrees(np.arctan2(y, x))
        elev = np.degrees(np.arctan2(z, np.hypot(x, y)))
    highlight = [(1, '#d4ac19', 'Skinny'), (4, '#6e787f', 'Steep'),
                 (2, '#b73f2e', 'Long edge'), (8, '#7851a2', 'Sharp fold'), (16, '#df1475', 'Layer contact')]
    for ax, mesh, row, base in zip(axes, meshes, qc_rows, ['#72a8d2', '#edaf70']):
        vertices, faces, flags, _ = mesh
        colors = np.full(len(faces), base, dtype='<U7')
        for bit, color, _ in highlight:
            colors[(flags & bit) != 0] = color
        ax.add_collection3d(Poly3DCollection(vertices[faces], facecolor=colors,
                            edgecolor=(.12, .15, .19, .25), linewidth=.18))
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), title=row['layer'].title())
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type('ortho')
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(f'{stage} · frame {frame}\n{qc_rows[0]["nesting_status"].replace("_", " ").capitalize()}', fontsize=15)
    fig.legend(handles=[Patch(color=color, label=label) for _, color, label in highlight],
               loc='lower center', bbox_to_anchor=(.5, .15), ncol=5, frameon=False, fontsize=9)
    table_ax = fig.add_axes([.07, .035, .86, .105])
    table_ax.axis('off')
    keys = ['layer', 'vertices', 'faces', 'skinny_faces', 'long_edge_faces', 'steep_faces', 'sharp_fold_faces', 'interlayer_contact_faces']
    table = table_ax.table(cellText=[[row[k] for k in keys] for row in qc_rows],
        colLabels=['Layer', 'Vertices', 'Triangles', 'Skinny', 'Long edge', 'Steep', 'Sharp fold', 'Contact'],
        cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    fig.savefig(path, facecolor='white')
    plt.close(fig)
