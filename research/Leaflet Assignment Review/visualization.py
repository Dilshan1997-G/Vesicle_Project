import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_results(rows, output):
    stages = list(dict.fromkeys(r['stage'] for r in rows))
    fig, axes = plt.subplots(len(stages), 1, figsize=(12, 2 * len(stages)), squeeze=False)
    for ax, stage in zip(axes[:, 0], stages):
        part = [r for r in rows if r['stage'] == stage]
        ax.plot([r['frame'] for r in part], [r['original_uncertain'] for r in part], label='Original uncertainty', color='#777777', lw=.7)
        ax.plot([r['frame'] for r in part], [r['remaining_uncertain'] for r in part], label='Still unresolved', color='#166c9c', lw=.7)
        ax.set(title=stage, xlabel='Saved frame within stage', ylabel='Lipids')
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / 'plots' / 'uncertainty_by_stage.png', dpi=130)
    plt.close(fig)
