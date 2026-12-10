"""Learning curves, regression diagnostics, and held-out reconstruction exports."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.dataset import csv_rows,write_csv
from utils.export import export_reconstructions


NAMES=('energy_only','joint')
LABELS=('Energy only','Joint')
COLORS=('#28799e','#a45166')


def column(rows,key):
    return np.array([float(r[key]) for r in rows])


def save(fig,path):
    fig.savefig(path,dpi=160)
    plt.close(fig)


def learning_curves(output,figures,metrics):
    fig,axs=plt.subplots(2,3,figsize=(12,6.7),layout='constrained')
    for i,name in enumerate(NAMES):
        rows=csv_rows(output/name/'history.csv')
        epoch=column(rows,'epoch')
        fields=['loss','energy_rmse_kBT','learning_rate' if i==0 else 'position_rmse_nm']
        titles=['Objective','Energy RMSE ($k_BT$)','Learning rate' if i==0 else 'Position RMSE (nm)']
        for ax,field,title in zip(axs[i],fields,titles):
            if field=='learning_rate':
                ax.step(epoch,column(rows,field),where='post',color=COLORS[i])
                ax.set_yscale('log')
            else:
                for split,color in zip(('train','validation'),('#427e9a','#cf7a37')):
                    ax.plot(epoch,column(rows,f'{split}_{field}'),label=split.capitalize(),color=color)
                ax.legend(frameon=False)
            ax.axvline(metrics[name]['best_epoch'],color='#405465',ls=':',lw=1)
            ax.axvline(45,color='#9d7b49',ls='--',lw=.8)
            ax.axvline(500,color='#658472',ls='--',lw=.8)
            ax.set(xlabel='Epoch',title=f'{LABELS[i]} · {title}')
            ax.grid(alpha=.16)
    fig.suptitle('Learning curves | Dashed: epochs 45 and 500   ·   Dotted: best validation checkpoint')
    save(fig,figures/'learning_curves.png')

    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,(ax,name) in enumerate(zip(axs,NAMES)):
        rows=csv_rows(output/name/'history.csv')[44:]
        for split,color in zip(('train','validation'),('#427e9a','#cf7a37')):
            ax.plot(column(rows,'epoch'),column(rows,f'{split}_loss'),
                    label=split.capitalize(),color=color,lw=.9)
        ax.axvline(metrics[name]['best_epoch'],color='#405465',ls=':',lw=1)
        ax.axvline(500,color='#658472',ls='--',lw=.8)
        ax.set(xlabel='Epoch',ylabel='Objective',title=LABELS[i])
        ax.set_yscale('log')
        ax.grid(alpha=.17)
        ax.legend(frameon=False)
    fig.suptitle('Learning curves after epoch 45')
    save(fig,figures/'learning_curves_after_45.png')


def energy_figures(figures,predictions):
    test={n:[r for r in predictions[n] if r['split']=='test'] for n in NAMES}
    assert [r['row'] for r in test['energy_only']]==[r['row'] for r in test['joint']]
    ref=column(test['energy_only'],'reference_energy_kBT')
    stages=list(dict.fromkeys(r['stage'] for r in test['energy_only']))
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.2),layout='constrained')
    curve,parity,residual,hist=axs.flat
    cursor=0
    for j,stage in enumerate(stages):
        n=sum(r['stage']==stage for r in test['energy_only'])
        x=np.arange(cursor,cursor+n)
        curve.plot(x,ref[cursor:cursor+n],color='#253244',label='Reference' if j==0 else None)
        for name,label,color in zip(NAMES,LABELS,COLORS):
            curve.plot(x,column(test[name][cursor:cursor+n],'predicted_energy_kBT'),
                       color=color,label=label if j==0 else None)
        curve.axvline(cursor-.5,color='#adbbc5',lw=.7,ls=':')
        curve.text(cursor+n/2,.98,stage[4:7],ha='center',va='top',transform=curve.get_xaxis_transform())
        cursor+=n
    curve.set(xlabel='Held-out frame order, grouped by stage',ylabel='Total energy ($k_BT$)',
              title='Energy along the held-out frames')
    curve.legend(frameon=False,fontsize=8)
    values=[ref]
    bound=max(float(np.abs(column(test[n],'residual_kBT')).max()) for n in NAMES)
    bins=np.linspace(-bound,bound,25)
    for name,label,color in zip(NAMES,LABELS,COLORS):
        pred=column(test[name],'predicted_energy_kBT')
        err=pred-ref
        values.append(pred)
        parity.scatter(ref,pred,s=14,alpha=.65,label=label,color=color)
        residual.scatter(ref,err,s=14,alpha=.65,color=color)
        hist.hist(err,bins=bins,histtype='step',lw=1.7,color=color)
    low,high=min(v.min() for v in values),max(v.max() for v in values)
    parity.plot([low,high],[low,high],ls='--',color='#535c67',lw=1)
    parity.set(xlabel='Reference energy ($k_BT$)',ylabel='Predicted energy ($k_BT$)',
               title='Predicted versus reference')
    parity.legend(frameon=False)
    residual.axhline(0,color='#535c67',lw=1)
    residual.set(xlabel='Reference energy ($k_BT$)',ylabel='Prediction error ($k_BT$)',
                 title='Residual versus reference')
    hist.axvline(0,color='#535c67',lw=1)
    hist.set(xlabel='Prediction error ($k_BT$)',ylabel='Held-out frames',title='Residual distribution')
    for ax in axs.flat:
        ax.grid(alpha=.14)
    fig.suptitle('Total energy predictions on the same test frames')
    save(fig,figures/'held_out_energy.png')
    return test


def shape_figures(figures,test,source,estimate):
    ordered=sorted(test,key=lambda r:float(r['position_rmse_nm']))
    selected=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
    fig,axs=plt.subplots(3,3,figsize=(10.5,9.4),subplot_kw={'projection':'3d'},layout='constrained')
    largest=max(float(np.linalg.norm(estimate[int(r['row'])]-source['pos'][int(r['row'])],
                                     axis=1).max()) for r in selected)
    for n,row in enumerate(selected):
        i=int(row['row'])
        a,b=source['pos'][i],estimate[i]
        side,rim=source['side'],source['rim'][i]
        limit=max(np.abs(a).max(),np.abs(b).max())*1.06
        for j,pos in enumerate((a,b,a)):
            ax=axs[n,j]
            if j==2:
                points=ax.scatter(*pos.T,c=np.linalg.norm(b-a,axis=1),cmap='viridis',
                                  vmin=0,vmax=largest,s=1,depthshade=False)
            else:
                for label,color in [(0,'#2f82a6'),(1,'#df904e')]:
                    mask=(side==label)&~rim
                    ax.scatter(*pos[mask].T,c=color,s=1,alpha=.55,depthshade=False)
                ax.scatter(*pos[rim].T,c='#81479b',s=6,depthshade=False)
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit))
            ax.set_box_aspect((1,1,1))
            ax.set_axis_off()
            ax.view_init(20,-55)
        axs[n,0].set_title(f"{row['stage'][4:7]} · Frame {row['frame']} · Input")
        axs[n,1].set_title('Reconstructed')
        axs[n,2].set_title(f"Error · RMSE {float(row['position_rmse_nm']):.2f} nm")
    fig.colorbar(points,ax=axs[:,-1],shrink=.55,label='Lipid position error (nm)')
    fig.suptitle('Held-out reconstruction | Best, median and largest error')
    save(fig,figures/'reconstruction_examples.png')
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    for j,(prefix,label,color) in enumerate([('template_','Training reference','#9eb5c4'),
                                             ('','Decoder','#a45166')]):
        values=[column(test,f'{prefix}{k}_rmse_nm') for k in ('inner','outer','rim')]
        box=ax.boxplot(values,positions=np.arange(3)+(j-.5)*.32,widths=.26,patch_artist=True)
        for element in box['boxes']:
            element.set_facecolor(color)
        ax.plot([],[],lw=7,color=color,label=label)
    ax.set(xticks=np.arange(3),xticklabels=['Inner','Outer','Pore rim'],ylabel='Frame position RMSE (nm)',
           title='Held-out reconstruction compared with the training reference')
    ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.16)
    save(fig,figures/'reconstruction_errors.png')


def report(root,output,metrics,predictions,qc):
    rows=csv_rows(root/'inputs'/'frame_energy_and_splits.csv')
    counts={s:sum(r['split']==s for r in rows) for s in ('train','validation','test','excluded_gap')}
    e,j=(metrics[n]['test'] for n in NAMES)
    train_energy=column([r for r in rows if r['split']=='train'],'total_energy_kBT')
    test_energy=column([r for r in rows if r['split']=='test'],'total_energy_kBT')
    lines=['# FeaStNet total energy with Step 6.4 held out','',
           f'The input set contains **{len(rows)} equilibration frames**. The blocked split used **{counts["train"]} training**, '
           f'**{counts["validation"]} validation**, and **{counts["test"]} test** frames. '
           f'**{counts["excluded_gap"]}** were excluded at boundaries. Training used Step 6.2 frames 30–100 '
           'and Step 6.3 frames 1–77. Validation used Step 6.3 frames 81–99. All 101 frames from Step 6.4 were held out. '
           'Step 6.3 frame 100 duplicates the intact geometry of Step 6.4 frame 0 and was excluded.','',
           f'Training energies span **{train_energy.min():.2f}–{train_energy.max():.2f} kBT**. '
           f'Test energies span **{test_energy.min():.2f}–{test_energy.max():.2f} kBT**. '
           'The test evaluates predictions below the training energy range on the next stage of the same trajectory.','',
           'Each target is one total energy in kBT from the intact PO4 coordinates, using the pore dataset’s fixed '
           'Step 6.0 labels and the previous formula and coefficients. The earlier energy table used 1,377 inner and '
           '2,172 outer lipids. This trial uses 1,430 inner and 2,119 outer. Stage and frame time match across the '
           'archive, PLY manifest, and earlier energy records. All non-rim coordinates match their archived intact frame.','',
           '## Held-out energy','',
           '| Model | Best validation epoch | Epochs run | Test RMSE (kBT) | Test MAE (kBT) | Test R² |',
           '|---|---:|---:|---:|---:|---:|']
    for name,label in zip(NAMES,LABELS):
        m=metrics[name]
        test=[r for r in predictions[name] if r['split']=='test']
        truth=column(test,'reference_energy_kBT')
        residual=column(test,'residual_kBT')
        r2=1-float(np.sum(residual**2)/np.sum((truth-truth.mean())**2))
        lines.append(f'| {label} | {m["best_epoch"]} | {m["epochs_completed"]} | '
                     f'{m["test"]["energy_rmse_kBT"]:.2f} | {m["test"]["energy_mae_kBT"]:.2f} | {r2:.3f} |')
    lines.extend(['',f'The training-mean baseline has test RMSE **{e["training_mean_baseline_rmse_kBT"]:.2f} kBT**. '
                  f'Applying the same formula directly to the pore coordinates has test RMSE '
                  f'**{e["pore_radius_formula_baseline_rmse_kBT"]:.2f} kBT** against the intact target.','',
                  '## Convergence','',
                  '| Run | Training objective, first → last | Validation objective, first → best → last | Logged training time |',
                  '|---|---:|---:|---:|'])
    for name,label in zip(NAMES,LABELS):
        history=csv_rows(output/name/'history.csv')
        first,last=history[0],history[-1]
        best=history[metrics[name]['best_epoch']-1]
        minutes=sum(float(r['elapsed_seconds']) for r in history)/60
        lines.append(f'| {label} | {float(first["train_loss"]):.4f} → {float(last["train_loss"]):.4f} | '
                     f'{float(first["validation_loss"]):.4f} → {float(best["validation_loss"]):.4f} → '
                     f'{float(last["validation_loss"]):.4f} | {minutes:.1f} min |')
    lines.extend(['',
                  'The energy-only and joint objectives have different definitions. Compare each curve within its own run.',
                  'Dashed lines mark the 45- and 500-epoch trial lengths. The dotted line marks the best validation checkpoint.',
                  '',
                  '![Training and validation learning curves](outputs/figures/learning_curves.png)','',
                  '[Detailed curves after epoch 45](outputs/figures/learning_curves_after_45.png)','',
                  '[Best validation and final checkpoint comparison](COMPARISON.md)','',
                  '[All labelled figures](Graphs%20-%20Simple%20Labels/GRAPH_GUIDE.md)','',
                  '![Held-out energy curves, parity and residuals](outputs/figures/held_out_energy.png)','',
                  '## Held-out reconstruction','',
                  '| Region | Joint model position RMSE (nm) | Training reference RMSE (nm) |',
                  '|---|---:|---:|'])
    for k,label in [('inner','Inner away from rim'),('outer','Outer away from rim'),('rim','Pore rim')]:
        lines.append(f'| {label} | {j[f"{k}_rmse_nm"]:.3f} | {j[f"template_{k}_rmse_nm"]:.3f} |')
    c=sum(any(r[k] for k in ('interleaflet_contacts','pore_patch_contacts','same_leaflet_contacts')) for r in qc)
    lines.extend(['',f'Overall test position RMSE is **{j["position_rmse_nm"]:.3f} nm**. '
                  f'The nonincident triangle screen found contacts in **{c} of {len(qc)}** reconstructed meshes. '
                  'The exported PLYs are model predictions for inspection. The decoder uses the input frame graph and the training-only reference coordinates.','',
                  '![Held-out reconstruction examples](outputs/figures/reconstruction_examples.png)','',
                  '![Position error by region](outputs/figures/reconstruction_errors.png)','',
                  '## Run details','',
                  '- The joint run starts from the best energy-only checkpoint. Both use the same frame splits. '
                  'Validation energy loss selects the energy-only checkpoint, and combined validation loss selects the joint checkpoint.',
                  '- Scaling, the reference shape, and model updates use training frames. The test is within the same MD trajectory.',
                  '- Reconstructed meshes retain the supplied graph and lipid IDs. The contact screen excludes pairs sharing a vertex.',
                  '- The model folders contain settings, metrics, predictions, best and final checkpoints, and per-epoch logs.',
                  '- The input folder contains the frame-energy table, label provenance, and the mesh arrays needed to rerun training.'])
    (root/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    p.add_argument('--output',type=Path,default=root/'outputs')
    output=p.parse_args().output
    figures=output/'figures'
    figures.mkdir(exist_ok=True)
    metrics={n:json.loads((output/n/'metrics.json').read_text()) for n in NAMES}
    predictions={n:csv_rows(output/n/'predictions.csv') for n in NAMES}
    learning_curves(output,figures,metrics)
    test=energy_figures(figures,predictions)
    source,estimate,qc=export_reconstructions(root,output,test['joint'])
    shape_figures(figures,test['joint'],source,estimate)
    report(root,output,metrics,predictions,qc)
    print('Saved all figures and verified reconstructed PLYs.',flush=True)


if __name__=='__main__':
    main()
