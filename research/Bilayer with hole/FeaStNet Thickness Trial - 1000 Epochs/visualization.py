"""Learning curves, regression diagnostics, and held-out reconstruction exports."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.dataset import csv_rows
from trial_report import report, additional_figures
from utils.export import export_reconstructions


NAMES=('thickness_only','joint')
LABELS=('Thickness only','Joint')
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
        fields=['loss','thickness_rmse_nm','learning_rate' if i==0 else 'position_rmse_nm']
        titles=['Objective','Half-thickness RMSE (nm)','Learning rate' if i==0 else 'Position RMSE (nm)']
        for ax,field,title in zip(axs[i],fields,titles):
            if field=='learning_rate':
                ax.step(epoch,column(rows,field),where='post',color=COLORS[i])
                ax.set_yscale('log')
            else:
                for split,color in zip(('train','validation'),('#427e9a','#cf7a37')):
                    ax.plot(epoch,column(rows,f'{split}_{field}'),label=split.capitalize(),color=color)
                ax.legend(frameon=False)
            ax.axvline(metrics[name]['best_epoch'],color='#405465',ls=':',lw=1)
            ax.set(xlabel='Epoch',ylabel=title,title=LABELS[i])
            ax.grid(alpha=.16)
    fig.suptitle('Training and validation | Dotted lines mark selected checkpoints')
    save(fig,figures/'learning_curves.png')


def thickness_figures(figures,predictions):
    test={n:[r for r in predictions[n] if r['split']=='test'] for n in NAMES}
    assert [r['row'] for r in test['thickness_only']]==[r['row'] for r in test['joint']]
    ref=column(test['thickness_only'],'reference_half_thickness_nm')
    stages=list(dict.fromkeys(r['stage'] for r in test['thickness_only']))
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.2),layout='constrained')
    curve,parity,residual,hist=axs.flat
    cursor=0
    for j,stage in enumerate(stages):
        n=sum(r['stage']==stage for r in test['thickness_only'])
        x=np.arange(cursor,cursor+n)
        curve.plot(x,ref[cursor:cursor+n],color='#253244',label='Reference' if j==0 else None)
        for name,label,color in zip(NAMES,LABELS,COLORS):
            curve.plot(x,column(test[name][cursor:cursor+n],'predicted_half_thickness_nm'),
                       color=color,label=label if j==0 else None)
        curve.axvline(cursor-.5,color='#adbbc5',lw=.7,ls=':')
        curve.text(cursor+n/2,.98,stage[4:7],ha='center',va='top',transform=curve.get_xaxis_transform())
        cursor+=n
    curve.set(xlabel='Held-out frame order, grouped by stage',ylabel='Half-thickness (nm)',
              title='Thickness along the held-out frames')
    curve.legend(frameon=False,fontsize=8)
    values=[ref]
    bound=max(float(np.abs(column(test[n],'residual_nm')).max()) for n in NAMES)
    bins=np.linspace(-bound,bound,25)
    for name,label,color in zip(NAMES,LABELS,COLORS):
        pred=column(test[name],'predicted_half_thickness_nm')
        err=pred-ref
        values.append(pred)
        parity.scatter(ref,pred,s=14,alpha=.65,label=label,color=color)
        residual.scatter(ref,err,s=14,alpha=.65,color=color)
        hist.hist(err,bins=bins,histtype='step',lw=1.7,color=color)
    low,high=min(v.min() for v in values),max(v.max() for v in values)
    parity.plot([low,high],[low,high],ls='--',color='#535c67',lw=1)
    parity.set(xlabel='Reference thickness (nm)',ylabel='Predicted thickness (nm)',
               title='Predicted versus reference')
    parity.legend(frameon=False)
    residual.axhline(0,color='#535c67',lw=1)
    residual.set(xlabel='Reference thickness (nm)',ylabel='Prediction error (nm)',
                 title='Residual versus reference')
    hist.axvline(0,color='#535c67',lw=1)
    hist.set(xlabel='Prediction error (nm)',ylabel='Held-out frames',title='Residual distribution')
    for ax in axs.flat:
        ax.grid(alpha=.14)
    fig.suptitle('Half-thickness predictions on the same test frames')
    parity.set_aspect('equal', adjustable='box')
    save(fig,figures/'held_out_thickness.png')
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
    test=thickness_figures(figures,predictions)
    source,estimate,qc=export_reconstructions(root,output,test['joint'])
    shape_figures(figures,test['joint'],source,estimate)
    additional_figures(output, figures, test)
    report(root,output,metrics,test,qc)
    print('Saved all figures and verified reconstructed PLYs.',flush=True)


if __name__=='__main__':
    main()
