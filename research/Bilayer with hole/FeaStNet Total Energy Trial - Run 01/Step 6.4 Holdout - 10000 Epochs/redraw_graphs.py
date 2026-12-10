"""Create plainly labelled figures from the completed 10,000-epoch trial."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS={'train':'#2479a4','validation':'#d16b27','energy_only':'#2479a4','joint':'#a34268'}
NAMES={'energy_only':'Energy prediction model','joint':'Energy + shape model'}
STAGES=['step6.4_equilibration']


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def values(rows,key):
    return np.array([float(r[key]) for r in rows])


class PlotSet:
    def __init__(self,run,out):
        self.run,self.out=run,out
        self.history={n:read_csv(run/'outputs'/n/'history.csv') for n in NAMES}
        self.metrics={n:json.loads((run/'outputs'/n/'metrics.json').read_text()) for n in NAMES}
        self.test={n:[r for r in read_csv(run/'outputs'/n/'predictions.csv') if r['split']=='test']
                   for n in NAMES}
        self.frames=read_csv(run/'inputs'/'frame_energy_and_splits.csv')
        self.entries=[]
        assert all(len(h)==10000 for h in self.history.values())
        assert all(len(v)==101 for v in self.test.values())
        assert [r['row'] for r in self.test['joint']]==[r['row'] for r in self.test['energy_only']]
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
                             'axes.labelsize':11,'legend.fontsize':10,'figure.dpi':110,
                             'savefig.dpi':190,'axes.spines.top':False,'axes.spines.right':False})

    def save(self,fig,name,title,note):
        fig.suptitle(title,fontsize=16,fontweight='medium',y=.99)
        fig.text(.5,.015,note,ha='center',va='bottom',fontsize=10,color='#384958',wrap=True)
        fig.subplots_adjust(bottom=.18,top=.84,wspace=.30,hspace=.42)
        path=self.out/(name+'.png')
        fig.savefig(path,facecolor='white')
        plt.close(fig)
        self.entries.append((path.name,title,note))

    def history_lines(self,ax,name,field,low=1):
        rows=[r for r in self.history[name] if int(r['epoch'])>=low]
        for split,label in [('train','Training frames'),('validation','Validation frames')]:
            ax.plot(values(rows,'epoch'),values(rows,split+'_'+field),color=COLORS[split],label=label,lw=1)
        best=self.metrics[name]['best_epoch']
        ax.axvline(best,color='#445768',ls=':',lw=1.5,label=f'Best saved model · epoch {best}')
        ax.set_xlabel('Epoch (one pass through the training frames)')
        ax.grid(alpha=.17)
        ax.legend(frameon=False)

    def learning(self):
        for number,name in enumerate(NAMES,1):
            fig,axs=plt.subplots(1,2,figsize=(12,4.8))
            for ax,low in zip(axs,(1,45)):
                self.history_lines(ax,name,'loss',low)
                ax.set_ylabel('Training objective (scaled error; lower is better)')
                ax.set_title('All 10,000 epochs' if low==1 else 'Enlarged view from epoch 45')
                if low>1:
                    ax.set_yscale('log')
            self.save(fig,f'0{number}_learning_objective',NAMES[name]+' · learning progress',
                      'Blue adjusts the model. Orange checks other frames. A flat curve means improvement is slowing. The enlarged view uses a logarithmic vertical scale.')
        for number,name in enumerate(NAMES,3):
            fig,axs=plt.subplots(1,2,figsize=(12,4.8))
            for ax,field,title in zip(axs,('energy_rmse_kBT','energy_mae_kBT'),
                                      ('RMSE · gives more weight to large mistakes','MAE · mean size of the mistakes')):
                self.history_lines(ax,name,field)
                ax.set(ylabel='Total energy prediction error ($k_BT$)',title=title)
            self.save(fig,f'0{number}_energy_error_during_training',NAMES[name]+' · energy error',
                      'Lower is better. These curves measure training and validation frames at each epoch.')
        fig,axs=plt.subplots(1,2,figsize=(12,4.8))
        for ax,field,label in zip(axs,('position_rmse_nm','xyz_loss'),
                                 ('Lipid position RMSE (nm)','Scaled reconstruction loss (dimensionless)')):
            self.history_lines(ax,'joint',field)
            ax.set(ylabel=label,title='Reconstruction distance' if field=='position_rmse_nm' else 'Reconstruction part of the objective')
        self.save(fig,'05_shape_error_during_training','Energy + shape model · reconstruction error',
                  'Position RMSE measures the 3D distance from reconstructed lipids to their input positions. Lower is better.')
        fig,axs=plt.subplots(1,2,figsize=(12,4.8))
        for ax,name in zip(axs,NAMES):
            h=self.history[name]
            ax.step(values(h,'epoch'),values(h,'learning_rate'),where='post',color=COLORS[name],lw=1.5)
            ax.set(xlabel='Epoch (one pass through the training frames)',
                   ylabel='Learning rate (optimizer step-size setting)',title=NAMES[name],yscale='log')
            ax.grid(alpha=.17)
        self.save(fig,'06_learning_rate','How strongly the model changes its weights',
                  'The downward steps reduce the size of weight updates. A lower learning rate lets the model make smaller adjustments.')

    def regression(self):
        fig,axs=plt.subplots(2,1,figsize=(11,8),sharex=True,sharey=True)
        for ax,name in zip(axs,NAMES):
            rows=self.test[name]
            x=values(rows,'frame')
            ax.plot(x,values(rows,'reference_energy_kBT'),'o-',ms=3,color='#243547',
                    label='Reference from intact MD frame')
            ax.plot(x,values(rows,'predicted_energy_kBT'),'o-',ms=3,color=COLORS[name],
                    label='Model prediction')
            ax.set(ylabel='Total energy ($k_BT$)',title=NAMES[name])
            ax.set_xlabel('Step 6.4 frame index (0–100)')
            ax.tick_params(labelbottom=True)
            ax.grid(alpha=.16)
            ax.legend(frameon=False,loc='upper right')
        self.save(fig,'07_total_energy_curve','Reference and predicted total energy on the test frames',
                  'All 101 Step 6.4 frames are shown in simulation order. Training and validation used Steps 6.2 and 6.3.')
        all_rows=[row for rows in self.test.values() for row in rows]
        energies=np.r_[values(all_rows,'reference_energy_kBT'),values(all_rows,'predicted_energy_kBT')]
        low,high=energies.min()-10,energies.max()+10
        errors=values(all_rows,'residual_kBT')
        bound=max(abs(errors.min()),abs(errors.max()))*1.05
        for kind,num in [('parity',8),('residual',9),('histogram',10)]:
            fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
            for ax,name in zip(axs,NAMES):
                rows=self.test[name]
                ref,pred,err=(values(rows,k) for k in ('reference_energy_kBT','predicted_energy_kBT','residual_kBT'))
                if kind=='parity':
                    ax.scatter(ref,pred,s=28,alpha=.75,color=COLORS[name])
                    ax.plot([low,high],[low,high],'--',color='#536475',label='Perfect prediction')
                    ax.set(xlabel='Reference total energy ($k_BT$)',ylabel='Predicted total energy ($k_BT$)',
                           xlim=(low,high),ylim=(low,high))
                    ax.legend(frameon=False)
                elif kind=='residual':
                    ax.scatter(ref,err,s=28,alpha=.75,color=COLORS[name])
                    ax.axhline(0,color='#536475',ls='--',label='Zero error')
                    ax.set(xlabel='Reference total energy ($k_BT$)',
                           ylabel='Prediction − reference energy ($k_BT$)',ylim=(-bound,bound))
                    ax.legend(frameon=False)
                else:
                    ax.hist(err,bins=np.linspace(-bound,bound,22),color=COLORS[name],alpha=.8,edgecolor='white')
                    ax.axvline(0,color='#283744',ls='--',label='Zero error')
                    ax.set(xlabel='Prediction − reference energy ($k_BT$)',ylabel='Number of test frames')
                    ax.legend(frameon=False)
                ax.set_title(NAMES[name])
                ax.tick_params(labelleft=True)
                ax.grid(alpha=.16)
            title,note={'parity':('How close each energy prediction is to the reference','Each dot is one test frame. A dot on the dashed diagonal is a perfect prediction.'),
                        'residual':('Where the model predicts too high or too low','Above zero means too high. Below zero means too low. Each dot is one test frame.'),
                        'histogram':('How often each size of energy error occurs','A narrow group around zero is desirable. Bars farther from zero represent larger errors.')}[kind]
            self.save(fig,f'{num:02d}_{kind}',title,note)
        fig,ax=plt.subplots(figsize=(10,5))
        x=np.arange(len(STAGES))
        for offset,name in zip((-.18,.18),NAMES):
            error=[]
            for stage in STAGES:
                chosen=[r for r in self.test[name] if r['stage']==stage]
                error.append(float(np.sqrt(np.mean(values(chosen,'residual_kBT')**2))))
            bars=ax.bar(x+offset,error,.34,color=COLORS[name],label=NAMES[name])
            ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=[s[4:7] for s in STAGES],xlabel='Equilibration stage',
               ylabel='Total energy RMSE on test frames ($k_BT$)')
        ax.legend(frameon=False)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
        ax.grid(axis='y',alpha=.16)
        self.save(fig,'11_energy_error_by_stage','Energy prediction error on Step 6.4',
                  'Both models are evaluated on all 101 frames from Step 6.4. A shorter bar means smaller energy prediction errors.')
        fig,ax=plt.subplots(figsize=(10,5))
        metric=self.metrics['joint']['test']
        labels=['Training-mean\nprediction','Formula on\npore coordinates','Energy prediction\nmodel','Energy + shape\nmodel']
        heights=[metric['training_mean_baseline_rmse_kBT'],metric['pore_radius_formula_baseline_rmse_kBT'],
                 self.metrics['energy_only']['test']['energy_rmse_kBT'],metric['energy_rmse_kBT']]
        bars=ax.bar(labels,heights,color=['#9aaeba','#6a8c71',COLORS['energy_only'],COLORS['joint']])
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set(xlabel='Prediction method applied to the same 101 Step 6.4 frames',
               ylabel='Total energy RMSE ($k_BT$)',ylim=(0,max(heights)*1.16))
        ax.grid(axis='y',alpha=.16)
        self.save(fig,'12_energy_error_summary','Total energy accuracy in this run',
                  'Lower is better. The formula is a geometric calculation using the pore coordinates; the two model bars use their best validation checkpoints.')

    def energy_coverage(self):
        fig,ax=plt.subplots(figsize=(10,5))
        splits=['train','validation','test']
        colors=['#2479a4','#d16b27','#a34268']
        for index,(split,color) in enumerate(zip(splits,colors)):
            rows=[r for r in self.frames if r['split']==split]
            energy=values(rows,'total_energy_kBT')
            ax.hlines(index,energy.min(),energy.max(),color=color,lw=2,alpha=.55)
            ax.scatter(energy,np.full(len(energy),index),s=12,color=color,alpha=.65)
        ax.set(yticks=np.arange(len(splits)),
               yticklabels=['Training · 148 frames','Validation · 19 frames','Step 6.4 test · 101 frames'],
               ylim=(-.6,2.6),xlabel='Reference total energy ($k_BT$)',ylabel='Frame split')
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.16)
        fig.subplots_adjust(left=.25)
        self.save(fig,'18_energy_ranges_by_split','Step 6.4 extends below the training energy range',
                  'Each dot shows the reference energy of one frame. All Step 6.4 test energies fall below the training range.')

    def shapes(self):
        test=self.test['joint']
        fig,ax=plt.subplots(figsize=(10,5))
        for offset,prefix,label,color in [(-.18,'template_','Average training shape','#8aaabd'),
                                         (.18,'','Decoder prediction',COLORS['joint'])]:
            data=[values(test,prefix+k+'_rmse_nm') for k in ('inner','outer','rim')]
            box=ax.boxplot(data,positions=np.arange(3)+offset,widths=.30,patch_artist=True,
                           medianprops={'color':'#f5d68b','linewidth':1.5})
            for obj in box['boxes']:
                obj.set_facecolor(color)
            ax.plot([],[],color=color,lw=8,label=label)
        ax.set(xticks=np.arange(3),xticklabels=['Inner leaflet\naway from rim','Outer leaflet\naway from rim','50-node\npore rim'],
               xlabel='Region of the reconstructed vesicle',ylabel='Position RMSE for each test frame (nm)')
        ax.grid(axis='y',alpha=.16)
        ax.legend(frameon=False)
        self.save(fig,'13_reconstruction_error_by_region','How accurately the decoder places the lipid nodes',
                  'Lower is better. The line in a box is the median, the box is the middle half, and circles mark values farther from the rest.')
        with np.load(self.run/'inputs'/'trial_meshes.npz') as a:
            source={k:a[k] for k in a.files}
        with np.load(self.run/'outputs'/'joint'/'test_reconstructions.npz') as a:
            estimates={int(i):p for i,p in zip(a['row'],a['pos'])}
        ordered=sorted(test,key=lambda r:float(r['position_rmse_nm']))
        samples=[('smallest',ordered[0]),('middle',ordered[len(ordered)//2]),('largest',ordered[-1])]
        for number,(label,row) in enumerate(samples,14):
            i=int(row['row'])
            orig,pred=source['pos'][i],estimates[i]
            side,rim=source['side'],source['rim'][i]
            fig=plt.figure(figsize=(17,6.4))
            fig.subplots_adjust(left=.04,right=.87)
            axs=[fig.add_subplot(1,3,k+1,projection='3d') for k in range(3)]
            limit=float(max(np.abs(orig).max(),np.abs(pred).max())*1.08)
            errors=np.linalg.norm(pred-orig,axis=1)
            for k,(ax,pos) in enumerate(zip(axs,(orig,pred,orig))):
                if k==2:
                    dots=ax.scatter(*pos.T,c=errors,cmap='viridis',vmin=0,
                                    vmax=max(3.5,float(errors.max())),s=3,depthshade=False)
                    color_axis=fig.add_axes((.95,.28,.012,.42))
                    colorbar=fig.colorbar(dots,cax=color_axis)
                    colorbar.set_label('3D distance error at each lipid (nm)')
                else:
                    for value,color,name in [(0,'#2f82a6','Inner leaflet'),(1,'#df904e','Outer leaflet')]:
                        mask=(side==value)&~rim
                        ax.scatter(*pos[mask].T,c=color,s=3,alpha=.60,label=name,depthshade=False)
                    ax.scatter(*pos[rim].T,c='#81479b',s=12,label='Pore rim',depthshade=False)
                ax.set(xlabel='x position (nm)',ylabel='y position (nm)',zlabel='z position (nm)',
                       xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit))
                ax.set_box_aspect((1,1,1))
                ax.view_init(20,-55)
                ax.tick_params(labelsize=8,pad=0)
            axs[0].set_title('Input PLY')
            axs[1].set_title('Decoder reconstruction')
            axs[2].set_title('Error shown on the input positions')
            handles,labels=axs[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.46,.91),
                       ncol=3,frameon=False,fontsize=10)
            self.save(fig,f'{number:02d}_reconstruction_{label}_error',
                      f'Test example with {label} shape error · Stage {row["stage"][4:7]}, frame {row["frame"]}',
                      f'All panels use the same position scale. Frame position RMSE = {float(row["position_rmse_nm"]):.3f} nm. Dark colors in the error panel mean smaller errors.')
        fig,ax=plt.subplots(figsize=(9,5))
        error=values(test,'position_rmse_nm')
        ax.hist(error,bins=15,color=COLORS['joint'],edgecolor='white')
        ax.axvline(np.median(error),color='#3c4d5c',ls='--',label=f'Median = {np.median(error):.3f} nm')
        ax.set(xlabel='Whole-vesicle position RMSE for one test frame (nm)',ylabel='Number of test frames')
        ax.legend(frameon=False)
        ax.grid(axis='y',alpha=.16)
        self.save(fig,'17_reconstruction_error_distribution','How often each reconstruction error occurs',
                  'Each test frame contributes once. Values closer to zero mean better lipid positions.')

    def guide(self):
        lines=['# Graphs from the 10,000-epoch run','',
               'Training used 148 frames from Steps 6.2 and 6.3. The 19 validation frames came from Step 6.3. The final evaluation used all 101 frames from Step 6.4. Five Step 6.3 frames were excluded at boundaries. Test figures use the best validation checkpoints.',
               '',
               '| Term | Meaning |','|---|---|',
               '| Epoch | One pass through the training frames. |',
               '| Loss or objective | The scaled error used to update the model. Smaller is better. |',
               '| RMSE | An error measure that gives larger mistakes more weight. |',
               '| MAE | Mean absolute error, the average size of the mistakes. |',
               '| Residual | Predicted value minus reference value. |',
               '| Validation checkpoint | A saved model selected using validation loss. |',
               '| kBT | Energy in units of Boltzmann constant times temperature. |',
               '| nm | Nanometers, the coordinate unit. |',
               '',
               'The graphs track total energy. The target energy comes from the original intact frame. The reconstructed shapes use the pore input graph. Inherited input contacts and contacts in predicted meshes are recorded in the run quality tables.',
               f'The 10,000-epoch run selected energy-only epoch {self.metrics["energy_only"]["best_epoch"]} '
               f'and joint epoch {self.metrics["joint"]["best_epoch"]}.',
               '']
        for name,title,note in self.entries:
            lines.extend([f'**{title}**',note,'',f'![{title}]({name})',''])
        (self.out/'GRAPH_GUIDE.md').write_text('\n'.join(lines),encoding='utf-8')
        with (self.out/'graph_index.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream)
            writer.writerow(('file','title','explanation'))
            writer.writerows(self.entries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Graphs - Simple Labels')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plots=PlotSet(args.run,args.output)
    plots.learning()
    plots.regression()
    plots.shapes()
    plots.energy_coverage()
    plots.guide()
    print(f'Wrote {len(plots.entries)} labelled graphs.',flush=True)


if __name__=='__main__':
    main()

