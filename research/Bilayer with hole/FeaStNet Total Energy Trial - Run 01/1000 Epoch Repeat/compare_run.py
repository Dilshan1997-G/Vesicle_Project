"""Evaluate the epoch-1000 checkpoints and compare against the prior trials."""
import json
from pathlib import Path

import numpy as np
import torch

from models.networks import FeaStNet
from utils.dataset import TrialData, csv_rows, write_csv
from utils.train_eval import epoch


ROOT=Path(__file__).resolve().parent
RUNS=(('energy_only',False),('joint',True))
FINAL_EPOCH=1000


def evaluate_final(dataset,name,joint):
    folder=ROOT/'outputs'/name
    checkpoint=torch.load(folder/'final.pt',map_location=dataset.device,weights_only=True)
    assert checkpoint['epoch']==FINAL_EPOCH
    settings=checkpoint['settings']
    model=FeaStNet(dataset.reference,heads=settings['heads']).to(dataset.device)
    model.load_state_dict(checkpoint['model'])
    report=dict(epoch=checkpoint['epoch'])
    rows=[]
    for split,indices in dataset.groups.items():
        metrics,predictions,_=epoch(model,dataset,indices,settings['batch_size'],
                                   joint,settings['reconstruction_weight'],collect=True)
        if joint:
            for group in ('inner','outer','rim'):
                key=group+'_rmse_nm'
                metrics[key]=float(np.sqrt(np.mean([r[key]**2 for r in predictions])))
        report[split]=metrics
        rows.extend(predictions)
    write_csv(folder/f'epoch_{FINAL_EPOCH}_predictions.csv',rows)
    (folder/f'epoch_{FINAL_EPOCH}_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
    dataset=TrialData(ROOT,device)
    previous=json.loads((ROOT/'inputs'/'run_01_metrics.json').read_text())
    prior_500=json.loads((ROOT/'inputs'/'run_500_metrics.json').read_text())
    rows=[]
    for name,joint in RUNS:
        folder=ROOT/'outputs'/name
        history=csv_rows(folder/'history.csv')
        assert [int(r['epoch']) for r in history]==list(range(1,FINAL_EPOCH+1))
        new=json.loads((folder/'metrics.json').read_text())
        assert new['epochs_completed']==FINAL_EPOCH
        selected=float(history[new['best_epoch']-1]['validation_loss'])
        assert selected<=min(float(r['validation_loss']) for r in history)+1e-6
        final=evaluate_final(dataset,name,joint)
        for run,step,metric in [('45-epoch trial, best validation',previous[name]['best_epoch'],previous[name]['test']),
                                ('500-epoch run, best validation',prior_500[name]['best_epoch'],prior_500[name]['test']),
                                ('1,000-epoch run, best validation',new['best_epoch'],new['test']),
                                ('1,000-epoch run, final checkpoint',FINAL_EPOCH,final['test'])]:
            rows.append(dict(model=name,run=run,checkpoint_epoch=step,
                             energy_rmse_kBT=float(metric['energy_rmse_kBT']),
                             energy_mae_kBT=float(metric['energy_mae_kBT']),
                             position_rmse_nm=metric.get('position_rmse_nm',''),
                             inner_rmse_nm=metric.get('inner_rmse_nm',''),
                             outer_rmse_nm=metric.get('outer_rmse_nm',''),
                             rim_rmse_nm=metric.get('rim_rmse_nm','')))
    write_csv(ROOT/'outputs'/'checkpoint_comparison.csv',rows)
    report=['# Checkpoint comparison','',
            'Every row uses the same 79 held-out frames and one intact-frame total-energy target per PLY.',
            'Each repeat starts the energy-only model from the same random seed and initializes its joint model with the best energy-only checkpoint from that repeat. '
            'A difference between joint runs can reflect both the encoder warm start and the longer joint training.','',
            '| Model | Run | Epoch | Energy RMSE (kBT) | Overall position RMSE (nm) | Rim RMSE (nm) |',
            '|---|---|---:|---:|---:|---:|']
    for row in rows:
        cells=[row['model'].replace('_',' '),row['run'],str(row['checkpoint_epoch']),
               f"{row['energy_rmse_kBT']:.2f}",
               f"{row['position_rmse_nm']:.3f}" if row['position_rmse_nm']!='' else '—',
               f"{row['rim_rmse_nm']:.3f}" if row['rim_rmse_nm']!='' else '—']
        report.append('| '+' | '.join(cells)+' |')
    (ROOT/'COMPARISON.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('Verified both 1,000-epoch histories and evaluated both final checkpoints.',flush=True)


if __name__=='__main__':
    main()
