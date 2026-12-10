"""Run the whole-vesicle total-energy FeaStNet trial."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from models.networks import FeaStNet
from utils.dataset import prepare,TrialData,csv_rows,write_csv
from utils.train_eval import epoch


ROOT=Path(__file__).resolve().parent


def train(dataset,name,args,joint,warm=None):
    folder=args.output/name
    folder.mkdir(parents=True,exist_ok=args.resume)
    device=dataset.device
    model=FeaStNet(dataset.reference,heads=args.heads).to(device)
    if warm:
        ck=torch.load(warm,map_location=device,weights_only=True)
        model.load_state_dict(ck['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr if not warm else args.lr*.55,
                                weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=4,min_lr=1e-5)
    rng=np.random.default_rng(args.seed)
    settings=dict(model=name,energy_target='one total energy per original intact frame',
                  heads=args.heads,batch_size=args.batch,seed=args.seed,
                  learning_rate=optimizer.param_groups[0]['lr'],max_epochs=args.epochs,
                  early_stop_patience=args.patience,reconstruction_weight=args.weight if joint else 0.,
                  energy_mean_kBT=dataset.mean,energy_std_kBT=dataset.std,
                  coordinate_loss_scale_squared_nm2=dataset.coord_scale2,
                  split_counts={k:len(v) for k,v in dataset.groups.items()},
                  warm_start=warm.relative_to(args.output).as_posix() if warm else None,
                  torch=str(torch.__version__),device=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU')
    best=float('inf')
    best_epoch=0
    first_epoch=1
    progress=folder/'progress.pt'
    history_path=folder/'history.csv'
    if args.resume and progress.is_file():
        # Progress files are local run state and can contain NumPy scalars.
        state=torch.load(progress,map_location='cpu',weights_only=False)
        if state['settings']!=settings:
            raise ValueError(f'Run settings differ from {progress}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.bit_generator.state=state['shuffle_state']
        first_epoch=state['epoch']+1
        best,best_epoch=state['best'],state['best_epoch']
        torch.save(state['best_checkpoint'],folder/'best.pt')
        history=[row for row in csv_rows(history_path) if int(row['epoch'])<first_epoch]
        if [int(row['epoch']) for row in history]!=list(range(1,first_epoch)):
            raise ValueError(f'Incomplete epoch history in {history_path}')
        write_csv(history_path,history)
    elif args.resume and history_path.exists():
        raise ValueError(f'Cannot resume {name} without its progress checkpoint')
    (folder/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    step=first_epoch-1
    for step in range(first_epoch,args.epochs+1):
        started=time.monotonic()
        tr,_,_=epoch(model,dataset,rng.permutation(dataset.groups['train']),args.batch,
                     joint,args.weight,optimizer=optimizer)
        va,_,_=epoch(model,dataset,dataset.groups['validation'],args.batch,joint,args.weight)
        record=dict(epoch=step,learning_rate=optimizer.param_groups[0]['lr'],
                    elapsed_seconds=time.monotonic()-started)
        record.update({f'train_{k}':v for k,v in tr.items()})
        record.update({f'validation_{k}':v for k,v in va.items()})
        with history_path.open('a',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=record)
            if step==1:
                writer.writeheader()
            writer.writerow(record)
        scheduler.step(va['loss'])
        if va['loss']<best-1e-6:
            best,best_epoch=float(va['loss']),step
            torch.save(dict(model=model.state_dict(),epoch=step,settings=settings),
                       folder/'best.pt')
        if step==1 or step%25==0:
            print(name,step,'train',round(tr['loss'],4),'val',round(va['loss'],4),
                  'val E RMSE',round(va['energy_rmse_kBT'],2),'seconds',round(record['elapsed_seconds'],2),flush=True)
        if step==1 or step%100==0 or step==args.epochs or step-best_epoch>=args.patience:
            snapshot=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(),shuffle_state=rng.bit_generator.state,
                          epoch=step,best=best,best_epoch=best_epoch,settings=settings,
                          best_checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
            temporary=progress.with_suffix('.tmp')
            torch.save(snapshot,temporary)
            temporary.replace(progress)
        if step-best_epoch>=args.patience:
            break
    torch.save(dict(model=model.state_dict(),epoch=step,settings=settings),folder/'final.pt')
    model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True)['model'])
    metrics=dict(best_epoch=best_epoch,epochs_completed=step)
    all_rows=[]
    shapes={}
    for split,indices in dataset.groups.items():
        result,rows,reconstructed=epoch(model,dataset,indices,args.batch,joint,args.weight,collect=True)
        metrics[split]=result
        target=dataset.energy[indices]
        metrics[split]['training_mean_baseline_rmse_kBT']=float(np.sqrt(np.mean((target-dataset.mean)**2)))
        formula=np.array([float(dataset.rows[i]['formula_on_pore_kBT']) for i in indices])
        metrics[split]['pore_radius_formula_baseline_rmse_kBT']=float(np.sqrt(np.mean((target-formula)**2)))
        if joint:
            for k in ('inner','outer','rim'):
                for prefix in ('','template_'):
                    key=f'{prefix}{k}_rmse_nm'
                    metrics[split][key]=float(np.sqrt(np.mean([r[key]**2 for r in rows])))
            if split=='test':
                shapes=reconstructed
        all_rows.extend(rows)
    write_csv(folder/'predictions.csv',all_rows)
    if joint:
        keys=sorted(shapes)
        np.savez_compressed(folder/'test_reconstructions.npz',row=keys,
                            pos=np.stack([shapes[i] for i in keys]))
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(name,'test',metrics['test'],flush=True)
    return folder/'best.pt'


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('prepare','smoke','train'),default='train')
    p.add_argument('--pore',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--energy',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--epochs',type=int,default=45)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight',type=float,default=1.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',action='store_true')
    return p.parse_args()


def main():
    args=parse_args()
    if args.stage=='prepare':
        prepare(ROOT,args.pore,args.archive,args.energy)
        return
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
    dataset=TrialData(ROOT,device)
    if args.stage=='smoke':
        model=FeaStNet(dataset.reference,args.heads).to(device)
        data=next(dataset.batches(dataset.groups['train'],args.batch))
        z,pos=model(data)
        loss=(z[:,0]-data.y).square().mean()+(pos-data.pos).square().mean()
        loss.backward()
        assert z.shape==(args.batch,2) and pos.shape==(args.batch*3549,3)
        assert model.conv1.weight.grad is not None and model.decoder_out.weight.grad is not None
        assert torch.isfinite(loss)
        print(f'Smoke passed on {device}; z={tuple(z.shape)}, coordinates={tuple(pos.shape)}',flush=True)
        return
    args.output.mkdir(parents=True,exist_ok=args.resume)
    completed=args.output/'energy_only'/'metrics.json'
    if args.resume and completed.is_file() and json.loads(completed.read_text())['epochs_completed']==args.epochs:
        warm=completed.parent/'best.pt'
    else:
        warm=train(dataset,'energy_only',args,False)
    train(dataset,'joint',args,True,warm)


if __name__=='__main__':
    main()
