"""Run the whole-vesicle half-thickness FeaStNet trial."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from models.networks import FeaStNet
from utils.dataset import TrialData,write_csv
from utils.train_eval import epoch


ROOT=Path(__file__).resolve().parent


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def train(dataset,name,args,joint,warm=None):
    folder=args.output/name
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder/'metrics.json'
    if completed.exists():
        if json.loads(completed.read_text(encoding='utf-8'))['epochs_completed'] != args.epochs:
            raise ValueError(f'Existing run has a different epoch count: {folder}')
        return folder/'best.pt'
    device=dataset.device
    model=FeaStNet(dataset.reference,heads=args.heads).to(device)
    if warm:
        ck=torch.load(warm,map_location=device,weights_only=True)
        model.load_state_dict(ck['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr if not warm else args.lr*.55,
                                weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=4,min_lr=1e-5)
    rng=np.random.default_rng(args.seed)
    settings=dict(model=name,thickness_target='one half-thickness per original intact frame',
                  heads=args.heads,batch_size=args.batch,seed=args.seed,
                  learning_rate=optimizer.param_groups[0]['lr'],max_epochs=args.epochs,
                  early_stop_patience=args.patience,reconstruction_weight=args.weight if joint else 0.,
                  thickness_mean_nm=dataset.mean,thickness_std_nm=dataset.std,
                  coordinate_loss_scale_squared_nm2=dataset.coord_scale2,
                  split_counts={k:len(v) for k,v in dataset.groups.items()},
                  warm_start=warm.relative_to(args.output).as_posix() if warm else None,
                  torch=str(torch.__version__),device=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU')
    (folder/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    state_path = folder/'resume.pt'
    history_path = folder/'history.csv'
    best = float('inf')
    best_epoch = 0
    step = 0
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if state['settings'] != settings:
            raise ValueError(f'Resume settings differ: {folder}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.bit_generator.state = state['rng']
        step, best, best_epoch = state['epoch'], state['best'], state['best_epoch']
        with history_path.open(newline='', encoding='utf-8') as stream:
            history = [row for row in csv.DictReader(stream) if int(row['epoch']) <= step]
        if len(history) != step:
            raise ValueError(f'Incomplete history before the resume checkpoint: {folder}')
        write_csv(history_path, history)
        save_checkpoint(folder/'best.pt', dict(model=state['best_model'], epoch=best_epoch, settings=settings))
        print(f'Resuming {name} at epoch {step + 1}', flush=True)
    best_model = (torch.load(folder/'best.pt', map_location='cpu', weights_only=True)['model']
                  if best_epoch else None)
    for step in range(step + 1, args.epochs + 1):
        started=time.monotonic()
        tr,_,_=epoch(model,dataset,rng.permutation(dataset.groups['train']),args.batch,
                     joint,args.weight,optimizer=optimizer)
        va,_,_=epoch(model,dataset,dataset.groups['validation'],args.batch,joint,args.weight)
        record=dict(epoch=step,learning_rate=optimizer.param_groups[0]['lr'],
                    elapsed_seconds=time.monotonic()-started)
        record.update({f'train_{k}':v for k,v in tr.items()})
        record.update({f'validation_{k}':v for k,v in va.items()})
        with history_path.open('w' if step == 1 else 'a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if step == 1:
                writer.writeheader()
            writer.writerow(record)
        scheduler.step(va['loss'])
        if va['loss'] < best - 1e-6:
            best, best_epoch = float(va['loss']), step
            best_model = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            save_checkpoint(folder/'best.pt', dict(model=best_model, epoch=step, settings=settings))
        if step == 1 or step % 100 == 0 or step == args.epochs:
            save_checkpoint(state_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), rng=rng.bit_generator.state, epoch=step,
                            best=best, best_epoch=best_epoch, best_model=best_model, settings=settings))
            print(name, step, 'train', round(tr['loss'], 4), 'val', round(va['loss'], 4),
                  'val h RMSE (nm)', round(va['thickness_rmse_nm'], 5), flush=True)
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
        target=dataset.thickness[indices]
        metrics[split]['training_mean_baseline_rmse_nm']=float(np.sqrt(np.mean((target-dataset.mean)**2)))
        formula = dataset.pore_thickness[indices]
        metrics[split]['pore_radius_formula_baseline_rmse_nm']=float(np.sqrt(np.mean((target-formula)**2)))
        residual = np.array([r['residual_nm'] for r in rows])
        metrics[split]['thickness_r2'] = float(1 - np.sum(residual**2) / np.sum((target - target.mean())**2))
        if joint:
            decoded = np.array([r['decoded_half_thickness_nm'] for r in rows])
            difference = np.array([r['decoded_minus_predicted_nm'] for r in rows])
            metrics[split]['decoded_vs_intact_rmse_nm'] = float(np.sqrt(np.mean((decoded - target)**2)))
            metrics[split]['decoded_vs_z1_rmse_nm'] = float(np.sqrt(np.mean(difference**2)))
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
    temporary = folder/'metrics.tmp'
    temporary.write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    temporary.replace(completed)
    print(name,'test',metrics['test'],flush=True)
    return folder/'best.pt'


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('smoke','train'),default='train')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--epochs',type=int,default=45)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight',type=float,default=1.)
    p.add_argument('--seed',type=int,default=42)
    return p.parse_args()


def main():
    args=parse_args()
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
    args.output.mkdir(parents=True,exist_ok=True)
    warm=train(dataset,'thickness_only',args,False)
    train(dataset,'joint',args,True,warm)


if __name__=='__main__':
    main()
