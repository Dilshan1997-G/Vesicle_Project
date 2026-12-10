"""One scalar thickness loss and an optional lipid-matched coordinate loss."""
from .dataset import half_thickness

import math
import numpy as np
import torch


def loss_terms(z,xyz,data,scale2,weight):
    e=(z[:,0]-data.y).square().mean()
    if xyz is None:
        return e,e,None,None
    squared=(xyz-data.pos).square().sum(dim=1)
    x=squared.mean()/scale2
    return e+weight*x,e,x,squared


def epoch(model,dataset,indices,batch_size,joint,weight,optimizer=None,collect=False):
    training=optimizer is not None
    model.train(training)
    sums=np.zeros(4)
    n=0
    predictions=[]
    geometries={}
    with torch.set_grad_enabled(training):
        for data in dataset.batches(indices,batch_size):
            if training:
                optimizer.zero_grad(set_to_none=True)
            z,xyz=model(data,reconstruct=joint)
            loss,thickness,coords,squared=loss_terms(z,xyz,data,dataset.coord_scale2,weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                optimizer.step()
            count=len(data.y)
            eabs=(z[:,0]-data.y).abs().mean()
            sums+=np.array([float(loss.detach()),float(thickness.detach()),
                           float(coords.detach()) if joint else 0.,float(eabs.detach())])*count
            n+=count
            if collect:
                values=z.detach().cpu().numpy()
                positions=xyz.detach().cpu().numpy().reshape(count,-1,3) if joint else None
                distances=squared.detach().cpu().numpy().reshape(count,-1) if joint else None
                for j,i in enumerate(data.frame_rows.cpu().tolist()):
                    row=dataset.rows[i]
                    pred=float(values[j,0])*dataset.std+dataset.mean
                    record=dict(row=i,stage=row['stage'],frame=int(row['frame']),split=row['split'],
                                reference_half_thickness_nm=float(dataset.thickness[i]),predicted_half_thickness_nm=pred,
                                residual_nm=pred-dataset.thickness[i],z1=float(values[j,0]),
                                inherited_contacts=int(row['inherited_contacts']),
                                pore_half_thickness_nm=float(dataset.pore_thickness[i]))
                    record['z2'] = float(values[j, 1])
                    if joint:
                        decoded = float(half_thickness(positions[j], dataset.side))
                        record['decoded_half_thickness_nm'] = decoded
                        record['decoded_minus_predicted_nm'] = decoded - pred
                        record['position_rmse_nm']=float(np.sqrt(distances[j].mean()))
                        rim=dataset.rim[i]
                        groups={'inner':(dataset.side==0)&~rim,'outer':(dataset.side==1)&~rim,'rim':rim}
                        for name,mask in groups.items():
                            record[name+'_rmse_nm']=float(np.sqrt(distances[j,mask].mean()))
                            ref=(dataset.reference[mask]-dataset.pos[i,mask]).astype(float)
                            record['template_'+name+'_rmse_nm']=float(np.sqrt(np.square(ref).sum(1).mean()))
                        geometries[i]=positions[j]
                    predictions.append(record)
    loss,e,x,ae=sums/n
    result={'loss':loss,'thickness_loss':e,'thickness_rmse_nm':math.sqrt(e)*dataset.std,
            'thickness_mae_nm':ae*dataset.std}
    if joint:
        result.update(xyz_loss=x,position_rmse_nm=math.sqrt(x*dataset.coord_scale2))
    return result,predictions,geometries
