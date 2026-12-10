"""Three equally weighted standardized targets and optional XYZ reconstruction."""
import numpy as np
import torch

from .dataset import TARGETS,radial_properties


def loss_terms(z,xyz,data,scale2,weight):
    errors=z-data.y
    target_losses=errors.square().mean(dim=0)
    prediction_loss=target_losses.mean()
    if xyz is None:
        return prediction_loss,target_losses,errors,None
    squared=(xyz-data.pos).square().sum(dim=1)
    loss=prediction_loss+weight*squared.mean()/scale2
    return loss,target_losses,errors,squared


def epoch(model,dataset,indices,batch_size,joint,weight,optimizer=None,collect=False):
    training=optimizer is not None
    model.train(training)
    sums=np.zeros(8)
    predictions=[]
    geometries={}
    with torch.set_grad_enabled(training):
        for data in dataset.batches(indices,batch_size):
            if training:
                optimizer.zero_grad(set_to_none=True)
            z,xyz=model(data,reconstruct=joint)
            loss,targets,errors,squared=loss_terms(z,xyz,data,dataset.coord_scale2,weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                optimizer.step()
            count=len(data.y)
            xyz_loss=squared.mean()/dataset.coord_scale2 if joint else loss.new_zeros(())
            batch_stats=torch.cat((loss.detach().reshape(1),targets.detach(),
                                   errors.detach().abs().mean(dim=0),xyz_loss.detach().reshape(1)))
            sums+=batch_stats.cpu().numpy()*count
            if not collect:
                continue
            values=z.detach().cpu().numpy()
            estimates=values*dataset.std+dataset.mean
            if joint:
                positions=xyz.detach().cpu().numpy().reshape(count,-1,3)
                distances=squared.detach().cpu().numpy().reshape(count,-1)
                decoded=radial_properties(positions,dataset.side)
            for j,i in enumerate(data.frame_rows.cpu().tolist()):
                row=dataset.rows[i]
                record=dict(row=i,stage=row["stage"],frame=int(row["frame"]),split=row["split"],
                            inherited_contacts=int(row["inherited_contacts"]))
                for axis,key in enumerate(TARGETS):
                    reference=dataset.targets[i,axis]
                    estimate=estimates[j,axis]
                    record["z"+str(axis+1)]=float(values[j,axis])
                    record["reference_"+key]=float(reference)
                    record["predicted_"+key]=float(estimate)
                    record["residual_"+key]=float(estimate-reference)
                record["pore_half_thickness_nm"],record["pore_curvature_inv_nm"]=dataset.pore_geometry[i]
                if joint:
                    record["decoded_half_thickness_nm"],record["decoded_curvature_inv_nm"]=decoded[j]
                    record["position_rmse_nm"]=float(np.sqrt(distances[j].mean()))
                    rim=dataset.rim[i]
                    groups={"inner":(dataset.side==0)&~rim,"outer":(dataset.side==1)&~rim,"rim":rim}
                    for name,mask in groups.items():
                        record[name+"_rmse_nm"]=float(np.sqrt(distances[j,mask].mean()))
                        reference_error=dataset.reference[mask]-dataset.pos[i,mask]
                        record["template_"+name+"_rmse_nm"]=float(
                            np.sqrt(np.square(reference_error).sum(axis=1).mean()))
                    if row["split"]=="test":
                        geometries[i]=positions[j]
                predictions.append(record)
    avg=sums/len(indices)
    result=dict(loss=float(avg[0]),prediction_loss=float(avg[1:4].mean()))
    for i,key in enumerate(TARGETS):
        result[key+"_loss"]=float(avg[1+i])
        result[key+"_rmse"]=float(np.sqrt(avg[1+i])*dataset.std[i])
        result[key+"_mae"]=float(avg[4+i]*dataset.std[i])
    if joint:
        result["xyz_loss"]=float(avg[-1])
        result["position_rmse_nm"]=float(np.sqrt(avg[-1]*dataset.coord_scale2))
    return result,predictions,geometries
