"""Compare convergence, held-out predictions, latent space and mesh reconstruction."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
FIG=ROOT/"Graphs - Simple Labels"
MODELS=("prediction_only","joint")
MODEL_LABELS=("Prediction only","Joint model")
CHECKPOINTS=("best","final")
CHECKPOINT_LABELS=("Best validation","Epoch 10,000")
COLORS=("#245b88","#b04b2f")
BASE_COLOR="#228278"
REF_COLOR="#182435"
TARGETS=("half_thickness_nm","mismatch_count","curvature_inv_nm")
NAMES=("Half-thickness","Lipid mismatches","Spherical curvature")
UNITS=("nm","lipids","nm⁻¹")

plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":10,"axes.grid":True,"axes.axisbelow":True,
    "grid.color":"#e0e7ef","axes.spines.top":False,"axes.spines.right":False,
    "axes.labelcolor":"#263b50","text.color":"#172b42","savefig.facecolor":"white",
})


def rows(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path,records):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def col(records,key):
    return np.array([float(r[key]) for r in records])


def save(fig,name,title):
    fig.suptitle(title,fontsize=17,fontweight="bold")
    fig.savefig(FIG/name,dpi=165,bbox_inches="tight",pad_inches=.17)
    plt.close(fig)


def metrics(truth,prediction):
    error=prediction-truth
    return dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                bias=float(error.mean()),r2=float(1-np.sum(error**2)/np.sum((truth-truth.mean())**2)))


def load_results():
    manifest=rows(ROOT/"inputs"/"frame_targets_and_splits.csv")
    expected=[r for r in manifest if r["split"]=="test"]
    assert len(expected)==101
    histories=[]
    predictions={}
    stats={}
    settings={}
    for model in MODELS:
        folder=OUT/model
        settings[model]=read_json(folder/"settings.json")
        history=rows(folder/"history.csv")
        assert list(col(history,"epoch"))==list(range(1,10001))
        histories.append(history)
        for checkpoint in CHECKPOINTS:
            scores=read_json(folder/(checkpoint+"_metrics.json"))
            stats[model,checkpoint]=scores
            assert scores["epochs_completed"]==10000
            if checkpoint=="best":
                assert scores["epoch"]==scores["best_epoch"]
                loss=col(history,"validation_loss")
                assert loss[scores["epoch"]-1]<=loss.min()+1e-6
            else:
                assert scores["epoch"]==10000
            preds=[r for r in rows(folder/(checkpoint+"_predictions.csv")) if r["split"]=="test"]
            assert [(r["row"],r["stage"],r["frame"]) for r in preds]==[
                (r["row"],r["stage"],r["frame"]) for r in expected]
            for key in TARGETS:
                np.testing.assert_allclose(col(preds,"reference_"+key),col(expected,key),rtol=0,atol=1e-12)
                pred=col(preds,"predicted_"+key)
                assert np.isfinite(pred).all()
                np.testing.assert_allclose(metrics(col(expected,key),pred)["rmse"],
                                           scores["test"][key+"_rmse"],rtol=1e-4)
            predictions[model,checkpoint]=preds
    return manifest,expected,histories,predictions,stats,settings


def convergence(histories,stats):
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for ax,model,label,history in zip(axes,MODELS,MODEL_LABELS,histories):
        steps=col(history,"epoch")
        ax.plot(steps,col(history,"train_loss"),color=COLORS[0],label="Training total")
        ax.plot(steps,col(history,"validation_loss"),color=COLORS[1],label="Validation total")
        if model=="joint":
            ax.plot(steps,col(history,"validation_prediction_loss"),color="#8b58a0",
                    linestyle="--",label="Validation prediction")
            ax.plot(steps,col(history,"validation_xyz_loss"),color=BASE_COLOR,
                    linestyle="--",label="Validation XYZ loss")
        best=stats[model,"best"]["epoch"]
        ax.axvline(best,color="#586474",linestyle=":",label=f"Selected epoch {best}")
        ax.set(xlabel="Epoch",ylabel="Normalized loss (log scale)",yscale="log",title=label)
        ax.legend(fontsize=8)
    save(fig,"01_total_loss_convergence.png","Training and validation loss")

    for field,name,title in (("_rmse","02_target_rmse_convergence.png","Convergence by property"),
                             ("_loss","03_standardized_property_losses.png","Standardized loss by property")):
        fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
        for ax,key,label,unit in zip(axes,TARGETS,NAMES,UNITS):
            for model,model_label,history,color in zip(MODELS,MODEL_LABELS,histories,COLORS):
                for split,style in (("train","--"),("validation","-")):
                    ax.plot(col(history,"epoch"),col(history,split+"_"+key+field),color=color,
                            linestyle=style,label=f"{model_label} · {split}")
                best=stats[model,"best"]["epoch"]
                ax.scatter(best,float(history[best-1]["validation_"+key+field]),color=color,s=24,zorder=3)
            ylabel=f"RMSE ({unit})" if field=="_rmse" else "Standardized mean squared error"
            ax.set(xlabel="Epoch",ylabel=ylabel,yscale="log",title=label)
        axes[-1].legend(fontsize=8)
        save(fig,name,title)

    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for label,history,color in zip(MODEL_LABELS,histories,COLORS):
        axes[0].step(col(history,"epoch"),col(history,"learning_rate"),where="post",label=label,color=color)
    axes[0].set(xlabel="Epoch",ylabel="Learning rate (log scale)",yscale="log",title="Learning rate")
    axes[0].legend()
    history=histories[1]
    for split,color in zip(("train","validation"),COLORS):
        axes[1].plot(col(history,"epoch"),col(history,split+"_position_rmse_nm"),
                     color=color,label=split.capitalize())
    axes[1].axvline(stats["joint","best"]["epoch"],color="#586474",linestyle=":",label="Selected epoch")
    axes[1].set(xlabel="Joint training epoch",ylabel="Position RMSE (nm)",title="Reconstruction convergence")
    axes[1].legend()
    save(fig,"04_learning_rate_and_xyz_convergence.png","Training schedule and reconstruction error")


def held_out(expected,predictions,baselines):
    truth=[col(expected,key) for key in TARGETS]
    for mode,filename,title in (
        ("curve","05_step_6_4_property_curves.png","Original MD targets and predictions on Step 6.4"),
        ("parity","06_predicted_vs_reference.png","Predicted versus original MD on Step 6.4"),
        ("residual","07_signed_error_by_frame.png","Signed prediction error on Step 6.4"),
    ):
        fig,axes=plt.subplots(3,2,figsize=(12,10),sharey="row",layout="constrained")
        for i,(key,label,unit,reference,baseline) in enumerate(zip(TARGETS,NAMES,UNITS,truth,baselines)):
            all_pred=[col(predictions[model,ck],"predicted_"+key) for model in MODELS for ck in CHECKPOINTS]
            limits=np.r_[reference,baseline,*all_pred]
            margin=.05*np.ptp(limits)
            bounds=(limits.min()-margin,limits.max()+margin)
            for ax,ck,caption in zip(axes[i],CHECKPOINTS,CHECKPOINT_LABELS):
                x=np.arange(len(reference))
                if mode=="curve":
                    ax.plot(x,reference,color=REF_COLOR,linewidth=2,label="Original MD")
                    ax.plot(x,baseline,color=BASE_COLOR,linestyle="--",label="Baseline")
                elif mode=="parity":
                    ax.plot(bounds,bounds,color="#62748a",linestyle=":",label="Perfect prediction")
                    ax.scatter(reference,baseline,color=BASE_COLOR,s=13,alpha=.75,label="Baseline")
                    ax.set(xlim=bounds,ylim=bounds)
                else:
                    ax.axhline(0,color="#62748a",linestyle=":")
                    ax.plot(x,baseline-reference,color=BASE_COLOR,linestyle="--",label="Baseline")
                for model,model_label,color in zip(MODELS,MODEL_LABELS,COLORS):
                    values=col(predictions[model,ck],"predicted_"+key)
                    if mode=="parity":
                        ax.scatter(reference,values,color=color,s=13,alpha=.72,label=model_label)
                    else:
                        ax.plot(x,values-reference if mode=="residual" else values,
                                color=color,linewidth=1.2,label=model_label)
                ax.set(title=f"{label} · {caption}",
                       xlabel=f"Original MD ({unit})" if mode=="parity" else "Step 6.4 frame index",
                       ylabel=f"{'Prediction − reference' if mode=='residual' else label} ({unit})")
                if i==0:
                    ax.legend(fontsize=8,ncol=2)
        save(fig,filename,title)


def summary_graphs(manifest,expected,predictions,settings,evaluation):
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    x=np.arange(2)
    for ax,key,label,unit in zip(axes,TARGETS,NAMES,UNITS):
        subset=[r for r in evaluation if r["target"]==key]
        for i,(model,model_label,color) in enumerate(zip(MODELS,MODEL_LABELS,COLORS)):
            values=[r["rmse"] for r in subset if r["model"]==model]
            bars=ax.bar(x+(i-.5)*.32,values,width=.32,color=color,label=model_label)
            ax.bar_label(bars,fmt="%.3g",padding=3,fontsize=8)
        baseline=subset[-1]
        ax.axhline(baseline["rmse"],color=BASE_COLOR,linestyle="--",label=baseline["model"])
        ax.set(title=label,ylabel=f"Step 6.4 RMSE ({unit})",xticks=x,xticklabels=CHECKPOINT_LABELS)
        ax.margins(y=.21)
        ax.legend(fontsize=8)
    save(fig,"08_test_error_summary.png","Step 6.4 property error by checkpoint")

    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    splits=("Train","Validation","Test")
    for ax,key,label,unit in zip(axes,TARGETS,NAMES,UNITS):
        for i,(split,color) in enumerate(zip(splits,("#285c8b","#a14d30",BASE_COLOR))):
            values=col([r for r in manifest if r["split"]==split.lower()],key)
            ax.hlines(i,values.min(),values.max(),color=color,linewidth=4)
            ax.scatter(values,np.full(len(values),i),color=color,s=13,alpha=.6)
        ax.set(title=label,xlabel=f"Original MD ({unit})",yticks=np.arange(3),yticklabels=splits,ylim=(-.5,2.5))
    save(fig,"09_target_ranges_by_split.png","Target coverage in training, validation and testing")

    config=settings["prediction_only"]
    mean=np.array([config["target_means"][k] for k in TARGETS])
    std=np.array([config["target_stds"][k] for k in TARGETS])
    true=(np.column_stack([col(expected,k) for k in TARGETS])-mean)/std
    fig=plt.figure(figsize=(12,5.8),layout="constrained")
    for i,(ck,caption) in enumerate(zip(CHECKPOINTS,CHECKPOINT_LABELS)):
        ax=fig.add_subplot(1,2,i+1,projection="3d")
        ax.plot(*true.T,color=REF_COLOR,label="Original MD",linewidth=2)
        for model,label,color in zip(MODELS,MODEL_LABELS,COLORS):
            coords=np.column_stack([col(predictions[model,ck],f"z{axis}") for axis in (1,2,3)])
            ax.plot(*coords.T,color=color,alpha=.85,label=label)
        ax.set(title=caption,xlabel="z₁ · Thickness",ylabel="z₂ · Mismatches",zlabel="z₃ · Curvature")
        ax.legend(fontsize=8)
    for axis in ("x","y","z"):
        bounds=[getattr(ax,"get_"+axis+"lim")() for ax in fig.axes]
        for ax in fig.axes:
            getattr(ax,"set_"+axis+"lim")(min(b[0] for b in bounds),max(b[1] for b in bounds))
    save(fig,"10_latent_space_step_6_4.png","Step 6.4 trajectory in the standardized 3D latent space")


def reconstruction(predictions):
    fig,axes=plt.subplots(1,2,figsize=(13,4.4),layout="constrained")
    for i,(ck,caption,color) in enumerate(zip(CHECKPOINTS,CHECKPOINT_LABELS,COLORS)):
        data=predictions["joint",ck]
        x=np.arange(len(data))
        axes[0].plot(x,col(data,"position_rmse_nm"),label=caption,color=color)
        group_keys=("inner","outer","rim")
        group=[float(np.sqrt(np.mean(col(data,k+"_rmse_nm")**2))) for k in group_keys]
        bars=axes[1].bar(np.arange(3)+(i-.5)*.28,group,width=.28,color=color,label=caption)
        axes[1].bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
    template=[float(np.sqrt(np.mean(col(data,"template_"+k+"_rmse_nm")**2))) for k in group_keys]
    axes[1].scatter(np.arange(3),template,marker="D",color=BASE_COLOR,label="Training mean shape")
    axes[0].set(xlabel="Step 6.4 frame index",ylabel="Position RMSE (nm)",title="Error by frame")
    axes[1].set(xticks=np.arange(3),xticklabels=("Inner away from rim","Outer away from rim","Pore rim"),
                ylabel="Position RMSE (nm)",title="Error by mesh region")
    for ax in axes:
        ax.legend(fontsize=8)
    save(fig,"11_reconstruction_error.png","Joint model reconstruction accuracy")

    fig,axes=plt.subplots(2,2,figsize=(11,8.1),layout="constrained")
    for i,(ck,caption) in enumerate(zip(CHECKPOINTS,CHECKPOINT_LABELS)):
        data=predictions["joint",ck]
        for j,(key,name,unit) in enumerate(((TARGETS[0],NAMES[0],UNITS[0]),(TARGETS[2],NAMES[2],UNITS[2]))):
            ax=axes[j,i]
            for field,label,color in (("reference_","Intact MD",REF_COLOR),("predicted_","Latent prediction",COLORS[1]),
                                      ("decoded_","Measured on reconstruction",COLORS[0])):
                ax.plot(np.arange(len(data)),col(data,field+key),label=label,color=color)
            ax.set(title=f"{name} · {caption}",xlabel="Step 6.4 frame index",ylabel=f"{name} ({unit})")
            ax.legend(fontsize=8)
    save(fig,"12_decoded_geometry_properties.png","Predicted properties and reconstructed mesh measurements")

    data=predictions["joint","best"]
    error=col(data,"position_rmse_nm")
    example=int(np.argsort(error)[len(error)//2])
    row=int(data[example]["row"])
    with np.load(ROOT/"inputs"/"trial_meshes.npz") as src:
        positions=src["pos"][row]
        rim=src["rim"][row]
        sides=src["side"]
    with np.load(OUT/"joint"/"best_test_reconstructions.npz") as src:
        i=int(np.flatnonzero(src["row"]==row)[0])
        rebuilt=src["pos"][i]
    limit=max(np.abs(positions).max(),np.abs(rebuilt).max())*1.06
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    for i,(points,caption) in enumerate(((positions,"Input pore mesh"),(rebuilt,"Joint reconstruction"))):
        for ax,second,axis_label in zip(axes[i],(1,2),("Y","Z")):
            for side,color,legend in ((0,COLORS[0],"Inner leaflet"),(1,COLORS[1],"Outer leaflet")):
                mask=(sides==side)&~rim
                ax.scatter(points[mask,0],points[mask,second],s=4,alpha=.35,c=color,label=legend)
            ax.scatter(points[rim,0],points[rim,second],s=13,c=BASE_COLOR,label="Pore rim")
            ax.set(xlabel="X (nm)",ylabel=f"{axis_label} (nm)",title=caption,xlim=(-limit,limit),
                   ylim=(-limit,limit),aspect="equal")
            if second==1:
                ax.legend(fontsize=8)
    save(fig,"13_reconstruction_example.png",
         f"Median-error reconstruction · Step 6.4 frame {example} · {error[example]:.3f} nm RMSE")


def report(stats,histories,evaluation,predictions):
    lines=["# FeaStNet three-property latent space", "",
           "Both models ran for 10,000 epochs with global mean pooling over all 3,549 nodes. "
           "The joint model starts from the best validation checkpoint of the prediction-only run. "
           "The run uses 148 training frames, 19 validation frames and 101 held-out Step 6.4 frames.", "",
           "The three targets are fixed-leaflet half-thickness, the radius/orientation disagreement count "
           "and spherical mean curvature estimated from the intact leaflet radii. They are standardized "
           "with training-only statistics. The mismatch prediction is a continuous estimate of a count.", "",
           "## Step 6.4 property errors", "",
           "| Property | Model or baseline | Checkpoint | Epoch | RMSE | MAE | Signed bias | R² |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in evaluation:
        if r["model"] in MODELS:
            label=MODEL_LABELS[MODELS.index(r["model"])]
        else:
            label=r["model"]
        lines.append(f"| {r['property']} ({r['units']}) | {label} | {r['checkpoint']} | {r['epoch']} | "
                     f"{r['rmse']:.5g} | {r['mae']:.5g} | {r['bias']:+.5g} | {r['r2']:.3f} |")
    negative_counts=[int((col(predictions[model,"best"],"predicted_mismatch_count")<0).sum())
                     for model in MODELS]
    lines.append("")
    lines.append(
        f"The unconstrained linear mismatch output produced negative counts on "
        f"{negative_counts[0]}/101 prediction-only and {negative_counts[1]}/101 joint test frames "
        "at the selected checkpoints. These values are retained in the prediction tables and error metrics. "
        "The mismatch target has poor held-out generalization in this experiment."
    )
    lines.extend(["","Thickness and curvature baselines measure radii on the input pore mesh. "
                  "The mismatch baseline predicts the mean training count, since the mesh features "
                  "contain head positions and the leaflet/pore flags.", "",
                  "## Convergence", "",
                  "| Model | Selected epoch | Train loss, first → final | Validation loss, first → selected → final | Logged minutes |",
                  "|---|---:|---|---|---:|"])
    for model,label,history in zip(MODELS,MODEL_LABELS,histories):
        best=stats[model,"best"]["epoch"]
        train=col(history,"train_loss")
        val=col(history,"validation_loss")
        lines.append(f"| {label} | {best} | {train[0]:.4f} → {train[-1]:.4f} | "
                     f"{val[0]:.4f} → {val[best-1]:.4f} → {val[-1]:.4f} | "
                     f"{col(history,'elapsed_seconds').sum()/60:.2f} |")
    lines.extend(["","The selected epoch minimizes the model's own validation objective. "
                  "Prediction-only selection uses the mean standardized property MSE. Joint selection also includes "
                  "the normalized XYZ loss with weight 1. The two total losses have different definitions.", "",
                  "## Joint reconstruction", "",
                  "| Checkpoint | Overall RMSE (nm) | Inner (nm) | Outer (nm) | Pore rim (nm) | Meshes with contacts |",
                  "|---|---:|---:|---:|---:|---:|"])
    for ck,caption in zip(CHECKPOINTS,CHECKPOINT_LABELS):
        test=predictions["joint",ck]
        scores=[np.sqrt(np.mean(col(test,key+"_rmse_nm")**2)) for key in ("position","inner","outer","rim")]
        qc=read_json(OUT/"joint"/(ck+"_geometry_summary.json"))
        lines.append(f"| {caption} | "+" | ".join(f"{x:.3f}" for x in scores)+
                     f" | {qc['frames_with_contacts']}/{qc['frames']} |")
    lines.extend(["","The decoder reconstructs the input pore mesh using its connectivity. The contact screen "
                  "excludes face pairs that share a vertex. These results use one seed and a later stage of the same trajectory.", "",
                  "## Figures", ""])
    lines.extend(f"- [{p.stem[3:].replace('_',' ').capitalize()}](Graphs%20-%20Simple%20Labels/{p.name})"
                 for p in sorted(FIG.glob("*.png")) if p.name[:2]!="14")
    lines.extend(["","See [100, 1,000 and 10,000 epochs](EPOCH_COMPARISON.md) for the matched budget comparison.","","## Files and reproduction","",
                  "- inputs contains the joined frame targets, exact split, mesh arrays, and provenance.",
                  "- outputs/prediction_only and outputs/joint contain separate logs, checkpoints, metrics, and per-frame predictions.",
                  "- outputs/joint includes 101 verified PLY exports and contact reports per checkpoint.",
                  "- outputs/step_6_4_property_comparison.csv contains RMSE, MAE, bias, and R² for each property.",
                  "",
                  "Use the feast-gpu Python environment. In a fresh copy with no outputs folder, run:",
                  "",
                  "```powershell",
                  "python main.py --epochs 10000 --patience 10001 --batch 8 --heads 4 --lr 0.001 --seed 42 --weight 1",
                  "python export_results.py",
                  "python plot_results.py",
                  "```"])
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    manifest,test,histories,predictions,stats,settings=load_results()
    pred=predictions["prediction_only","best"]
    label_means=settings["prediction_only"]["target_means"]
    baselines=(col(pred,"pore_half_thickness_nm"),np.full(len(test),label_means[TARGETS[1]]),
               col(pred,"pore_curvature_inv_nm"))
    baseline_names=("Pore geometry","Training average","Pore geometry")
    evaluation=[]
    for key,label,unit,baseline,baseline_name in zip(TARGETS,NAMES,UNITS,baselines,baseline_names):
        truth=col(test,key)
        for model in MODELS:
            for ck,caption in zip(CHECKPOINTS,CHECKPOINT_LABELS):
                estimate=col(predictions[model,ck],"predicted_"+key)
                evaluation.append(dict(target=key,property=label,units=unit,model=model,checkpoint=caption,
                                       epoch=stats[model,ck]["epoch"],**metrics(truth,estimate)))
        evaluation.append(dict(target=key,property=label,units=unit,model=baseline_name,
                               checkpoint="Baseline",epoch="",**metrics(truth,baseline)))
    write_rows(OUT/"step_6_4_property_comparison.csv",evaluation)
    convergence(histories,stats)
    held_out(test,predictions,baselines)
    summary_graphs(manifest,test,predictions,settings,evaluation)
    reconstruction(predictions)
    report(stats,histories,evaluation,predictions)
    assert sum(path.name[:2]!="14" for path in FIG.glob("*.png"))==13
    print("Verified the two 10,000-epoch runs, 101 matched test frames per checkpoint, and 13 graphs.",flush=True)


if __name__=="__main__":
    main()




