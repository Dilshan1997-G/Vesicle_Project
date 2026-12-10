"""Compare all three epoch budgets on the same Step 6.4 holdout."""
import argparse
import hashlib

import numpy as np
from plot_results import ROOT, OUT, FIG, MODELS, MODEL_LABELS, TARGETS, NAMES, UNITS, rows, read_json, col, write_rows, save
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    args=parser.parse_args()
    from pathlib import Path
    project=Path(args.project)
    budgets=(100,1000,10000)
    runs=[project/f"FeaStNet 3D Latent Space - Step 6.4 Holdout - {budget} Epochs" for budget in budgets[:2]]+[ROOT]
    records=[]
    shapes=[]
    for budget,run in zip(budgets,runs):
        for name in ("frame_targets_and_splits.csv","trial_meshes.npz","target_provenance.json"):
            assert hashlib.sha256((run/"inputs"/name).read_bytes()).digest()==hashlib.sha256((ROOT/"inputs"/name).read_bytes()).digest()
        for model,label in zip(MODELS,MODEL_LABELS):
            for checkpoint in ("best","final"):
                result=read_json(run/"outputs"/model/(checkpoint+"_metrics.json"))
                assert result["epochs_completed"]==budget
                test=[r for r in rows(run/"outputs"/model/(checkpoint+"_predictions.csv")) if r["split"]=="test"]
                assert [int(r["frame"]) for r in test]==list(range(101))
                for target,name,unit in zip(TARGETS,NAMES,UNITS):
                    records.append(dict(budget=budget,model=label,checkpoint=checkpoint,epoch=result["epoch"],
                                        property=name,units=unit,rmse=result["test"][target+"_rmse"],
                                        mae=result["test"][target+"_mae"],
                                        mean_bias=float(col(test,"residual_"+target).mean())))
                if model=="joint":
                    qc=read_json(run/"outputs"/model/(checkpoint+"_geometry_summary.json"))
                    shapes.append(dict(budget=budget,checkpoint=checkpoint,epoch=result["epoch"],
                                       position_rmse_nm=result["test"]["position_rmse_nm"],
                                       rim_rmse_nm=float(np.sqrt(np.mean(col(test,"rim_rmse_nm")**2))),
                                       frames_with_contacts=qc["frames_with_contacts"]))
    write_rows(OUT/"epoch_budget_property_comparison.csv",records)
    write_rows(OUT/"epoch_budget_reconstruction_comparison.csv",shapes)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,name,unit in zip(axes.flat,NAMES,UNITS):
        for label,color in zip(MODEL_LABELS,("#245b88","#b04b2f")):
            for ck,caption,style in (("best","Best validation","-"),("final","Final","--")):
                values=[r["rmse"] for r in records if r["property"]==name and r["model"]==label and r["checkpoint"]==ck]
                ax.plot([0,1,2],values,marker="o",linestyle=style,color=color,label=f"{label} · {caption}")
        ax.set(xticks=[0,1,2],xticklabels=["100","1,000","10,000"],xlabel="Training epochs per model",ylabel=f"RMSE ({unit})",title=name)
    axes[0,0].legend(fontsize=8)
    ax=axes[1,1]
    for key,label,color in (("position_rmse_nm","All lipids","#245b88"),("rim_rmse_nm","Pore rim","#b04b2f")):
        for ck,caption,style in (("best","Best validation","-"),("final","Final","--")):
            values=[r[key] for r in shapes if r["checkpoint"]==ck]
            ax.plot([0,1,2],values,marker="o",linestyle=style,color=color,label=f"{label} · {caption}")
    ax.set(xticks=[0,1,2],xticklabels=["100","1,000","10,000"],xlabel="Training epochs per model",ylabel="Position RMSE (nm)",title="Joint reconstruction")
    ax.legend(fontsize=8)
    save(fig,"14_epoch_budget_comparison.png","Step 6.4 results across three training budgets")
    lines=["# Training-budget comparison","",
           "All three trials use identical mesh arrays, target labels and train/validation/test splits. "
           "Each starts a fresh prediction-only model with seed 42. Each joint stage starts from its trial's "
           "validation-selected prediction checkpoint. Matching the seed does not guarantee bitwise-identical CUDA runs.","",
           "| Property | Model | Checkpoint | 100 epochs | 1,000 epochs | 10,000 epochs |",
           "|---|---|---|---:|---:|---:|"]
    for name,unit in zip(NAMES,UNITS):
        for label in MODEL_LABELS:
            for ck in ("best","final"):
                values=[r["rmse"] for r in records if r["property"]==name and r["model"]==label and r["checkpoint"]==ck]
                lines.append(f"| {name} ({unit}) | {label} | {ck} | "+" | ".join(f"{v:.6g}" for v in values)+" |")
    lines+=["","| Joint reconstruction | Checkpoint | 100 epochs | 1,000 epochs | 10,000 epochs |","|---|---|---:|---:|---:|"]
    for key,label in (("position_rmse_nm","Overall RMSE (nm)"),("rim_rmse_nm","Pore-rim RMSE (nm)"),("frames_with_contacts","Meshes with contacts")):
        for ck in ("best","final"):
            values=[r[key] for r in shapes if r["checkpoint"]==ck]
            lines.append(f"| {label} | {ck} | "+" | ".join(f"{v:.4g}" for v in values)+" |")
    lines+=["","[Comparison graph](Graphs%20-%20Simple%20Labels/14_epoch_budget_comparison.png)",""]
    (ROOT/"EPOCH_COMPARISON.md").write_text("\n".join(lines),encoding="utf-8")
    print("Verified identical inputs and compared all three training budgets.",flush=True)


if __name__=="__main__":
    main()
