"""Compare matched Step 6.4 results from the 100- and 1,000-epoch trials."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from plot_results import (
    ROOT, OUT, FIG, MODELS, MODEL_LABELS, CHECKPOINTS, CHECKPOINT_LABELS,
    COLORS, TARGETS, NAMES, UNITS, col, read_json, rows, save, write_rows,
)


import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_run",type=Path)
    prior=parser.parse_args().prior_run.resolve()
    for name in ("frame_targets_and_splits.csv","trial_meshes.npz","target_provenance.json"):
        old=hashlib.sha256((prior/"inputs"/name).read_bytes()).digest()
        new=hashlib.sha256((ROOT/"inputs"/name).read_bytes()).digest()
        assert old==new, name
    budgets=(100,1000)
    paths=(prior/"outputs",OUT)
    comparisons=[]
    shape_rows=[]
    for budget,path in zip(budgets,paths):
        for model,label in zip(MODELS,MODEL_LABELS):
            for checkpoint in CHECKPOINTS:
                result=read_json(path/model/(checkpoint+"_metrics.json"))
                assert result["epochs_completed"]==budget
                test=[r for r in rows(path/model/(checkpoint+"_predictions.csv")) if r["split"]=="test"]
                assert [int(r["frame"]) for r in test]==list(range(101))
                for target,name,unit in zip(TARGETS,NAMES,UNITS):
                    comparisons.append(dict(budget=budget,model=label,checkpoint=checkpoint,
                                            selected_epoch=result["epoch"],property=name,units=unit,
                                            rmse=result["test"][target+"_rmse"],mae=result["test"][target+"_mae"],
                                            mean_signed_error=float(col(test,"residual_"+target).mean())))
                if model=="joint":
                    qc=read_json(path/model/(checkpoint+"_geometry_summary.json"))
                    shape_rows.append(dict(budget=budget,checkpoint=checkpoint,selected_epoch=result["epoch"],
                                           position_rmse_nm=result["test"]["position_rmse_nm"],
                                           rim_rmse_nm=float(np.sqrt(np.mean(col(test,"rim_rmse_nm")**2))),
                                           meshes_with_contacts=qc["frames_with_contacts"],test_meshes=qc["frames"]))
    write_rows(OUT/"100_vs_1000_property_rmse.csv",comparisons)
    write_rows(OUT/"100_vs_1000_reconstruction.csv",shape_rows)

    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,name,unit in zip(axes.flat,NAMES,UNITS):
        for label,color in zip(MODEL_LABELS,COLORS):
            for ck,caption,style in (("best","Best validation","-"),("final","Final","--")):
                values=[r["rmse"] for r in comparisons if r["property"]==name and r["model"]==label
                        and r["checkpoint"]==ck]
                ax.plot([0,1],values,marker="o",linestyle=style,color=color,label=f"{label} · {caption}")
        ax.set(xticks=[0,1],xticklabels=["100 epochs","1,000 epochs"],
               ylabel=f"Step 6.4 RMSE ({unit})",title=name,xlim=(-.2,1.2))
    axes[0,0].legend(fontsize=8)
    ax=axes[1,1]
    for key,label,color in (("position_rmse_nm","All lipids",COLORS[0]),("rim_rmse_nm","Pore rim",COLORS[1])):
        for ck,caption,style in (("best","Best validation","-"),("final","Final","--")):
            values=[r[key] for r in shape_rows if r["checkpoint"]==ck]
            ax.plot([0,1],values,marker="o",linestyle=style,color=color,label=f"{label} · {caption}")
    ax.set(xticks=[0,1],xticklabels=["100 epochs","1,000 epochs"],ylabel="Position RMSE (nm)",
           title="Joint reconstruction",xlim=(-.2,1.2))
    ax.legend(fontsize=8)
    save(fig,"14_100_vs_1000_epochs.png","Step 6.4 results after 100 and 1,000 training epochs")

    lines=["## 100 versus 1,000 epochs","",
           "Both trials use identical input mesh arrays, original MD targets and frame splits. "
           "Each trial starts with a fresh prediction-only model using seed 42. "
           "The joint stage of each trial starts from that trial's own validation-selected prediction checkpoint. Matching the seed does not guarantee bitwise-identical CUDA runs.","",
           "| Property | Model | Checkpoint | 100-epoch run RMSE | 1,000-epoch run RMSE |",
           "|---|---|---|---:|---:|"]
    for name,unit in zip(NAMES,UNITS):
        for label in MODEL_LABELS:
            for ck,caption in (("best","Best validation"),("final","Final epoch")):
                old,new=[r["rmse"] for r in comparisons if r["property"]==name and r["model"]==label
                         and r["checkpoint"]==ck]
                lines.append(f"| {name} ({unit}) | {label} | {caption} | {old:.5g} | {new:.5g} |")
    lines.extend(["","| Joint checkpoint | 100 epochs, overall / rim (nm) | 1,000 epochs, overall / rim (nm) |",
                  "|---|---:|---:|"])
    for ck,caption in (("best","Best validation"),("final","Final epoch")):
        old,new=[r for r in shape_rows if r["checkpoint"]==ck]
        lines.append(f"| {caption} | {old['position_rmse_nm']:.3f} / {old['rim_rmse_nm']:.3f} | "
                     f"{new['position_rmse_nm']:.3f} / {new['rim_rmse_nm']:.3f} |")
    lines.extend(["","[Comparison graph](Graphs%20-%20Simple%20Labels/14_100_vs_1000_epochs.png)",""])
    (ROOT/"100_vs_1000_EPOCHS.md").write_text("\n".join(lines),encoding="utf-8")
    print("Verified identical datasets and compared all four checkpoints per budget.",flush=True)


if __name__=="__main__":
    main()

