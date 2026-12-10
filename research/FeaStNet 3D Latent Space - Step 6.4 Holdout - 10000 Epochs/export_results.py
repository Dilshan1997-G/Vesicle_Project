"""Export and screen both joint checkpoints with the inherited mesh QC."""
import json
from pathlib import Path

from utils.dataset import csv_rows
from utils.export import export_reconstructions


ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/"outputs"


def main():
    for checkpoint in ("best","final"):
        rows=csv_rows(OUTPUT/"joint"/(checkpoint+"_predictions.csv"))
        test=[r for r in rows if r["split"]=="test"]
        assert [int(row["frame"]) for row in test]==list(range(101))
        _,_,qc=export_reconstructions(ROOT,OUTPUT,test,checkpoint)
        keys=("interleaflet_contacts","pore_patch_contacts","same_leaflet_contacts")
        summary=dict(frames=len(qc),
                     frames_with_contacts=sum(any(row[k]>0 for k in keys) for row in qc),
                     frames_with_degenerate_faces=sum(row["degenerate_faces"]>0 for row in qc))
        for key in keys:
            summary["frames_with_"+key]=sum(row[key]>0 for row in qc)
        (OUTPUT/"joint"/(checkpoint+"_geometry_summary.json")).write_text(
            json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        print(checkpoint,summary,flush=True)


if __name__=="__main__":
    main()
