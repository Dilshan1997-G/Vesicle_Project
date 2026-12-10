"""Join the exact Step 6.4 mesh split to the saved original-MD labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from utils.dataset import csv_rows, write_csv


ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    project=parser.parse_args().project
    inputs=ROOT/"inputs"
    thickness=project/"Bilayer with hole/Original MD Thickness/thickness_per_frame.csv"
    mismatch=project/"Bilayer details/results/run_20261105_120938/counts/all_frames.csv"
    manifest=inputs/"frame_energy_and_splits.csv"
    h_rows=csv_rows(thickness)
    m_rows=csv_rows(mismatch)
    h={(r["stage"],int(r["stage_frame_index"])):r for r in h_rows}
    m={(r["stage"],int(r["frame"])):r for r in m_rows}
    assert len(h)==len(m)==len(h_rows)==len(m_rows)==34969 and h.keys()==m.keys()
    rows=[]
    for i,row in enumerate(csv_rows(manifest)):
        assert i==int(row["row"])
        key=row["stage"],int(row["frame"])
        thickness_row=h[key]
        mismatch_row=m[key]
        assert abs(float(row["time_ps"])-float(thickness_row["time_ps"]))<1e-3
        assert abs(float(row["time_ps"])-float(mismatch_row["time_ps"]))<1e-3
        rin=float(thickness_row["inner_radius_nm"])
        rout=float(thickness_row["outer_radius_nm"])
        half=float(thickness_row["half_thickness_nm"])
        count=int(mismatch_row["position_orientation_disagree"])
        assert 0<rin<rout and abs(half-(rout-rin)/2)<1e-10 and 0<=count<=3549
        rows.append(dict(row=i,stage=key[0],frame=key[1],time_ps=row["time_ps"],split=row["split"],
                         half_thickness_nm=half,mismatch_count=count,curvature_inv_nm=2/(rin+rout),
                         intact_inner_radius_nm=rin,intact_outer_radius_nm=rout,
                         source_ply=row["source_ply"],inherited_contacts=int(row["inherited_contacts"])))
    counts={split:sum(r["split"]==split for r in rows)
            for split in ("train","validation","test","excluded_gap")}
    assert counts==dict(train=148,validation=19,test=101,excluded_gap=5)
    assert [(r["stage"],r["frame"]) for r in rows if r["split"]=="test"]==[
        ("step6.4_equilibration",i) for i in range(101)]
    write_csv(inputs/"frame_targets_and_splits.csv",rows)
    data=dict(split_counts=counts,
              geometry_source=str(project/"FeaStNet Energy Pooling Comparison - Step 6.4 Holdout/inputs"),
              label_sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in (thickness,mismatch)},
              geometry_sha256=hashlib.sha256((inputs/"trial_meshes.npz").read_bytes()).hexdigest(),
              curvature="Spherical mean curvature 2/(R_inner + R_outer), in nm^-1",
              mismatch="position_orientation_disagree from Bilayer details")
    (inputs/"target_provenance.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(f"Matched {len(rows)} pore meshes to the three intact-frame targets. Split: {counts}",flush=True)


if __name__=="__main__":
    main()
