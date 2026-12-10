# Leaflet Assignment Review

This is the second task in **New Bilayer Project - NOV 2026**. It reviews uncertain lipids from **Bilayer details**, without changing that earlier analysis.

## In simple words

For a lipid that was uncertain, ask:

1. Which layer do the nearby clearly identified lipids belong to?
2. Was this lipid clearly in that same layer shortly before and after this frame?

When all checks agree, give it a **provisional label**. Otherwise leave it unresolved. Provisional means a supported working assignment, not a confirmed physical measurement. The original uncertainty remains saved.

## Run in VS Code

Open **this folder**, select the `feast-gpu` interpreter, then run:

```powershell
python main.py
python check_results.py
```

Run one stage if desired:

```powershell
python main.py --stages step6.2_equilibration
```

Each run creates its own timestamped folder under `results`. `LATEST_RUN.txt` points to the latest completed run. Earlier results are preserved. The main script also works with VS Code's Run Python File command.

## Organization

```text
main.py                  options and run call
utils/dataset.py         original MD reading and persistent lipid IDs
utils/review.py          local neighbors, nearby frames and decision rules
utils/analysis.py        stage-by-stage analysis and saved results
visualization.py         plots of uncertainty before and after review
check_results.py         meaningful synthetic and saved-result checks
inputs/baseline/          copy of the first analysis's labels and settings
results/                 separate review runs
```

The entry-point/functions/utilities style follows the supplied FeaStNet reference. No neural-network training is performed in this analysis step.

## Rules and limitations

- Original confident labels are retained. All 3,549 identities remain present in every frame.
- Local support uses original confident PO4 heads, with distance cutoffs 1.0, 1.2 and 1.4 nm. Each cutoff must find at least four of up to eight closest heads and >=80% must support the same layer. All three cutoff votes must agree.
- The nearest original confident assignment before and after the frame must agree with the neighbor vote; each must be within five saved frames by default. Set `--window` to change this explicitly.
- Both time directions are used: this is an offline assignment review, not an online prediction or validated model of lipid-transfer kinetics.
- Provisional labels are never reused as evidence. Different stages are analyzed separately. Five frames represent different physical time intervals in different stages, so time_ps is retained in outputs.
- If previous and subsequent clear labels disagree, the case stays unresolved and receives a transition-review flag. It is not automatically called a flip-flop event.
- The local neighbor check requires consistent votes across cutoffs. It does not run a whole-surface LeafletFinder graph, nor does it guarantee that every selected cutoff is physically appropriate. Unresolved cases and provisional decisions require review before use in meshing or energy calculations.
- Periodic centering assumes the approximately concentric vesicles used in the first analysis. Strongly folded later membranes require a different treatment.
- Source trajectories are opened read-only. Their configured location is in main.py; use `--data-dir` if they move. Baseline labels are bundled here; source multi-gigabyte trajectories are not duplicated.

In assignment NPZ files, `original_labels` preserves the first analysis. Revised `labels` use -1 unresolved, 0 inner, 1 outer. `status` uses 0 original confident, 1 provisional, 2 still unresolved. All provisional labels should retain an uncertainty flag in any future PLY export.

See each run's REPORT.md, stage_summary.csv, counts/all_frames.csv, review/*_decisions.csv.gz and validation folder. A lipid–frame case means one lipid at one saved snapshot, not a distinct lipid molecule. No hole is created in this step.
