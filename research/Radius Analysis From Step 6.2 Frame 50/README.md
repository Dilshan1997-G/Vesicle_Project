# Radius Analysis From Step 6.2 Frame 50

This is a separate full-coverage run of the **unchanged** center, radius-histogram, actual-valley and lipid-direction method from the previous selected-frame study.

## Selection

- Skip steps 6.0 and 6.1 entirely.
- Step 6.2: start at original **zero-based frame index 50**, inclusive (the 51st saved snapshot), continuing to its last readable frame.
- Include every readable frame of steps 6.3–6.6, initial production and all three extended production segments.
- Preserve source stage/frame/time. Stage clocks reset; concatenated frame order is not automatically continuous time. Duplicate endpoints are retained.
- Record unreadable tails explicitly. The known initial-production compression error is not repaired or filled with invented results.

The previous inventory indicates 34,917 selected readable frames, with 3,549 lipids in every frame. The program reads sources again and records actual achieved coverage.

## Run in VS Code

Open this folder and select the existing **feast-gpu** interpreter:

```powershell
python main.py
python check_results.py
python summarize_results.py
```

Every run creates a new timestamped results folder. The computation uses four worker processes by default and a bounded queue; source files are read only. Use `--workers 1` for a single-process-worker execution. For a smoke test only:

```powershell
python main.py --max-frames-per-stage 5 --output-dir smoke_results
```

The unchanged method is in utils/radius.py. The original MD path can be overridden with `--data-dir`.

## Plot any archived frame

Every frame's raw distribution and smoothed histogram is saved in compressed HDF5 stage files. Representative PNG plots are also generated. To plot another frame without re-reading MD:

```powershell
python plot_frame.py --stage step6.2_equilibration --frame 50 --csv
python plot_frame.py --stage step7_production --frame 100
```

`--csv` additionally exports a row for every lipid, containing its radii, direction cosines and both-center labels. The plots are written into the run's figures folder. `--run-dir` chooses an older run. This avoids producing tens of thousands of large PNG files while keeping every distribution available.

## Interpretation

Primary center is the periodic reconstructed mean of all PO4 headgroups. The alternative is the mass-weighted center of all DLPC beads, with water/ions excluded. The source code reconstructs each compact molecule relative to its PO4 anchor.

Bin widths are 0.10/0.15/0.20 nm; smoothing widths 0.10/0.20 nm. The actual valley is used; a broad raw empty gap uses its midpoint. At least four of six histogram settings must pass the same clear-valley criteria and their thresholds must span <=0.30 nm. Radius/direction margins remain 0.15 nm and 0.2 cosine. Six fixed +/-0.1 nm center perturbations are tested per frame. No parameter is changed to improve counts.

An all-undefined frame means the chosen rule declined classification. It may reflect overlapping distributions or a numerical threshold-spread rejection, not disappearance of physical leaflets. These reasons are saved separately. Reported inner/outer/undefined ranges in stage_summary.csv are conditional on accepted frames; rejection counts are reported separately to avoid hiding failures.

Supported labels are provisional geometric assignments, not ground truth. Radius-based separation remains unsuitable for some strongly deformed/nonconcentric structures. Earlier direction/surface experiments are preserved, not replaced. This run does not create a pore or new energy labels.

## Output and precision

Start with REPORT.md, stage_summary.csv and counts/all_frames.csv. histogram_settings.csv preserves every center/bin/smoothing decision; center_sensitivity.csv preserves every center shift. stages/*.h5 contains per-lipid radii, cosines, labels, IDs, centers, raw/smoothed histograms and source frames/times for all selected readable frames.

Calculations and CSV decisions use float64. Archived radii/cosines use float32 (roughly 1e-6 nm radius precision at these sizes); integer histogram counts are exact. HDF5 center index 0 is PO4, 1 is lipid COM; labels -1 undefined, 0 inner, 1 outer. Histogram configurations follow settings.json, with padded zeros and explicit starting edge/bin count.

Independent MDAnalysis mass-center checks are sampled at each stage start and every 1,000 source frames. check_results.py verifies every archived frame, raw histogram, label count and lipid ID, plus comparison with all overlapping snapshots of the previous selected-frame run when that reference directory is available.

## Code structure

```text
main.py                 editable options and run call
utils/source.py         periodic centers and read-only MD frame preparation
utils/compute.py        unchanged per-frame radius/valley/direction analysis
utils/radius.py         exact histogram method copied from previous study
utils/storage.py        buffered compressed stage archives
utils/analysis.py       bounded parallel execution, tables and report
visualization.py        representative and summary figures
plot_frame.py           any-frame plot and optional lipid CSV export
check_results.py        method, archive and previous-frame checks
```

Required existing packages: MDAnalysis, NumPy, SciPy, h5py and Matplotlib. No GPU or network connection is needed.
