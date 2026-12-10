# Bilayer details

This folder counts original MD lipids in each leaflet, separately for every saved frame of every simulation stage. It does not construct a pore or train a network.

## Run in VS Code

1. Open this **Bilayer details** folder.
2. Select the `feast-gpu` Python interpreter.
3. Open the VS Code terminal and run:

```powershell
python main.py
python check_results.py
```

You can also use VS Code's **Run Python File** on `main.py`. Its default input directory is the original MD folder. Change that default or pass `--data-dir` if the MD files move.

Each run creates a new timestamped directory under `results`; earlier results are preserved. `results/LATEST_RUN.txt` identifies the newest completed run. For a short execution check:

```powershell
python main.py --max-frames 3 --output-dir smoke_results
```

For one stage:

```powershell
python main.py --stages step6.2_equilibration
```

## Code organization

The simple entry-point and utility-module organization follows the supplied FeaStNet reference. These are MD analysis functions, so neural-network model layers and a training loop are unnecessary here.

```text
main.py                  command-line options and run call
utils/dataset.py         stage list, topology and trajectory reading
utils/leaflets.py        periodic geometry and classification
utils/analysis.py        analysis loop, CSVs, reports and checks
visualization.py         saved summary plots
check_results.py         known-geometry checks and saved-count verification
results/                 separate, timestamped analysis runs
```

## What the counts mean

Every lipid keeps its identity. Inner and outer are **confident geometric assignments** combining headgroup radius with head-to-tail orientation. If the checks disagree or are weak, the lipid is **uncertain**. Nothing is deleted:

**inner + outer + uncertain = total lipids**.

The main CSV also includes radial-only and orientation-only counts, which provide alternative estimates when discussing uncertain cases. They are not confirmed physical leaflet counts. Neighbor suggestions and recent assignments are recorded only for review; they do not force uncertain lipids into a group. Classification changes do not automatically demonstrate lipid transfer.

The method fits two radial shells separately for each frame; it does not reuse production-only radius ranges. It assumes approximately concentric vesicle-like surfaces. The parameters `--cos-min` (default 0.2) and `--radial-margin` (default 0.15 nm) are explicit analysis choices, not calibrated physical thresholds. Frames with poor shell separation or substantial elongation are flagged.

See each run's `REPORT.md`, `settings.json`, `counts/all_frames.csv`, `stage_summary.csv`, and `review` folder. Label files store `-1=uncertain, 0=inner, 1=outer` for every lipid in every frame.

Trajectory files are opened read-only using MDAnalysis's low-level GROMACS reader, which returns native nanometers. No trajectory cache is written beside the originals. Each stage uses its own topology; all expected PO4/C3A/C3B beads and coordinate atom counts are checked. Read errors are recorded separately from a normal end of file. Stage-local times and repeated endpoints are retained.

## Environment

The existing `feast-gpu` environment was used. Core analysis packages are MDAnalysis, NumPy, SciPy and Matplotlib. Their exact installed versions are recorded in each run. No GPU is needed for this analysis.

Reader documentation: https://docs.mdanalysis.org/2.10.0/documentation_pages/lib/formats/libmdaxdr.html
