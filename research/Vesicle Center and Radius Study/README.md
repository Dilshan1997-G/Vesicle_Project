# Vesicle Center and Radius Study

A separate selected-frame study in **New Bilayer Project - NOV 2026**. It plots each lipid's distance from the vesicle center, finds a valley only when the distribution supports it, and compares radial classification with lipid direction. Earlier methods and assignments remain unchanged.

## Run in VS Code

Open this folder, select the existing **feast-gpu** Python environment, and run:

```powershell
python main.py
python check_results.py
python summarize_findings.py
```

The first execution extracts 42 selected snapshots from the configured original MD directory. Later executions use the bundled inputs, including both center definitions and mass metadata. Each run creates a separate timestamped results directory; `results/LATEST_RUN.txt` points to the latest completed run. Use `--data-dir` if the original MD folder moves and snapshots need to be recreated.

## Simple explanation

1. Reconstruct the vesicle across the periodic box and compute the average position of all 3,549 PO4 heads. This is the primary center.
2. Make each DLPC molecule whole around its PO4 anchor and independently compute the mass-weighted center of all lipid beads. Water and ions are excluded.
3. Calculate one PO4-to-center radius per lipid for both centers.
4. Draw each frame's radius histogram. Search for two dominant peaks and a deep valley between them. A broad empty interval uses its midpoint.
5. Repeat with several bin widths and smoothing amounts. Do not force a threshold when the peaks overlap or compete.
6. Combine a stable radial separation with tail-to-head direction. Retain disagreement and near-threshold cases as undefined.
7. Perturb the primary center by +/-0.1 nm along each axis and record sensitivity; do not choose the shift that produces the nicest distribution.

These are provisional geometric assignments, not validated physical truth labels. A single global radius may not separate distorted or nonconcentric leaflets even when the center is calculated correctly.

## Important difference from previous code

The older final mesh script searched for a valley but used fixed production-radius search windows. The recent baseline instead used the midpoint between two fitted groups' mean radii. This study searches the actual histogram valley without fixed production-radius windows and preserves the earlier midpoint for comparison. The valley is not automatically the midpoint between peak locations.

## Explicit settings

- Bin widths: 0.10, 0.15 and 0.20 nm; Gaussian smoothing widths: 0.10 and 0.20 nm.
- Peaks: >=10% maximum-height prominence, >=1 nm separation. A third competing peak with >=50% of the weaker selected peak's prominence triggers review.
- A clear valley must be <=50% of the smaller peak height and leave >=10% of lipids on each side.
- At least 4 of 6 settings must yield a clear valley, with threshold spread <=0.30 nm.
- Supported inner: radius below every accepted threshold minus 0.15 nm and cosine <=-0.2. Supported outer: radius above every accepted threshold plus 0.15 nm and cosine >=0.2.
- Undefined cases are kept, so inner + outer + undefined always equals 3,549.

These are explicit, uncalibrated analysis choices. Inspect raw plots, failure reasons, and center/bin sensitivity before adopting thresholds. All-undefined means this test declined classification, not that the membrane has no leaflets. Centers and thresholds are never optimized to reproduce desired counts or direction agreement.

## Files

```text
main.py                  options and run call
utils/dataset.py         original MD files and atom identity checks
utils/geometry.py        periodic reconstruction and previous baseline
utils/samples.py         PO4 and all-lipid-mass centers, selected coordinates
utils/radius.py          raw/smoothed histogram, peaks, valley and labels
utils/analysis.py        comparisons, sensitivity, saved tables and report
visualization.py         per-frame distributions and comparisons
check_results.py         known-geometry and full saved-data checks
inputs/snapshots/        selected positions, directions, both centers and IDs
results/                 separate timestamped analyses
```

Read REPORT.md, frame_summary.csv and histogram_settings.csv first. The tables directory contains a radius for every lipid for both centers. Figures show distributions separately for every frame. NPZs retain raw counts and smoothed curves for every histogram configuration, plus labels and thresholds. The source manifests and independent mass-center checks are retained for reproducibility.

The code uses the simple main/functions/utils organization of the supplied FeaStNet reference, and runs locally without a GPU. Required packages are available in the existing environment: MDAnalysis, NumPy, SciPy and Matplotlib. No neural network is trained.

The two centers describe different averages; neither is an exact, universal center for an arbitrary membrane shape. Compact-lipid minimum-image reconstruction is checked, and center definitions are recorded for each snapshot. Different simulation stages retain their own frame numbers and clocks. These 42 snapshots are not independent simulations or the full 34,969-frame dataset.
