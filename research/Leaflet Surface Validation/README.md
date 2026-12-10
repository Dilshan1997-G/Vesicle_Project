# Leaflet Surface Validation

This separate diagnostic compares original leaflet labels with an independent headgroup graph calculation on **22 selected snapshots from all 11 stages**. It does not relabel the full trajectory or construct a pore.

## Run in VS Code

Open this folder, select the existing `feast-gpu` interpreter, and run:

```powershell
python main.py
python check_results.py
python summarize_findings.py
```

The delivered results include a coarse scan (0.8–2.0 nm, step 0.1) and a finer follow-up (1.0–1.6 nm, step 0.02). To reproduce the finer follow-up:

```powershell
python main.py --cutoff-min 1.0 --cutoff-max 1.6 --cutoff-step 0.02
```

Default reruns use the bundled selected snapshots, so they do not require the full MD trajectories. Each run creates a new timestamped folder in `results`; `results/LATEST_RUN.txt` identifies the newest completed run. All selected heads, tails, periodic boxes and lipid IDs are in `inputs/snapshots`.

When snapshots are absent, main.py reads the original MD directory and the baseline analysis specified in its options, verifies baseline labels exactly, and extracts the samples. The original trajectories are never written. Extraction provenance is in `inputs/extraction_manifest.json`.

## What the test does

1. Start with **all PO4 headgroups**, without using previous inner/outer labels to form groups.
2. Run the actual MDAnalysis **LeafletFinder** graph algorithm with periodic boundaries at 13 distances, from 0.8 to 2.0 nm.
3. Keep every component. Examine whether two large, nested surfaces exist and whether their membership stays unchanged over at least three adjacent distance settings. Final diagnostic acceptance also requires a physical cutoff span of at least 0.1 nm; finer sampling alone must not make a tiny stable interval appear robust. No required inner/outer count or balance target is used.
4. Compare the stable graph assignment with the original radius and direction classifications. If no stable split exists, retain all working graph labels as unassigned and save the best candidate only for inspection.
5. Fit local surface normals to neighboring heads and compare them with the actual tail-to-head arrows. This helps test whether the global center direction is misleading in a deformed patch.
6. Save tables for every lipid and cutoff, and 3D diagnostic figures highlighting disputed lipids and their arrows.

Stable graph assignments are **diagnostic working labels, not ground truth**. Their distance settings, coverage and nesting rules, and local-normal parameters are explicit heuristics. Local-normal consistency depends partly on the candidate surface. These tests must not be interpreted as a complete physical validation or a result for every trajectory frame.

The earlier coarse run required three consecutive identical splits. The refined follow-up explicitly also requires at least 0.1 nm of cutoff span; three closely spaced fine samples alone are insufficient. Both runs and their exact settings are preserved. Candidate-only comparisons are in `candidate_comparison.csv` and `FINDINGS.md`; they must not be confused with accepted working graph labels.

## Files and coding structure

```text
main.py                  options and run call
utils/dataset.py         topology, atom IDs and read-only trajectory access
utils/baseline.py        original classification, retained for comparison
utils/samples.py         selected-frame extraction and provenance
utils/surfaces.py        independent graph scan, nesting and local normals
utils/analysis.py        comparisons, exports and report
visualization.py         3D views, direction arrows and summary plots
check_results.py         synthetic geometry and saved-result validation
inputs/snapshots/        selected original coordinates, box and identities
results/                 separate timestamped diagnostic runs
```

The simple main/functions/utils organization follows the supplied FeaStNet reference. No neural network is trained. The code uses the existing MDAnalysis, NumPy, SciPy, NetworkX and Matplotlib packages; a GPU is unnecessary.

Coordinates and cutoff options are in **nm**. The LeafletFinder call explicitly converts positions, box lengths and cutoff to **Angstroms**, as required by MDAnalysis. Box angles remain angles. Periodic boundaries are enabled in the graph calculation.

In graph NPZ files labels are -1 unassigned, 0 inner, 1 outer. `candidate_labels` and `component_ids` retain every tested cutoff, including failures and small groups. `graph_labels` contains working labels only when a stable screened plateau exists.

Read each run's `REPORT.md`, `frame_summary.csv`, `all_cutoff_scans.csv`, and `figures`. The most difficult specifically requested case is `step6.2_equilibration_00026.png`. Its magnified patch is selected by the densest concentration of disputed heads; arrows run from the original tail midpoint toward PO4. At most 60 arrows are drawn for legibility; complete measurements remain in tables.

Once a pore connects the leaflets, two disconnected surface components cannot be assumed. This diagnostic should be validated on intact original vesicles first. Broader sampling, local-normal sensitivity and physical-time-aware tracking are later validation steps.

Reference: https://docs.mdanalysis.org/2.10.0/documentation_pages/analysis/leaflet.html
