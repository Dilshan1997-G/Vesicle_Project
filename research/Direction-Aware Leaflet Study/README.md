# Direction-Aware Leaflet Study

A new, separate experiment in **New Bilayer Project - NOV 2026**. It compares a distance-only graph with a proposed direction-aware graph and assesses each lipid separately. It preserves previous results, original coordinates, original labels and all lipid identities.

## Run locally in VS Code

Open this folder, select the existing **feast-gpu** interpreter and run:

```powershell
python main.py
python check_results.py
python check_reference_graph.py
python summarize_conclusion.py
python review_surface_core.py
```

Default reruns use the 42 bundled snapshots. No full trajectory is required unless snapshots are missing; the source data and original baseline paths can be changed with command-line options in main.py. Every run is saved separately under `results/run_<timestamp>`; `LATEST_RUN.txt` identifies the newest completed run.

The code follows the simple FeaStNet reference organization: a main script, utility functions and a separate visualization module. This task does not train a neural network or need a GPU. It uses NumPy, SciPy, MDAnalysis and Matplotlib in the existing environment. NetworkX is additionally used by the optional reference comparison.

## What changed

1. **Reject meaningless partitions.** One giant connected group plus a tiny fragment is not accepted as two leaflets. Invalid settings produce no candidate labels, but every graph component is saved.
2. **Assess each lipid.** Some uncertain nodes need not invalidate evidence about every other node. Labels are supported only when they persist across a substantial fraction of settings and distance ranges.
3. **Test direction-aware connections.** Neighbors must be close, not point too strongly in opposite molecular directions, and have sufficiently lateral separation relative to their average direction. This is a proposed extension, not standard unmodified LeafletFinder.
4. **Check local normals at three scales.** PCA surfaces with 8, 12 and 16 neighboring heads must all support the lipid direction. These are consistency tests, not independent proof because direction also helps form graph edges.
5. **Evaluate new frames and local time blocks.** The 22 earlier examples are reported separately from 8 additional same-trajectory holdout frames and 12 extra temporal probes. Three five-frame blocks include real stage-local times. Temporal suggestions are saved without changing spatial assignments.

All rules and frame groups are recorded before additional-frame evaluation in settings.json. No real-data label counts are used as targets. Synthetic known-geometry tests precede real-data analysis. Lower uncertainty means greater method coverage; it does not automatically mean better physical accuracy.

## Exact configuration

- Nine connection distances: 1.0–1.8 nm, step 0.1.
- Direction-aware alignment thresholds: -0.5, 0, 0.25; tangency thresholds: 0.5, 0.7, 0.9, yielding 81 configurations.
- Matched distance-only control: the same nine distances, without direction filters.
- A usable graph requires two groups each containing >=10% of nodes, together >=98%, and >=99% positive angular-neighborhood nesting gaps. Disconnected nodes are never removed.
- A lipid requires assignments in >=50% of all settings, >=95% agreement among those assignments, and supporting cutoffs spanning >=0.2 nm. Direction-aware support must include multiple alignment and tangency thresholds.
- Retained supported labels must also pass all three local-normal scales: cosine >=0.2 and nonplanarity <=0.1.

These thresholds are explicit heuristics, not physical constants or calibrated probabilities. The direction-aware and distance-only ensembles contain different numbers of configurations; fractions and span criteria are shared, but the comparison is not an exact statistical significance test.

The graph uses periodic distances for orthorhombic cells, which are the current source boxes. Unsupported triclinic cells raise an error. A vesicle-like nesting test remains; do not assume this method works unchanged for deeply folded later membranes or after introducing a connecting pore.

## Code and results

```text
main.py                    options and run call
utils/method.py            sparse graphs, validity screens, per-lipid support, local normals
utils/samples.py           fixed development/holdout/time-block selections
utils/dataset.py           read-only original MD access and lipid identities
utils/baseline.py          original classifier for unchanged comparisons
utils/analysis.py          analysis loop, comparisons, reports and exports
visualization.py           3D method comparisons, uncertainty and time-block figures
check_results.py           known-geometry tests and saved-data verification
check_reference_graph.py   independent comparison with actual LeafletFinder
inputs/snapshots/          head/tail coordinates, boxes, IDs and old labels
results/                   separate timestamped runs
```

Read REPORT.md, frame_summary.csv and split_summary.csv first. Per-lipid CSVs show original labels, graph votes, agreement and each local-normal check. NPZ files preserve every configuration's labels and component IDs. Labels are -1 unresolved, 0 inner, 1 outer. Original and proposed labels are saved separately. All proposed supported labels remain provisional.

The delivered run also includes a **separate post-hoc exploratory surface_core_review**. It assesses stability within usable configurations instead of the strict first run's all-settings vote fraction. Read its REPORT.md before using any candidates. It preserves strict/original labels, but it is not an independently validated improvement: its criteria were chosen after examining the first results, so none of the 42 frames is an untouched holdout for that follow-up.

The temporal CSVs report a two-sided suggestion only when nearby supported assignments agree. No suggestion overwrites a spatial label. A label change is not automatically a physical crossing. Holdout frames are from the same trajectories, not independent simulations or known real ground truth.

The synthetic tests use controlled concentric/deformed bilayers with known generating labels and deliberately reversed directions. They report supported coverage and correctness among supported nodes; neither result establishes real-data accuracy.

Reference: https://docs.mdanalysis.org/2.10.0/documentation_pages/analysis/leaflet.html
