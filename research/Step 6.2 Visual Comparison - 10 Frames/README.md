# Step 6.2 Visual Comparison - 10 Frames

Ten visual examples at source frame indices **50,55,60,65,70,75,80,85,90,100**. Each full-size image includes the radius distribution, radius-only and direction-only 3D views, mismatch map, actual tail-to-head arrows, a magnified patch and a small count/radius table.

**These frames failed the previous full-frame clear-valley test. Their radius splits in these pictures are explanatory candidates, not newly accepted physical labels. Earlier classifications remain unchanged.** A candidate threshold does not become valid simply because its illustration looks clear.

## Run locally

Open this folder in VS Code, select feast-gpu, and run:

```powershell
python main.py
python check_results.py
```

The original MD and full-study archive paths are configurable in main.py. Each execution creates a new results folder. Original MD coordinates are read only; selected head positions/directions and all flags are saved for reproducibility. NumPy, SciPy, MDAnalysis, h5py and Matplotlib are used. No GPU is needed.

## Definitions

- Primary center: each frame's periodic reconstructed average PO4 position, matching the preceding full-run archive.
- Lipid direction: tail midpoint (average C3A/C3B) toward PO4, compared with the center-to-head radial vector.
- Direction inner: cosine <=-0.2; direction outer: >=0.2; the rest are weak.
- Radius inner/outer: below/above the **display candidate threshold**, with no exclusion from that raw two-group split. A separate flag identifies heads within 0.15 nm of it.
- Mismatch: radius and **strong** direction labels are opposite. Weak directions are not counted as mismatches.
- Radius inner + radius outer = total when a candidate exists. Direction inner + direction outer + weak = total. Mismatch overlaps these groups and must not be added to their totals.

The histogram display starts with 0.15 nm bins and 0.10 nm smoothing. If it has no two-peak candidate, the fixed fallback sequence is 0.10/0.10, 0.20/0.10, 0.15/0.20, 0.10/0.20, 0.20/0.20 nm. The first finite candidate is displayed, regardless of direction agreement or desired counts. All six trial results and their acceptance reasons are saved. If none produces a candidate, the radius split and mismatch count remain unavailable; they are not fabricated.

Color key: blue inner, orange outer, gray weak/unavailable, magenta mismatch, green tail-to-head arrows. The same overview 3D camera and coordinate limits are used across frames. At most 40 arrows are shown on the global mismatch map and 35 in the magnified patch; all mismatch markers and measurements are saved. The zoom patch is selected by maximum mismatch density, not manually chosen to support a conclusion.

## Files

Read REPORT.md and summary.csv. Images are in images/. Each image has its own small table; summary.csv also contains mean radii of inner/outer groups under both methods. snapshots/*.npz preserves all 3,549 positions/directions/IDs and classification flags; tables/*_lipids.csv contains every individual lipid. The previous whole-frame combined counts are included in summary.csv to keep these illustrative splits distinct from the rejected analysis.

Code organization is a simple main script, utility modules and visualization.py, following the supplied FeaStNet reference style. No original data, prior result or mesh is modified, and no pore is created.
