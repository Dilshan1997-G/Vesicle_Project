# Bilayer with hole | Full Dataset - Run 01

Screened **34,937 unique frames** from Step 6.2 frame 30 through the last readable production file. **34 frame pairs passed** all export gates. **0 additional pairs** are under rim review. All 34 written intact and pore PLY pairs were reopened and verified.

[Frame manifest](reports/frame_manifest.csv) · [Stage totals](reports/stage_totals.csv) · [Stage chart](reports/stage_outcomes.png)

| Stage | Screened | Passed | Inner PO4 outside outer hull | Crossings after repair | Rim quality |
|---|---:|---:|---:|---:|---:|
| 6.2 | 71 | 34 | 0 | 37 | 0 |
| 6.3 | 101 | 0 | 16 | 85 | 0 |
| 6.4 | 101 | 0 | 1 | 100 | 0 |
| 6.5 | 101 | 0 | 34 | 67 | 0 |
| 6.6 | 101 | 0 | 88 | 13 | 0 |
| 7 | 4,459 | 0 | 4,456 | 3 | 0 |
| 7 long | 10,001 | 0 | 10,000 | 1 | 0 |
| 7 again | 10,001 | 0 | 10,001 | 0 | 0 |
| 7 third | 10,001 | 0 | 10,000 | 1 | 0 |

- **34,596 frames** have an inner PO4 beyond a supporting plane of the outer PO4 convex hull, by more than 0.00001 nm. A closed triangular outer surface built from those same outer vertices lies inside that hull, so changing edges alone cannot enclose those inner points.
- **307 frames** remained intersecting after a bounded local edge-flip search. This search tested up to 12 rounds and can stop at a local minimum. **11 originally intersecting frames** were repaired to zero detected contacts without moving coordinates.
- **0 nested starting pairs** missed the rim quality gates. A candidate is available in review when it still met the topology and contact checks.
- The export gates require two nested intact surfaces, one closed pore surface, nine open-passage rays, zero unintended cross-leaflet connections, and zero detected intersections near the edited patch. At and around the rim, the cutoff is 15° minimum triangle angle, 120° maximum fold, and three times the intact median edge length for long edges. Original face flags are tracked separately in the manifest. Numerical intersection tests use a small inward offset for incident faces.
- Each pore repurposes 25 inner and 25 outer vertices. Rim placement and lipid IDs are selected independently by frame. The manifest records all 50 IDs for every exported pore. The files represent synthetic pore geometry and no new energy labels were calculated.

## Files

- `passed/` contains binary PLY pairs that passed all gates, grouped by stage.
- `review/rim_quality/` contains selected pore variants with geometry flags and their matching intact PLYs.
- `review/inherited_crossings/` contains representative intact source PLYs and diagrams of the outer hull check.
- `review/remaining_crossings/` contains matched source and locally retriangulated review examples. [Contact comparison](reports/repair_examples.png).
- `reports/` contains the per-frame manifest, per-stage counts, chart, and raw hull audit.
- `code/` contains the Python scripts for `feast-gpu`.

All PLY coordinates are in nanometers. A vertex stores its original lipid ID and leaflet label, plus a separate rim flag. Face region 2 marks the pore patch.

First passing example is **step6.2_equilibration, frame 30**.
![Before and after pore creation](passed/step6.2_equilibration/frame_00030_pore50.png)
