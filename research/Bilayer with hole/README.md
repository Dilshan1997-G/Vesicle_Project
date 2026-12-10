# Bilayer with hole

This pilot contains **18 matched intact and pore mesh pairs**, two from each of nine stages beginning at Step 6.2 frame index 30. The first two examples have no detected intersections. The other 16 are diagnostic examples with inherited intersections outside the pore patch.

[Overview plots](pilot_overview.png) · [Per-frame quality table](pilot_qc.csv) · [Frame selection](frame_selection.csv) · [Rim lipid IDs](rim_lipid_ids.csv) · [Fixed-ID transfer checks](pilot_rim_id_transfer.csv)

## Results by stage

| Stage | Zero-based frame indices | Intact contact pairs, by frame | Pore contact pairs, by frame | Result |
|---|---|---|---|---|
| 6.2 | 30, 95 | 0, 0 | 0, 0 | Clean pilot |
| 6.3 | 15, 79 | 5, 13 | 5, 13 | Inherited contacts |
| 6.4 | 5, 78 | 23, 51 | 23, 51 | Inherited contacts |
| 6.5 | 0, 64 | 77, 111 | 77, 111 | Inherited contacts |
| 6.6 | 17, 62 | 198, 245 | 198, 245 | Inherited contacts |
| 7 initial production | 1370, 4012 | 169, 184 | 169, 184 | Inherited contacts |
| 7 longrun | 4841, 7827 | 184, 151 | 184, 151 | Inherited contacts |
| 7 longrun again | 1168, 8541 | 165, 166 | 165, 166 | Inherited contacts |
| 7 longrun third | 1644, 9938 | 181, 164 | 181, 164 | Inherited contacts |

A contact pair means two reconstructed triangles touch or intersect. The count describes the mesh, which depends on the fixed labels and how the headgroups were triangulated.

![Pilot frame 30 before and after, with an end-on view of the rim](clean_pilot/step6.2_equilibration/frame_00030_comparison.png)

Blue is the inner leaflet, orange is the outer leaflet, and purple is the synthetic rim patch. The first two panels cut through the pore axis. The third looks down the axis. Its dashed circle shows the inscribed neck diameter. Each saved frame has the same type of comparison image.

## Geometry and checks

- Each intact file contains two surfaces with 3,549 lipid IDs and 7,090 faces. Each pore file contains one connected surface with 3,549 vertices and 7,094 faces. The 50 rim nodes come from 25 inner and 25 outer vertices.
- The pore joins two local openings with four rings of 12, 13, 13, and 12 nodes. All selected frames supported a **1.7477 nm nominal clear neck**. The centerline and eight offset rays from the cavity passed through the opening in every frame.
- Every pore passed checks for closed and manifold edges, vertex neighborhoods, consistent winding, unique triangles, and Euler characteristic 2. The numerical triangle screen detected **zero new contacts** in the edited region. It includes coplanar contact for nonadjacent triangles. For incident triangles, the test uses a small inward offset to ignore their shared edge or vertex, so it can miss contact confined to that tolerance.
- Coordinates were preserved for all 3,499 vertices outside the rim. Faces away from the rim kept their connectivity. Winding was oriented for the joined surface. The maximum movement of any rim node was **4.82 nm**, despite the small opening diameter. The edited patch spans the two leaflets and is wider than the neck.
- Total surface area changes ranged from **−0.170% to +0.267%**. Frame 30 changed by **+0.084%**, and frame 95 changed by **+0.135%**. The smallest new triangle angle ranged from **4.92° to 15.90°** across the pilot. Some rim triangles are skinny by the previous 15° review threshold, including the two clean examples.
- The frame-30 rim IDs failed to transfer to all 17 other selected frames under the same construction, even with local retriangulation. The saved pores therefore use a patch selected separately for each frame. The 50-node count is fixed, but the pore location, rim lipid IDs, and connectivity can differ between frames. These examples cannot yet serve as a fixed-correspondence pore sequence.

## How frames were selected

The input is the completed fixed-label mesh archive under **Separate Leaflet Meshes and Quality Checks**, run `run_20261108_184458`. It contains periodicity-corrected, centered PO4 coordinates in nanometers from the original trajectory. The pilot uses those coordinates directly.

The first candidate was Step 6.2 frame 30. For other candidates the script ranked each temporal half of each stage by fewest archived interleaflet contact pairs, shortest maximum edge, then fewest sharp-fold faces. The selected frames are a geometry pilot. They were intentionally chosen for favorable quality and should not be used to estimate how often the method succeeds on arbitrary frames.

For each frame, the pore location search favors simple local boundaries, distance from existing contact regions, and better new triangle angles. The synthetic mesh stores the original `leaflet` label and a separate `pore_support` flag. A face `region` of 2 denotes the edited patch. Coordinates are in nanometers.

## Using the files

- `clean_pilot/` contains the two Step 6.2 examples for inspecting the pore and testing PLY loading.
- `diagnostic_inherited_contact/` contains the later-stage examples and their matched intact PLYs. The geometry still has interleaflet intersections.
- `code/` contains the reusable Python scripts. The orientation, manifold checks, and ray tests are adapted from the earlier pore project. The triangle separation test is reused from the separate mesh project.

Run from this folder in VS Code with the `feast-gpu` Python environment.

```powershell
python code/verify_results.py .
python code/main.py --archive "../Separate Leaflet Meshes and Quality Checks/results/run_20261108_184458" --output "rerun_01"
```

The pilot tests geometry only. The synthetic rims were not physically relaxed. For later model comparisons, each version of a frame should use the same reference energy calculated from the original intact MD geometry.
