# Separate Leaflet Meshes and Quality Checks

The input is the fixed Step 6.0 lipid identity map. Mesh generation starts at Step 6.2 frame index 30 and covers every subsequent readable source frame. The inner layer has 1,430 PO4 vertices and 2,856 faces. The outer layer has 2,119 PO4 vertices and 4,234 faces. Both use the same periodic vesicle center per frame. Coordinates are saved in nanometers relative to that center.

## Open the results

`results/LATEST_RUN.txt` names the completed run. Within it, `REPORT.md` summarizes findings and `stage_summary.csv` gives stage coverage and quality counts. Each stage contains `inner.h5`, `outer.h5`, and `frame_qc.csv`. The two HDF5 files are separate mesh collections. The same source frame index selects a matching pair. `review_index.csv` lists review frames, with highlighted images, two individual PLYs, and flagged-face CSVs under `review/`.

An HDF5 file stores `vertices_nm[frame_row, vertex, xyz]`, `faces[frame_row, face, corner]`, `face_flags[frame_row, face]`, and `resids[vertex]`. Face indices are zero-based and refer to that layer's vertex array. `frame[frame_row]` gives the original frame index. `center_nm` and `box_nm` retain the shared coordinate reference. `time_ps` is stage-local. The archives use HDF5 LZF compression, available through the supplied Python environment.

## Run in VS Code

Open the project folder and select the existing `feast-gpu` Python interpreter. Run these commands in its terminal.

```powershell
python main.py
python verify_run.py
python export_frame.py --stage step6.2_equilibration --frame 30
```

`main.py` creates a timestamped run. Use `--workers 1` for a serial run or `--stages step6.2_equilibration --max-frames 3` for a quick trial. The run needs the original MD and fixed-label files at the configured paths. `export_frame.py` uses the saved mesh archives and writes separate binary PLYs, a review image, and per-face CSVs with face indices, lipid IDs and centroid coordinates. It can export any saved frame. Select an earlier completed run with `--run`. NumPy, SciPy, h5py, MDAnalysis and Matplotlib are installed in `feast-gpu`.

## Construction and checks

The code reuses the approach from `3D Mesh Construction/mesh_15_FINAL_trajectory_to_ply.py`. It triangulates the convex hull of the unit directions to the PO4 points, then places each vertex at its original centered PO4 coordinate. The result can have dents and bumps. The angular triangulation represents one surface crossing per ray from the center, which limits how it can represent folds with overhangs. [SciPy ConvexHull documentation](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.spatial.ConvexHull.html)

Every mesh is checked for degenerate faces, boundary and nonmanifold edges, winding, connected components, Euler characteristic and the radial construction's conditions for avoiding self-intersection. Both surfaces have normals pointing away from the shared center. A steep face or a sharp bend between adjacent faces can occur even on a closed mesh.

| Face flag | Bit | Review criterion |
|---|---:|---|
| Skinny | 1 | Smallest interior angle below 15° |
| Long edge | 2 | At least one edge longer than three times the mesh median edge |
| Steep | 4 | Face normal more than 75° from the radial direction at its centroid |
| Sharp fold | 8 | Normals of neighboring faces differ by more than 120° |
| Layer contact | 16 | A face touches or intersects a face on the other layer |

Flags can overlap. The angle and length cutoffs are review thresholds chosen for this run. The image shows one color per face, giving layer contact highest priority. The CSV and bit mask retain all flags. Surface area and enclosed volume are also recorded, and the lowest-sphericity example in each stage is selected for review.

Interlayer QC first checks a global radial separation bound, then tests potential triangle contacts with separating axes, including coplanar contact. When the surfaces are disjoint, their radial order identifies whether the inner surface is contained. When they contact, the report counts inner vertices outside the outer shell among vertices of the contacting inner triangles. This is a targeted protrusion check, so that count covers the contact region rather than every vertex in the mesh. These flags describe the reconstructed surfaces under the fixed labels. A contact can reflect PO4 geometry, a label carried over from the reference, or how the triangles connect the points. [Separating axis method, David Eberly](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf)

The original Step 7 production trajectory has a known compression error at index 4459. The mesh dataset includes its readable indices 0–4458.
