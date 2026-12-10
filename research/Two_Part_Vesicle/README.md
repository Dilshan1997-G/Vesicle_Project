# Two closed vesicle halves

Source: Step 6.2 equilibration, frame index 30 (30 ps), using the saved fixed-label inner and outer leaflet meshes. Coordinates are nanometers relative to the saved vesicle center. This frame was selected because its two source surfaces are nested and have no detected interlayer contacts.

`vesicle_two_closed_halves.ply` contains the requested two disconnected closed shell components, in their original positions. The plane x = 0 divides the vesicle through its center. Each half has an outer surface, an inner surface, and a triangulated annular band joining them at the cut. The cavity remains hollow. The two cut bands coincide geometrically when the halves are assembled, but use separate vertex indices; do not weld duplicate vertices when importing if you want to preserve the two components.

`vesicle_two_halves_separated_preview.ply` contains the same two parts translated 3 nm outward each, producing a 6 nm gap for inspection. This is a visualization variant; the main file preserves the source coordinates. `preview.png` also shows each half separately from its hollow side.

Blue triangles are outer leaflet, gold inner leaflet, and pink the added cut closure. PLY face properties include `part_id` (0/1) and `region` (0 outer, 1 inner, 2 closure). Vertex `lipid_id` preserves the source residue ID. New edge-intersection vertices have lipid_id = -1: these are geometric points, not added lipid molecules. All 3,549 original lipid vertices are retained exactly once across the two parts. The cut adds 277 geometric vertices per half.

The source surfaces are clipped triangle by triangle, preserving their original shape. Intersections on shared edges are reused. Angularly ordered nested cut loops are joined by an annular triangulation. No spherical projection, smoothing, or artificial constant thickness is applied. Thickness follows the source PO4 surfaces; the closure is a geometric construction, not an equilibrated molecular edge.

Validation: both exported PLYs reload as exactly two watertight components with consistent winding, no zero-area triangles, and Euler characteristic 2 per component. The two volumes sum to the original outer-minus-inner volume within floating-point precision. Exact counts and volumes are in `quality_report.json`. Plane clipping can introduce very small, thin triangles; no remeshing was applied.

Run in VS Code using the existing feast-gpu interpreter:

```powershell
python main.py
```

The script reads the existing HDF5 archives at the path recorded in `main.py`. To use another archive location:

```powershell
python main.py --source "PATH_TO_RUN" --stage step6.2_equilibration --frame 30 --output "NEW_OUTPUT_FOLDER"
```

Dependencies: numpy, h5py, trimesh, matplotlib. The construction requires nested, star-shaped cut loops; built-in assertions reject incompatible topology and reversed annular triangles. For other frames, review source interlayer contacts before using the result.
