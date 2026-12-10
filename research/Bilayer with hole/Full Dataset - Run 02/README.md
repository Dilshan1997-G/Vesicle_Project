# Bilayer with hole | Full Dataset - Run 02

Wrote **34,937 binary pore PLYs** for **34,937 readable frames** from Step 6.2 frame 30 through the final archived production frame. The PLYs occupy 7.20 GB.

[Frame manifest](reports/frame_manifest.csv) · [Stage totals](reports/stage_totals.csv) · [Contact chart](reports/geometric_contacts.png) · [Readback audit](reports/sample_readback_audit.csv)

| Stage | Frames | PLYs | Inherited contacts | New patch contacts |
|---|---:|---:|---:|---:|
| 6.2 | 71 | 71 | 37 | 0 |
| 6.3 | 101 | 101 | 101 | 0 |
| 6.4 | 101 | 101 | 101 | 0 |
| 6.5 | 101 | 101 | 101 | 0 |
| 6.6 | 101 | 101 | 101 | 0 |
| 7 | 4,459 | 4,459 | 4,459 | 0 |
| 7 long | 10,001 | 10,001 | 10,001 | 0 |
| 7 again | 10,001 | 10,001 | 10,001 | 0 |
| 7 third | 10,001 | 10,001 | 10,001 | 0 |

The contact columns count frames and can overlap. Geometric contacts were recorded separately from how the triangles connect.

## Mesh checks

- Each saved mesh has 3,549 lipid vertices and 7,094 triangles. The 50 rim nodes come from 25 original inner and 25 original outer IDs. Non-rim coordinates are unchanged.
- Each PLY has one connected, closed surface with zero boundary edges. Every face using both original leaflet labels is in the intended pore wall and uses rim nodes only. The center ray and eight offset rays pass through the opening.
- The generator read back every binary PLY and checked its serialized data. An independent readback rechecked the topology, passage, and intersections on 27 sampled PLYs spanning all stages.
- Inherited contacts are between triangles retained from the source leaflets. New patch contacts involve the new rim or the seam with the source mesh. The geometric screen is numerical. It uses a small inward offset for triangles that share an edge or vertex.
- The manifest also records skinny triangles below 15°, sharp folds above 120°, and rim edges longer than three times the archived inner-leaflet median edge. Those geometric flags do not change the topology requirements.
- Rim location and lipid IDs can vary by frame. Each PLY stores the original lipid ID and leaflet label, plus a separate pore support flag. Face region 2 is the edited patch.
- The 34 stricter meshes from Run 01 were reused. Some use the coordinate-preserving repaired intact connectivity from that run.

## Open the outputs

- `ply/<stage>/frame_<index>_pore50.ply` contains the binary PLYs in nanometers.
- `reports/` contains the full manifest, stage totals, an independent readback table, and representative before-and-after images.
- `code/` contains the scripts and VS Code instructions.

![Representative pore cross-section](reports/first_frame_pore.png)
