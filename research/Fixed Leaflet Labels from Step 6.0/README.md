# Fixed Leaflet Labels from Step 6.0

Step 6.0 minimization frame 0 supplies one label for each of the 3,549 DLPC lipids. Every frame uses those same labels by residue ID. The 1,430 inner lipids include residue ID 2654. The remaining 2,119 reference lipids are outer. Each stage topology matched the reference residue IDs, residue indices and PO4, C3A and C3B atom indices.

These are fixed reference labels. Counts describe the membership rule selected for this analysis. A lipid keeps its reference label regardless of its later position or orientation.

## Results

Open `results/LATEST_RUN.txt` to find the latest completed run. The run contains `reference_labels.csv` with all individual IDs and labels, `all_frame_counts.csv` with every frame and `stage_summary.csv` with the coverage by stage. Each stage has its own `frame_counts.csv` and `fixed_labels.npz`.

In each NPZ, `labels` is a frame-by-lipid array with 0 for inner and 1 for outer. `resids` names the lipid IDs in column order, and `frame` gives the original zero-based frame indices in row order. `time_ps` and `simulation_step` preserve the original frame metadata. Times are local to each stage. `identities` uses the five identity columns in `reference_labels.csv`.

Coverage comes from the earlier full trajectory read in Bilayer details. The script compares original source sizes and modification times with that archive, reads each current topology, and verifies frame indices and times against the archived arrays. Step 7 production contributes 4,459 readable frames, indices 0–4458. The recorded XTC compression error begins at index 4459.

## Run in VS Code

Open this folder in VS Code and select the `feast-gpu` Python interpreter. Run `python main.py` in the terminal. The script uses NumPy and MDAnalysis and creates a timestamped run. By default it reads the sibling Bilayer details archive and the original MD directory. Use `python main.py --help` to see the path options.
