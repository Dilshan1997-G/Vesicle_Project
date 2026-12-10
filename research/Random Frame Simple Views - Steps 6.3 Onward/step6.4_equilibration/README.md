# Simple random-frame views

Ten frames sampled uniformly without replacement from this stage's previously readable frame indices. The fixed seed and exact indices are in config.json; these are source zero-based frame indices. The truncated step7_production trajectory is sampled only within its 4,459 previously readable frames.

Each image has one vesicle view and one table. Blue inner and orange outer mean the candidate radius split and strong tail-to-head direction AGREE. Purple mismatch means their labels oppose. Gray is weak direction or unavailable radius. These four groups do not overlap and add to 3,549. Weak direction uses absolute cosine <0.2. This simpler table therefore differs from the preceding radius-only counts: mismatches and weak lipids are separated, not counted again inside inner/outer.

These are candidate comparison labels, not new final leaflet assignments. The unchanged earlier full-valley status and combined counts are saved in summary.csv. A failed valley test is clearly marked on the figure. Even a passed valley test does not turn every displayed point into a validated final assignment: this diagnostic uses the raw candidate split, without the earlier consensus radius safety band.

Method is unchanged from the Step 6.2 visual comparison: independently reconstruct each frame's periodic PO4 center; calculate head radii and C3A/C3B midpoint-to-PO4 direction. Fixed histogram priority starts with 0.15 nm bins and 0.10 nm smoothing; first finite two-peak candidate is used, regardless of agreement. If no candidate exists, no radial labels or mismatches are invented. All six trials are saved. See utils/radius.py and main.py.

Original coordinates are read only, and radii/cosines are checked against the previous full-study archive. Arrows, distributions, diagnostic panels and zooms are omitted from the images. Full per-lipid values and mean group radii remain in CSV; coordinates and labels are saved in NPZ. Camera/limits are constant within a stage.

## Run in VS Code

Select the feast-gpu Python interpreter. Run `python main.py --output-root fresh_run` to preserve the supplied results. Run `python check_results.py` to independently verify the supplied results. NumPy, SciPy, MDAnalysis, h5py and Matplotlib are required. Code uses simple main.py, visualization.py and utils/ modules.
