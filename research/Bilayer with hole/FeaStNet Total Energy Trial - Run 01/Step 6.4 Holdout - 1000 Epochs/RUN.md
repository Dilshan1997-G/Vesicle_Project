# Reproduce the Step 6.4 holdout trial

Open this folder in VS Code and use the existing feast-gpu Python environment. The saved inputs include frame splits, labels, mesh arrays, and provenance.

```powershell
python -B main.py --stage smoke
python -B main.py --stage train --epochs 1000 --patience 1001 --output repeat_outputs
```

The delivered run is in the outputs folder. These commands regenerate its figures and evaluate its final checkpoints.

```powershell
python -B visualization.py
python -B redraw_graphs.py
python -B compare_checkpoints.py
```

Training uses Step 6.2 frames 30–100 and Step 6.3 frames 1–77. Validation uses Step 6.3 frames 81–99. The test set contains all Step 6.4 frames 0–100. The first and last Step 6.3 frames duplicate intact geometries at their stage boundaries. Frames 78–80 provide a gap between training and validation.
