# Reproduce the FeaStNet 1,000-epoch thickness trial

Open the trial folder in VS Code and select the existing `feast-gpu` Python environment. Run these commands from the trial folder.

```powershell
python -B main.py --stage smoke
python -B main.py --stage train --epochs 1000 --patience 1001 --output outputs_repeat
python -B visualization.py --output outputs_repeat
```

The training command creates a new output directory. `inputs/` contains the paired meshes, thickness labels, and original split assignments needed to rerun the experiment.

The model uses three FeaStConv encoder layers, separate leaflet pooling, two latent coordinates, and two FeaStConv decoder layers. The thickness-only run trains the encoder against standardized intact-frame half-thickness. The joint run initializes from its best validation checkpoint, then adds the mean squared lipid displacement divided by the training reference error. The reconstruction weight is 1. Validation loss selects each run's best checkpoint. The final checkpoints capture epoch 1,000 of each run.

The figure command also exports each test reconstruction as a PLY in nanometers and checks it for triangle contacts. It updates the trial README with the selected run's metrics. GPU floating-point reductions can produce small differences between runs.

