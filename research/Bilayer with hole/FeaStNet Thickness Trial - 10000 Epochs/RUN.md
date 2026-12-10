# FeaStNet thickness trial · 10,000 epochs

This experiment uses the same 475 meshes, split, half-thickness labels, FeaStNet layers, losses, and optimizer settings as the 1,000-epoch experiment. The thickness-only model starts from seed 42. The joint model starts from the best validation checkpoint of this experiment's thickness-only model. Both run for 10,000 epochs and report test results from their selected validation checkpoints.

The run status is in `run_status.json`. The detailed output is in `run.log` and `run_errors.log`. Each model's `history.csv` records its current epoch. The training script writes resume checkpoints every 100 epochs and at the first and last epoch.

If the process stops, select the existing `feast-gpu` interpreter and run `python -B run_experiment.py` from this folder. The command resumes from the latest saved checkpoint or skips a stage whose metrics are already complete. Run one copy of the experiment at a time.

The final `10000 Epoch Results and Graphs` folder contains a simple results summary, the held-out predictions, and ten labeled graphs. The `outputs` folder contains both models' checkpoints, logs, metrics, predictions, diagnostic plots, and 79 reconstructed test PLYs.
