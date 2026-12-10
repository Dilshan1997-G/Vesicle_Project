# Checkpoint comparison

Every row uses the same 79 held-out frames and one intact-frame total-energy target per PLY.
The new joint run was initialized with the best checkpoint from the new energy-only run.
The short trial initialized its joint run with its own energy-only checkpoint.

| Model | Run | Epoch | Energy RMSE (kBT) | Overall position RMSE (nm) | Rim RMSE (nm) |
|---|---|---:|---:|---:|---:|
| energy only | 45-epoch trial, best validation | 41 | 38.18 | — | — |
| energy only | 500-epoch run, best validation | 252 | 27.38 | — | — |
| energy only | 500-epoch run, final checkpoint | 500 | 30.49 | — | — |
| joint | 45-epoch trial, best validation | 45 | 27.12 | 0.614 | 1.409 |
| joint | 500-epoch run, best validation | 482 | 21.26 | 0.560 | 1.305 |
| joint | 500-epoch run, final checkpoint | 500 | 23.31 | 0.561 | 1.304 |
