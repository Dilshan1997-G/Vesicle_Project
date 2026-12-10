# Checkpoint comparison

Every row uses the same 79 held-out frames and one intact-frame total-energy target per PLY.
Each repeat starts the energy-only model from the same random seed and initializes its joint model with the best energy-only checkpoint from that repeat. A difference between joint runs can reflect both the encoder warm start and the longer joint training.

| Model | Run | Epoch | Energy RMSE (kBT) | Overall position RMSE (nm) | Rim RMSE (nm) |
|---|---|---:|---:|---:|---:|
| energy only | 45-epoch trial, best validation | 41 | 38.18 | — | — |
| energy only | 500-epoch run, best validation | 252 | 27.38 | — | — |
| energy only | 1,000-epoch run, best validation | 252 | 27.38 | — | — |
| energy only | 1,000-epoch run, final checkpoint | 1000 | 29.03 | — | — |
| joint | 45-epoch trial, best validation | 45 | 27.12 | 0.614 | 1.409 |
| joint | 500-epoch run, best validation | 482 | 21.26 | 0.560 | 1.305 |
| joint | 1,000-epoch run, best validation | 991 | 20.64 | 0.555 | 1.278 |
| joint | 1,000-epoch run, final checkpoint | 1000 | 22.46 | 0.557 | 1.279 |
