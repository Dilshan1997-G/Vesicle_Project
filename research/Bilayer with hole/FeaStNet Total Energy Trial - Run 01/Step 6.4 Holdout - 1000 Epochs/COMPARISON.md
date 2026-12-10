# Checkpoints evaluated on Step 6.4

All rows use the same 101 test frames. Checkpoint selection used validation frames from Step 6.3.

| Model | Checkpoint | Epoch | Energy RMSE (kBT) | Position RMSE (nm) | Rim RMSE (nm) |
|---|---|---:|---:|---:|---:|
| energy only | Best validation | 32 | 98.81 | — | — |
| energy only | Final epoch | 1000 | 78.75 | — | — |
| joint | Best validation | 990 | 82.28 | 0.714 | 1.842 |
| joint | Final epoch | 1000 | 78.09 | 0.714 | 1.838 |
