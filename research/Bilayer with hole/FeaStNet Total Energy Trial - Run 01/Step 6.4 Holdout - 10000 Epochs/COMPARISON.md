# Checkpoints evaluated on Step 6.4

All rows use the same 101 test frames. Checkpoint selection used validation frames from Step 6.3.

| Model | Checkpoint | Epoch | Energy RMSE (kBT) | Position RMSE (nm) | Rim RMSE (nm) |
|---|---|---:|---:|---:|---:|
| energy only | Best validation | 32 | 98.81 | — | — |
| energy only | Final epoch | 10000 | 31.45 | — | — |
| joint | Best validation | 9925 | 29.27 | 0.714 | 1.501 |
| joint | Final epoch | 10000 | 28.10 | 0.716 | 1.495 |
