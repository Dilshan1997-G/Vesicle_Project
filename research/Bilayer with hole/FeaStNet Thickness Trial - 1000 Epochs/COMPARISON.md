# Thickness trial at 45 and 1,000 epochs

Both runs used the same 475 pore meshes, intact-MD labels, and temporal split. Each joint model starts from the best thickness-only checkpoint of its own run.

| Model | Epochs run | Best epoch | Test half-thickness RMSE (nm) | Test half-thickness MAE (nm) | Test R² |
|---|---:|---:|---:|---:|---:|
| Thickness only | 45 | 9 | 0.01226 | 0.01052 | 0.9865 |
| Thickness only | 1000 | 9 | 0.01226 | 0.01052 | 0.9865 |
| Joint model | 45 | 42 | 0.01456 | 0.01106 | 0.9810 |
| Joint model | 1000 | 991 | 0.01305 | 0.00961 | 0.9847 |

## Joint-model reconstruction

| Epochs run | Position RMSE (nm) | Pore-rim RMSE (nm) | Decoded vs. intact half-thickness RMSE (nm) | Decoded vs. z₁ half-thickness RMSE (nm) |
|---|---:|---:|---:|---:|
| 45 | 0.6124 | 1.3826 | 0.06777 | 0.07308 |
| 1000 | 0.5420 | 1.1754 | 0.00956 | 0.00493 |

[Validation curves and selected checkpoints](outputs/figures/convergence_45_vs_1000.png)

[All 1,000-epoch results and figures](README.md)
