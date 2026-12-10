## 100 versus 1,000 epochs

Both trials use identical input mesh arrays, original MD targets and frame splits. Each trial starts with a fresh prediction-only model using seed 42. The joint stage of each trial starts from that trial's own validation-selected prediction checkpoint. Matching the seed does not guarantee bitwise-identical CUDA runs.

| Property | Model | Checkpoint | 100-epoch run RMSE | 1,000-epoch run RMSE |
|---|---|---|---:|---:|
| Half-thickness (nm) | Prediction only | Best validation | 0.06229 | 0.061215 |
| Half-thickness (nm) | Prediction only | Final epoch | 0.070433 | 0.059147 |
| Half-thickness (nm) | Joint model | Best validation | 0.05146 | 0.043658 |
| Half-thickness (nm) | Joint model | Final epoch | 0.058274 | 0.04467 |
| Lipid mismatches (lipids) | Prediction only | Best validation | 69.552 | 71.51 |
| Lipid mismatches (lipids) | Prediction only | Final epoch | 75.626 | 69.104 |
| Lipid mismatches (lipids) | Joint model | Best validation | 64.744 | 54.723 |
| Lipid mismatches (lipids) | Joint model | Final epoch | 65.851 | 55.148 |
| Spherical curvature (nm⁻¹) | Prediction only | Best validation | 0.0011437 | 0.0010129 |
| Spherical curvature (nm⁻¹) | Prediction only | Final epoch | 0.0015917 | 0.0011731 |
| Spherical curvature (nm⁻¹) | Joint model | Best validation | 0.00078481 | 0.0009442 |
| Spherical curvature (nm⁻¹) | Joint model | Final epoch | 0.0012867 | 0.0010053 |

| Joint checkpoint | 100 epochs, overall / rim (nm) | 1,000 epochs, overall / rim (nm) |
|---|---:|---:|
| Best validation | 0.874 / 2.471 | 0.822 / 2.186 |
| Final epoch | 0.853 / 2.393 | 0.823 / 2.183 |

[Comparison graph](Graphs%20-%20Simple%20Labels/14_100_vs_1000_epochs.png)
