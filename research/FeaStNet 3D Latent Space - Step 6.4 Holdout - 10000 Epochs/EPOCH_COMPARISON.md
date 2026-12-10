# Training-budget comparison

All three trials use identical mesh arrays, target labels and train/validation/test splits. Each starts a fresh prediction-only model with seed 42. Each joint stage starts from its trial's validation-selected prediction checkpoint. Matching the seed does not guarantee bitwise-identical CUDA runs.

| Property | Model | Checkpoint | 100 epochs | 1,000 epochs | 10,000 epochs |
|---|---|---|---:|---:|---:|
| Half-thickness (nm) | Prediction only | best | 0.0622902 | 0.0612149 | 0.00538515 |
| Half-thickness (nm) | Prediction only | final | 0.070433 | 0.0591472 | 0.0154695 |
| Half-thickness (nm) | Joint model | best | 0.0514603 | 0.0436583 | 0.0139445 |
| Half-thickness (nm) | Joint model | final | 0.0582736 | 0.0446699 | 0.0150148 |
| Lipid mismatches (lipids) | Prediction only | best | 69.5523 | 71.51 | 76.4453 |
| Lipid mismatches (lipids) | Prediction only | final | 75.6262 | 69.104 | 87.7164 |
| Lipid mismatches (lipids) | Joint model | best | 64.7441 | 54.723 | 66.5312 |
| Lipid mismatches (lipids) | Joint model | final | 65.851 | 55.1479 | 65.2339 |
| Spherical curvature (nm⁻¹) | Prediction only | best | 0.00114371 | 0.0010129 | 0.00179429 |
| Spherical curvature (nm⁻¹) | Prediction only | final | 0.00159171 | 0.00117308 | 0.00175593 |
| Spherical curvature (nm⁻¹) | Joint model | best | 0.000784811 | 0.000944198 | 0.00105192 |
| Spherical curvature (nm⁻¹) | Joint model | final | 0.00128666 | 0.00100532 | 0.00107871 |

| Joint reconstruction | Checkpoint | 100 epochs | 1,000 epochs | 10,000 epochs |
|---|---|---:|---:|---:|
| Overall RMSE (nm) | best | 0.8737 | 0.8219 | 0.7996 |
| Overall RMSE (nm) | final | 0.8528 | 0.8233 | 0.7956 |
| Pore-rim RMSE (nm) | best | 2.471 | 2.186 | 1.496 |
| Pore-rim RMSE (nm) | final | 2.393 | 2.183 | 1.494 |
| Meshes with contacts | best | 101 | 101 | 101 |
| Meshes with contacts | final | 101 | 101 | 101 |

[Comparison graph](Graphs%20-%20Simple%20Labels/14_epoch_budget_comparison.png)
