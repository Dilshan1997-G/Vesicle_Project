# FeaStNet three-property latent space

Both models ran for 10,000 epochs with global mean pooling over all 3,549 nodes. The joint model starts from the best validation checkpoint of the prediction-only run. The run uses 148 training frames, 19 validation frames and 101 held-out Step 6.4 frames.

The three targets are fixed-leaflet half-thickness, the radius/orientation disagreement count and spherical mean curvature estimated from the intact leaflet radii. They are standardized with training-only statistics. The mismatch prediction is a continuous estimate of a count.

## Step 6.4 property errors

| Property | Model or baseline | Checkpoint | Epoch | RMSE | MAE | Signed bias | R² |
|---|---|---|---:|---:|---:|---:|---:|
| Half-thickness (nm) | Prediction only | Best validation | 8828 | 0.0053852 | 0.004318 | -0.00095757 | 0.981 |
| Half-thickness (nm) | Prediction only | Epoch 10,000 | 10000 | 0.015469 | 0.01259 | +0.011409 | 0.845 |
| Half-thickness (nm) | Joint model | Best validation | 9992 | 0.013944 | 0.01288 | -0.012735 | 0.874 |
| Half-thickness (nm) | Joint model | Epoch 10,000 | 10000 | 0.015015 | 0.013937 | -0.01391 | 0.854 |
| Half-thickness (nm) | Pore geometry | Baseline |  | 0.0055153 | 0.0053388 | -0.0053388 | 0.980 |
| Lipid mismatches (lipids) | Prediction only | Best validation | 8828 | 76.445 | 63.989 | -63.03 | -28.687 |
| Lipid mismatches (lipids) | Prediction only | Epoch 10,000 | 10000 | 87.716 | 73.011 | -71.899 | -38.086 |
| Lipid mismatches (lipids) | Joint model | Best validation | 9992 | 66.531 | 57.201 | -55.823 | -21.486 |
| Lipid mismatches (lipids) | Joint model | Epoch 10,000 | 10000 | 65.234 | 55.921 | -54.258 | -20.618 |
| Lipid mismatches (lipids) | Training average | Baseline |  | 126.01 | 125.22 | +125.22 | -79.658 |
| Spherical curvature (nm⁻¹) | Prediction only | Best validation | 8828 | 0.0017943 | 0.0016446 | -0.0016446 | -0.026 |
| Spherical curvature (nm⁻¹) | Prediction only | Epoch 10,000 | 10000 | 0.0017559 | 0.0016146 | -0.0016146 | 0.018 |
| Spherical curvature (nm⁻¹) | Joint model | Best validation | 9992 | 0.0010519 | 0.00096378 | -0.00096378 | 0.648 |
| Spherical curvature (nm⁻¹) | Joint model | Epoch 10,000 | 10000 | 0.0010787 | 0.00099471 | -0.00099471 | 0.629 |
| Spherical curvature (nm⁻¹) | Pore geometry | Baseline |  | 8.3932e-06 | 6.4207e-06 | +8.2736e-07 | 1.000 |

The unconstrained linear mismatch output produced negative counts on 56/101 prediction-only and 55/101 joint test frames at the selected checkpoints. These values are retained in the prediction tables and error metrics. The mismatch target has poor held-out generalization in this experiment.

Thickness and curvature baselines measure radii on the input pore mesh. The mismatch baseline predicts the mean training count, since the mesh features contain head positions and the leaflet/pore flags.

## Convergence

| Model | Selected epoch | Train loss, first → final | Validation loss, first → selected → final | Logged minutes |
|---|---:|---|---|---:|
| Prediction only | 8828 | 1.0039 → 0.0592 | 2.7118 → 0.0129 → 0.0148 | 112.56 |
| Joint model | 9992 | 1.1922 → 0.2172 | 1.2738 → 0.2852 → 0.2867 | 159.44 |

The selected epoch minimizes the model's own validation objective. Prediction-only selection uses the mean standardized property MSE. Joint selection also includes the normalized XYZ loss with weight 1. The two total losses have different definitions.

## Joint reconstruction

| Checkpoint | Overall RMSE (nm) | Inner (nm) | Outer (nm) | Pore rim (nm) | Meshes with contacts |
|---|---:|---:|---:|---:|---:|
| Best validation | 0.800 | 0.740 | 0.814 | 1.496 | 101/101 |
| Epoch 10,000 | 0.796 | 0.737 | 0.809 | 1.494 | 101/101 |

The decoder reconstructs the input pore mesh using its connectivity. The contact screen excludes face pairs that share a vertex. These results use one seed and a later stage of the same trajectory.

## Figures

- [Total loss convergence](Graphs%20-%20Simple%20Labels/01_total_loss_convergence.png)
- [Target rmse convergence](Graphs%20-%20Simple%20Labels/02_target_rmse_convergence.png)
- [Standardized property losses](Graphs%20-%20Simple%20Labels/03_standardized_property_losses.png)
- [Learning rate and xyz convergence](Graphs%20-%20Simple%20Labels/04_learning_rate_and_xyz_convergence.png)
- [Step 6 4 property curves](Graphs%20-%20Simple%20Labels/05_step_6_4_property_curves.png)
- [Predicted vs reference](Graphs%20-%20Simple%20Labels/06_predicted_vs_reference.png)
- [Signed error by frame](Graphs%20-%20Simple%20Labels/07_signed_error_by_frame.png)
- [Test error summary](Graphs%20-%20Simple%20Labels/08_test_error_summary.png)
- [Target ranges by split](Graphs%20-%20Simple%20Labels/09_target_ranges_by_split.png)
- [Latent space step 6 4](Graphs%20-%20Simple%20Labels/10_latent_space_step_6_4.png)
- [Reconstruction error](Graphs%20-%20Simple%20Labels/11_reconstruction_error.png)
- [Decoded geometry properties](Graphs%20-%20Simple%20Labels/12_decoded_geometry_properties.png)
- [Reconstruction example](Graphs%20-%20Simple%20Labels/13_reconstruction_example.png)

See [100, 1,000 and 10,000 epochs](EPOCH_COMPARISON.md) for the matched budget comparison.

## Files and reproduction

- inputs contains the joined frame targets, exact split, mesh arrays, and provenance.
- outputs/prediction_only and outputs/joint contain separate logs, checkpoints, metrics, and per-frame predictions.
- outputs/joint includes 101 verified PLY exports and contact reports per checkpoint.
- outputs/step_6_4_property_comparison.csv contains RMSE, MAE, bias, and R² for each property.

Use the feast-gpu Python environment. In a fresh copy with no outputs folder, run:

```powershell
python main.py --epochs 10000 --patience 10001 --batch 8 --heads 4 --lr 0.001 --seed 42 --weight 1
python export_results.py
python plot_results.py
```
