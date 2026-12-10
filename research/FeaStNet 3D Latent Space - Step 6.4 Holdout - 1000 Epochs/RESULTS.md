# FeaStNet three-property latent space

Both models ran for 1,000 epochs with global mean pooling over all 3,549 nodes. The joint model starts from the best validation checkpoint of the prediction-only run. The run uses 148 training frames, 19 validation frames and 101 held-out Step 6.4 frames.

The three targets are fixed-leaflet half-thickness, the radius/orientation disagreement count and spherical mean curvature estimated from the intact leaflet radii. They are standardized with training-only statistics. The mismatch prediction is a continuous estimate of a count.

## Step 6.4 property errors

| Property | Model or baseline | Checkpoint | Epoch | RMSE | MAE | Signed bias | R² |
|---|---|---|---:|---:|---:|---:|---:|
| Half-thickness (nm) | Prediction only | Best validation | 18 | 0.061215 | 0.057571 | -0.057571 | -1.431 |
| Half-thickness (nm) | Prediction only | Epoch 1,000 | 1000 | 0.059147 | 0.056771 | -0.056771 | -1.270 |
| Half-thickness (nm) | Joint model | Best validation | 990 | 0.043658 | 0.041724 | -0.041724 | -0.237 |
| Half-thickness (nm) | Joint model | Epoch 1,000 | 1000 | 0.04467 | 0.042806 | -0.042806 | -0.294 |
| Half-thickness (nm) | Pore geometry | Baseline |  | 0.0055153 | 0.0053388 | -0.0053388 | 0.980 |
| Lipid mismatches (lipids) | Prediction only | Best validation | 18 | 71.51 | 71.031 | +71.031 | -24.977 |
| Lipid mismatches (lipids) | Prediction only | Epoch 1,000 | 1000 | 69.104 | 68.685 | +68.685 | -23.259 |
| Lipid mismatches (lipids) | Joint model | Best validation | 990 | 54.723 | 54.105 | +54.105 | -14.213 |
| Lipid mismatches (lipids) | Joint model | Epoch 1,000 | 1000 | 55.148 | 54.531 | +54.531 | -14.450 |
| Lipid mismatches (lipids) | Training average | Baseline |  | 126.01 | 125.22 | +125.22 | -79.658 |
| Spherical curvature (nm⁻¹) | Prediction only | Best validation | 18 | 0.0010129 | 0.00084452 | -0.00080236 | 0.673 |
| Spherical curvature (nm⁻¹) | Prediction only | Epoch 1,000 | 1000 | 0.0011731 | 0.0010833 | -0.0010833 | 0.562 |
| Spherical curvature (nm⁻¹) | Joint model | Best validation | 990 | 0.0009442 | 0.00084498 | -0.00084498 | 0.716 |
| Spherical curvature (nm⁻¹) | Joint model | Epoch 1,000 | 1000 | 0.0010053 | 0.00091422 | -0.00091422 | 0.678 |
| Spherical curvature (nm⁻¹) | Pore geometry | Baseline |  | 8.3932e-06 | 6.4207e-06 | +8.2736e-07 | 1.000 |

Thickness and curvature baselines measure radii on the input pore mesh. The mismatch baseline predicts the mean training count, since the mesh features contain head positions and the leaflet/pore flags.

## Convergence

| Model | Selected epoch | Train loss, first → final | Validation loss, first → selected → final | Logged minutes |
|---|---:|---|---|---:|
| Prediction only | 18 | 1.0039 → 0.1478 | 2.7118 → 0.5310 → 0.6063 | 11.60 |
| Joint model | 990 | 1.1880 → 0.4474 | 2.0512 → 0.8690 → 0.8835 | 16.80 |

The selected epoch minimizes the model's own validation objective. Prediction-only selection uses the mean standardized property MSE. Joint selection also includes the normalized XYZ loss with weight 1. The two total losses have different definitions.

## Joint reconstruction

| Checkpoint | Overall RMSE (nm) | Inner (nm) | Outer (nm) | Pore rim (nm) | Meshes with contacts |
|---|---:|---:|---:|---:|---:|
| Best validation | 0.822 | 0.867 | 0.726 | 2.186 | 101/101 |
| Epoch 1,000 | 0.823 | 0.870 | 0.726 | 2.183 | 101/101 |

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

See [100 versus 1,000 epochs](100_vs_1000_EPOCHS.md) for the matched budget comparison.

## Files and reproduction

- inputs contains the joined frame targets, exact split, mesh arrays, and provenance.
- outputs/prediction_only and outputs/joint contain separate logs, checkpoints, metrics, and per-frame predictions.
- outputs/joint includes 101 verified PLY exports and contact reports per checkpoint.
- outputs/step_6_4_property_comparison.csv contains RMSE, MAE, bias, and R² for each property.

Use the feast-gpu Python environment. In a fresh copy with no outputs folder, run:

```powershell
python main.py --epochs 1000 --patience 1001 --batch 8 --heads 4 --lr 0.001 --seed 42 --weight 1
python export_results.py
python plot_results.py
```
