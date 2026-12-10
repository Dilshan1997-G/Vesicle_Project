# FeaStNet three-property latent space

Both models ran for 100 epochs with global mean pooling over all 3,549 nodes. The joint model starts from the best validation checkpoint of the prediction-only run. The run uses 148 training frames, 19 validation frames and 101 held-out Step 6.4 frames.

The three targets are fixed-leaflet half-thickness, the radius/orientation disagreement count and spherical mean curvature estimated from the intact leaflet radii. They are standardized with training-only statistics. The mismatch prediction is a continuous estimate of a count.

## Step 6.4 property errors

| Property | Model or baseline | Checkpoint | Epoch | RMSE | MAE | Signed bias | R² |
|---|---|---|---:|---:|---:|---:|---:|
| Half-thickness (nm) | Prediction only | Best validation | 20 | 0.06229 | 0.058918 | -0.058918 | -1.517 |
| Half-thickness (nm) | Prediction only | Epoch 100 | 100 | 0.070433 | 0.067655 | -0.067655 | -2.218 |
| Half-thickness (nm) | Joint model | Best validation | 44 | 0.05146 | 0.048309 | -0.048309 | -0.718 |
| Half-thickness (nm) | Joint model | Epoch 100 | 100 | 0.058274 | 0.05587 | -0.05587 | -1.203 |
| Half-thickness (nm) | Pore geometry | Baseline |  | 0.0055153 | 0.0053388 | -0.0053388 | 0.980 |
| Lipid mismatches (lipids) | Prediction only | Best validation | 20 | 69.552 | 69.091 | +69.091 | -23.574 |
| Lipid mismatches (lipids) | Prediction only | Epoch 100 | 100 | 75.626 | 75.201 | +75.201 | -28.054 |
| Lipid mismatches (lipids) | Joint model | Best validation | 44 | 64.744 | 64.292 | +64.292 | -20.294 |
| Lipid mismatches (lipids) | Joint model | Epoch 100 | 100 | 65.851 | 65.414 | +65.414 | -21.029 |
| Lipid mismatches (lipids) | Training average | Baseline |  | 126.01 | 125.22 | +125.22 | -79.658 |
| Spherical curvature (nm⁻¹) | Prediction only | Best validation | 20 | 0.0011437 | 0.00098091 | -0.00097523 | 0.583 |
| Spherical curvature (nm⁻¹) | Prediction only | Epoch 100 | 100 | 0.0015917 | 0.0014909 | -0.0014909 | 0.193 |
| Spherical curvature (nm⁻¹) | Joint model | Best validation | 44 | 0.00078481 | 0.00064818 | -0.00058269 | 0.804 |
| Spherical curvature (nm⁻¹) | Joint model | Epoch 100 | 100 | 0.0012867 | 0.0011885 | -0.0011885 | 0.473 |
| Spherical curvature (nm⁻¹) | Pore geometry | Baseline |  | 8.3932e-06 | 6.4207e-06 | +8.2736e-07 | 1.000 |

Thickness and curvature baselines measure radii on the input pore mesh. The mismatch baseline predicts the mean training count, since the mesh features contain head positions and the leaflet/pore flags.

## Convergence

| Model | Selected epoch | Train loss, first → final | Validation loss, first → selected → final | Logged minutes |
|---|---:|---|---|---:|
| Prediction only | 20 | 1.0039 → 0.1594 | 2.7118 → 0.5284 → 0.7023 | 1.14 |
| Joint model | 44 | 1.1948 → 0.5115 | 2.0806 → 1.0111 → 1.0735 | 1.66 |

The selected epoch minimizes the model's own validation objective. Prediction-only selection uses the mean standardized property MSE. Joint selection also includes the normalized XYZ loss with weight 1. The two total losses have different definitions.

## Joint reconstruction

| Checkpoint | Overall RMSE (nm) | Inner (nm) | Outer (nm) | Pore rim (nm) | Meshes with contacts |
|---|---:|---:|---:|---:|---:|
| Best validation | 0.874 | 0.905 | 0.774 | 2.471 | 101/101 |
| Epoch 100 | 0.853 | 0.888 | 0.753 | 2.393 | 101/101 |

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

## Files and reproduction

- inputs contains the joined frame targets, exact split, mesh arrays, and provenance.
- outputs/prediction_only and outputs/joint contain separate logs, checkpoints, metrics, and per-frame predictions.
- outputs/joint includes 101 verified PLY exports and contact reports per checkpoint.
- outputs/step_6_4_property_comparison.csv contains RMSE, MAE, bias, and R² for each property.

Use the feast-gpu Python environment. In a fresh copy with no outputs folder, run:

```powershell
python main.py --epochs 100 --patience 101 --batch 8 --heads 4 --lr 0.001 --seed 42 --weight 1
python export_results.py
python plot_results.py
```
