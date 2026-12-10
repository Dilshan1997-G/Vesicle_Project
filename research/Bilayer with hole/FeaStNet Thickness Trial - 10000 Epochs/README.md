# FeaStNet thickness trial

**475 equilibration frames** from Step 6.2 frame 30 through Step 6.6. The split used 279 training, 65 validation, 79 test, and 52 gap frames. The test blocks come from the same MD trajectory.

The encoder reads the whole-vesicle mesh with the 50-node pore. The target is one half-thickness per intact frame, calculated as half the difference between the mean outer and inner PO4 radii. Training-set statistics standardize the target for z₁. The decoder uses both latent values and the supplied mesh connectivity to reconstruct lipid coordinates.

## Held-out half-thickness

| Model | Selected epoch | Epochs run | RMSE (nm) | MAE (nm) | R² |
|---|---:|---:|---:|---:|---:|
| Thickness only | 8294 | 10000 | 0.00774 | 0.00645 | 0.9946 |
| Thickness and reconstruction | 9949 | 10000 | 0.00487 | 0.00361 | 0.9979 |

The training-mean baseline has RMSE **0.11621 nm**. Measuring the input pore mesh directly gives RMSE **0.00689 nm**.

## Convergence

| Model | Training objective, first → last | Validation objective, first → selected → last |
|---|---:|---:|
| Thickness only | 0.9755 → 0.0004 | 0.8799 → 0.0022 → 0.0026 |
| Joint | 1.0225 → 0.1418 | 0.8693 → 0.1825 → 0.1826 |

The two runs have different objectives. Compare each curve within its own run. The joint model starts from the selected thickness-only checkpoint and uses a reconstruction weight of 1.

## Held-out reconstruction

The position RMSE is **0.517 nm** overall and **1.029 nm** at the pore rim. The geometric screen found triangle contacts in **79 of 79** decoded meshes.

Half-thickness measured on the decoded mesh has RMSE **0.01778 nm** from the intact MD target and **0.01560 nm** from the z₁ prediction. These are separate measurements. The loss supervises the latent prediction and the lipid positions.

## Figures

- [Training and validation learning curves](outputs/figures/learning_curves.png)
- [Joint loss components](outputs/figures/joint_loss_components.png)
- [Thickness trace, parity plot, residuals, and residual histogram](outputs/figures/held_out_thickness.png)
- [Thickness RMSE by equilibration stage](outputs/figures/thickness_error_by_stage.png)
- [Thickness of the decoded mesh](outputs/figures/decoded_thickness_agreement.png)
- [Example reconstructions and position error maps](outputs/figures/reconstruction_examples.png)
- [Position errors by mesh region](outputs/figures/reconstruction_errors.png)

## Saved run files

- `inputs/frame_thickness_and_splits.csv` contains all reference labels and split assignments.
- Each model folder contains settings, per-epoch losses, best and final checkpoints, predictions, and metrics.
- `outputs/joint/reconstructed_ply` contains the test meshes. The triangle-contact screen is in `outputs/joint/reconstruction_geometry_qc.csv`.
- `outputs/test_metrics_by_stage.csv` contains the held-out stage results.
