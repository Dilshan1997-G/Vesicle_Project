# FeaStNet total-energy trial

The input set contains **475 equilibration frames**. The blocked split used **279 training**, **65 validation**, and **79 test** frames. **52** were kept out as temporal gaps.

Each target is one total energy in kBT from the intact PO4 coordinates, using the pore dataset’s fixed Step 6.0 labels and the previous formula and coefficients. The earlier energy table used 1,377 inner and 2,172 outer lipids. This trial uses 1,430 inner and 2,119 outer. Stage and frame time match across the archive, PLY manifest, and earlier energy records. All non-rim coordinates match their archived intact frame.

## Held-out energy

| Model | Best validation epoch | Epochs run | Test RMSE (kBT) | Test MAE (kBT) | Test R² |
|---|---:|---:|---:|---:|---:|
| Energy only | 252 | 1000 | 27.38 | 20.93 | 0.968 |
| Joint | 991 | 1000 | 20.64 | 14.22 | 0.982 |

The training-mean baseline has test RMSE **195.86 kBT**. Applying the same formula directly to the pore coordinates has test RMSE **11.89 kBT** against the intact target.

## Convergence

| Run | Training objective, first → last | Validation objective, first → best |
|---|---:|---:|
| Energy only | 0.9967 → 0.0030 | 0.4630 → 0.0040 |
| Joint | 1.0251 → 0.1685 | 0.8901 → 0.2117 |

The energy-only and joint objectives have different definitions. Compare each curve within its own run.
Dashed lines mark the 45- and 500-epoch trial lengths. The dotted line marks the best validation checkpoint.

![Training and validation learning curves](outputs/figures/learning_curves.png)

[Detailed curves after epoch 45](outputs/figures/learning_curves_after_45.png)

[Comparison with the 45- and 500-epoch runs and the final checkpoints](COMPARISON.md)

![Held-out energy curves, parity and residuals](outputs/figures/held_out_energy.png)

## Held-out reconstruction

| Region | Joint model position RMSE (nm) | Training reference RMSE (nm) |
|---|---:|---:|
| Inner away from rim | 0.543 | 1.136 |
| Outer away from rim | 0.535 | 1.011 |
| Pore rim | 1.278 | 2.671 |

Overall test position RMSE is **0.555 nm**. The nonincident triangle screen found contacts in **79 of 79** reconstructed meshes. The exported PLYs are model predictions for inspection. The decoder uses the input frame graph and the training-only reference coordinates.

![Held-out reconstruction examples](outputs/figures/reconstruction_examples.png)

![Position error by region](outputs/figures/reconstruction_errors.png)

## Run details

- The joint run starts from the best energy-only checkpoint. Both use the same frame splits. Validation energy loss selects the energy-only checkpoint, and combined validation loss selects the joint checkpoint.
- Scaling, the reference shape, and model updates use training frames. The test is within the same MD trajectory.
- Reconstructed meshes retain the supplied graph and lipid IDs. The contact screen excludes pairs sharing a vertex.
- The model folders contain settings, metrics, predictions, best and final checkpoints, and per-epoch logs.
- The input folder contains the frame-energy table, label provenance, and the mesh arrays needed to rerun training.
