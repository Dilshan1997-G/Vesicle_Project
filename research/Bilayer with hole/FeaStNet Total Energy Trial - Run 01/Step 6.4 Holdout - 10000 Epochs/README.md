# FeaStNet total energy with Step 6.4 held out

The input set contains **273 equilibration frames**. The blocked split used **148 training**, **19 validation**, and **101 test** frames. **5** were excluded at boundaries. Training used Step 6.2 frames 30–100 and Step 6.3 frames 1–77. Validation used Step 6.3 frames 81–99. All 101 frames from Step 6.4 were held out. Step 6.3 frame 100 duplicates the intact geometry of Step 6.4 frame 0 and was excluded.

Training energies span **730.14–1873.23 kBT**. Test energies span **530.48–708.70 kBT**. The test evaluates predictions below the training energy range on the next stage of the same trajectory.

Each target is one total energy in kBT from the intact PO4 coordinates, using the pore dataset’s fixed Step 6.0 labels and the previous formula and coefficients. The earlier energy table used 1,377 inner and 2,172 outer lipids. This trial uses 1,430 inner and 2,119 outer. Stage and frame time match across the archive, PLY manifest, and earlier energy records. All non-rim coordinates match their archived intact frame.

## Held-out energy

| Model | Best validation epoch | Epochs run | Test RMSE (kBT) | Test MAE (kBT) | Test R² |
|---|---:|---:|---:|---:|---:|
| Energy only | 32 | 10000 | 98.81 | 85.27 | -3.154 |
| Joint | 9925 | 10000 | 29.27 | 24.16 | 0.635 |

The training-mean baseline has test RMSE **468.53 kBT**. Applying the same formula directly to the pore coordinates has test RMSE **9.53 kBT** against the intact target.

## Convergence

| Run | Training objective, first → last | Validation objective, first → best → last | Logged training time |
|---|---:|---:|---:|
| Energy only | 1.0081 → 0.0041 | 1.1202 → 0.0013 → 0.0074 | 109.9 min |
| Joint | 1.0570 → 0.2103 | 1.2365 → 0.2886 → 0.2900 | 161.6 min |

The energy-only and joint objectives have different definitions. Compare each curve within its own run.
Dashed lines mark the 45- and 500-epoch trial lengths. The dotted line marks the best validation checkpoint.

![Training and validation learning curves](outputs/figures/learning_curves.png)

[Detailed curves after epoch 45](outputs/figures/learning_curves_after_45.png)

[Best validation and final checkpoint comparison](COMPARISON.md)

[All labelled figures](Graphs%20-%20Simple%20Labels/GRAPH_GUIDE.md)

![Held-out energy curves, parity and residuals](outputs/figures/held_out_energy.png)

## Held-out reconstruction

| Region | Joint model position RMSE (nm) | Training reference RMSE (nm) |
|---|---:|---:|
| Inner away from rim | 0.724 | 1.424 |
| Outer away from rim | 0.677 | 1.186 |
| Pore rim | 1.501 | 3.103 |

Overall test position RMSE is **0.714 nm**. The nonincident triangle screen found contacts in **101 of 101** reconstructed meshes. The exported PLYs are model predictions for inspection. The decoder uses the input frame graph and the training-only reference coordinates.

![Held-out reconstruction examples](outputs/figures/reconstruction_examples.png)

![Position error by region](outputs/figures/reconstruction_errors.png)

## Run details

- The joint run starts from the best energy-only checkpoint. Both use the same frame splits. Validation energy loss selects the energy-only checkpoint, and combined validation loss selects the joint checkpoint.
- Scaling, the reference shape, and model updates use training frames. The test is within the same MD trajectory.
- Reconstructed meshes retain the supplied graph and lipid IDs. The contact screen excludes pairs sharing a vertex.
- The model folders contain settings, metrics, predictions, best and final checkpoints, and per-epoch logs.
- The input folder contains the frame-energy table, label provenance, and the mesh arrays needed to rerun training.
