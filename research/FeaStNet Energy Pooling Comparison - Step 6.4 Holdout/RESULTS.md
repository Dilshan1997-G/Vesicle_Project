# FeaStNet energy-only pooling comparison

The global mean averages the 128 features over the whole connected pore mesh. The previous model averages each leaflet separately and concatenates the two summaries. The downstream input width changes from 256 to 128, reducing the first pooled linear layer by 16,384 weights.

Both runs use the same intact-frame energy labels and pore graphs, 148 training frames from Steps 6.2 and 6.3, 19 validation frames from Step 6.3, and all 101 Step 6.4 test frames. Five boundary and gap frames are excluded. The split, seed, batch size, optimizer, scheduler, and 10,000-epoch budget match the previous energy-only run. Step 6.4 is below the training energy range.

The loss is mean squared error on total energy standardized with the training mean (1054.395 kBT) and standard deviation (306.099 kBT). Both models use seed 42, batch size 8, four FeaStConv heads, AdamW at 0.001 with weight decay 0.0001, and ReduceLROnPlateau with factor 0.5, patience 4, and minimum learning rate 0.00001.

## Step 6.4 test results

| Pooling method or baseline | Checkpoint | Epoch | RMSE (kBT) | MAE (kBT) | Mean signed error (kBT) | R² |
|---|---|---:|---:|---:|---:|---:|
| Separate leaflet pooling | Best validation | 32 | 98.81 | 85.27 | -85.27 | -3.154 |
| Separate leaflet pooling | Epoch 10,000 | 10000 | 31.45 | 27.66 | +1.38 | 0.579 |
| Global mean pooling | Best validation | 15 | 75.72 | 63.25 | -63.23 | -1.440 |
| Global mean pooling | Epoch 10,000 | 10000 | 43.54 | 37.92 | -14.95 | 0.193 |
| Direct geometric formula | Baseline |  | 9.53 | 9.12 | +9.12 | 0.961 |
| Training mean | Baseline |  | 468.53 | 466.02 | +466.02 | -92.405 |

At **best validation**, global pooling had **23.08 kBT** lower test RMSE than separate pooling.

At **epoch 10,000**, global pooling had **12.09 kBT** higher test RMSE than separate pooling.

Checkpoint selection uses the Step 6.3 validation loss. Epoch 10,000 is the prespecified end of training. These are single-seed results for the next stage of the same trajectory.

## Convergence and runtime

| Pooling | Training loss, first → last | Validation loss, first → best → last | Logged training time |
|---|---|---|---:|
| Separate leaflet pooling | 1.00808 → 0.00408507 | 1.12022 → 0.00130676 → 0.00742829 | 109.9 min |
| Global mean pooling | 1.00809 → 0.00894251 | 0.979076 → 0.00117671 → 0.0201432 | 108.5 min |

## Graphs

- [Standardized training and validation loss](Graphs%20-%20Simple%20Labels/01_learning_objective.png)
- [Training and validation RMSE in kBT](Graphs%20-%20Simple%20Labels/02_energy_error_during_training.png)
- [Learning-rate schedule](Graphs%20-%20Simple%20Labels/03_learning_rate.png)
- [Energy versus Step 6.4 frame](Graphs%20-%20Simple%20Labels/04_step_6_4_total_energy.png)
- [Predicted versus reference energy](Graphs%20-%20Simple%20Labels/05_predicted_vs_reference.png)
- [Signed error versus frame](Graphs%20-%20Simple%20Labels/06_residual_by_frame.png)
- [Signed error distribution](Graphs%20-%20Simple%20Labels/07_residual_distribution.png)
- [Test RMSE by checkpoint](Graphs%20-%20Simple%20Labels/08_test_error_summary.png)
- [Energy RMSE by stage and split](Graphs%20-%20Simple%20Labels/09_energy_error_by_stage.png)
- [Reference energy ranges](Graphs%20-%20Simple%20Labels/10_energy_ranges_by_split.png)

## Saved files

- The inputs folder contains the matched mesh arrays, target energies, split and provenance.
- Each method has its per-epoch history, settings, validation-selected and final checkpoints, metrics and predictions.
- The outputs folder contains the checkpoint comparison, all test predictions side by side by frame key, and convergence snapshots.

To reproduce global training in the same feast-gpu environment, run the following in a fresh output directory.

```powershell
python main.py --epochs 10000 --patience 10001 --batch 8 --heads 4 --lr 0.001 --seed 42 --output outputs_repeat
```

The baseline architecture is included in models/separate_leaflet_networks.py, and its existing run artifacts are copied into outputs/separate_leaflet_pooling. Run python evaluate_final.py and python compare_pooling.py after the primary run has finished to regenerate this comparison.
