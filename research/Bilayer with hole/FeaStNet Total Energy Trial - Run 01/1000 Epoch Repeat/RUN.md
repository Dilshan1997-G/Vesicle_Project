# Run the FeaStNet trial in VS Code

Open this folder in VS Code and select the existing **feast-gpu** interpreter. The saved input arrays and total-energy table are enough to rerun the trial.

```powershell
python -B main.py --stage smoke
python -B main.py --stage train --epochs 1000 --patience 1001 --output outputs_repeat
python -B visualization.py --output outputs_repeat
```

The main script refuses to reuse an existing training output directory. Results are reproducible in configuration and frame splits. CUDA floating-point reductions can lead to small run-to-run differences.

The delivered run stores the selected validation checkpoints in best.pt and the epoch-1000 checkpoints in final.pt. Run python -B compare_run.py in the delivered folder to reproduce the comparison table from those files.

To rebuild the compact input arrays from the project files, open the project copy of this folder and use the paths below.

```powershell
$pore = "../../Full Dataset - Run 02"
$archive = "../../../Separate Leaflet Meshes and Quality Checks/results/run_20261108_184458"
$energy = "../../../../Both_Leaflets_Energy_FeASTNet_Workflow/06_All_Stages_Original_Energy"
python -B main.py --stage prepare --pore $pore --archive $archive --energy $energy
```

The first-stage encoder uses three FeaStConv layers with 32, 64, and 128 channels and separate average pooling by leaflet. The joint model uses two FeaStConv decoder layers. It starts from a mean coordinate template built only from training frames and uses the supplied graph, leaflet labels, rim flags, lipid IDs, and both latent variables. Losses use one standardized total-energy scalar and the mean squared lipid displacement scaled by the training template error. This trial assigns a reconstruction weight of 1.

The trained checkpoints contain model parameters and settings. Inference rebuilds the model using the saved training reference computed by the data loader, then loads a checkpoint state. The report generator produces binary PLYs in nanometers, with the same topology and lipid IDs as the supplied inputs.
