# Figures for the professor

These figures use the completed 10,000-epoch FeaStNet experiment with global mean pooling.

- Figures 01–03 show each parameter across all 101 held-out Step 6.4 frames.
- Black shows the original intact MD value, blue shows the parameter-only model, and orange shows the joint model.
- Both prediction curves use the model's validation-selected checkpoint. The parameter-only checkpoint is epoch 8,828 and the joint checkpoint is epoch 9,992.
- The joint curve shows the value predicted by the latent coordinate. Geometric measurements on reconstructed meshes are available in the original run's figures.
- Figures 04–06 show training and validation RMSE through all 10,000 epochs, with one panel for each model. Lower values indicate more accurate predictions.
- Figure 07 shows total learning loss. Each model's checkpoint minimizes its own total validation loss. The parameter-only loss is the mean standardized property MSE. The joint loss also includes normalized XYZ reconstruction error.
- All axes use linear scales and the curves show logged values directly.
- Thickness is half the difference between fixed-leaflet mean radii. Mismatches count disagreements between radius-based and orientation-based leaflet labels. Curvature is the spherical mean estimate 2/(inner radius + outer radius).
- The mismatch output is unconstrained. Negative counts occur in 56/101 parameter-only and 55/101 joint test predictions at these checkpoints and are visible in the graph.
- plotted_parameter_values.csv contains the exact frame-by-frame values used in Figures 01–03.

Original experiment folder

C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026\FeaStNet 3D Latent Space - Step 6.4 Holdout - 10000 Epochs
