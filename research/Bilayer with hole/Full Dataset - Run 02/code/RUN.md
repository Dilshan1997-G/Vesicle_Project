# Run from VS Code

Use the existing `feast-gpu` interpreter. Open a PowerShell terminal in the saved `Full Dataset - Run 02` folder. The commands below put a repeat run beside this one.

```powershell
$archive = "../../Separate Leaflet Meshes and Quality Checks/results/run_20261108_184458"
$reference = "../Full Dataset - Run 01"
$out = "../Full Dataset - Run 03"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B code/export_all.py --archive $archive --reference $reference --output $out --workers 16
if ($LASTEXITCODE -ne 0) { throw "Mesh export failed." }
python -B code/export_all.py --archive $archive --reference $reference --output $out --workers 12 --refine-contacts
if ($LASTEXITCODE -ne 0) { throw "Contact refinement failed." }
python -B code/audit_all.py --archive $archive --reference "$reference/passed" --output $out
```

The code uses NumPy, SciPy, h5py, and Matplotlib. Adjust the worker count for your machine. For a quick trial, use `--sample-per-stage 16` with a new output folder. The full-run auditor expects all 34,937 archive frames. The export code writes block checkpoints, then combines them into the final frame manifest.

PLYs are binary little-endian, in nanometers. Use a reader that preserves the `resid`, `leaflet`, `pore_support`, and face `region` properties. The pore is an edited geometric feature and does not assign a new energy or implement lipid motion.
