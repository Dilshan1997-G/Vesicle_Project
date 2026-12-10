# Run from VS Code

Select the existing `feast-gpu` interpreter. Open a PowerShell terminal in the saved `Full Dataset - Run 01` folder. The commands below put a repeat run in a new folder beside this one.

```powershell
$archive = "../../Separate Leaflet Meshes and Quality Checks/results/run_20261108_184458"
$out = "../Full Dataset - Run 02"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
if (Test-Path -LiteralPath $out) { throw "Choose a new run folder." }
New-Item -ItemType Directory -Path "$out/reports" | Out-Null
python -B code/containment.py --archive $archive --output "$out/reports/hull_screen.csv" --workers 6
if ($LASTEXITCODE -ne 0) { throw "Hull screen failed." }
python -B code/full_run.py --archive $archive --output $out --workers 6
if ($LASTEXITCODE -ne 0) { throw "Mesh run failed." }
python -B code/finish_run.py --archive $archive --output $out
```

The relative archive path assumes the usual project layout. If running from a workspace copy, set `$archive` to the absolute path of the original archive. The Python scripts use NumPy, SciPy, h5py, and Matplotlib. All PLYs use binary little-endian storage, so use a reader that handles binary PLY and preserves its custom properties.
