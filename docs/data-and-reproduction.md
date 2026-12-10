# Data and reproduction

## Inputs excluded from Git

The source workspace contained 39,534 files totaling 12,591,480,606 bytes at preparation time. Only selected Python and Markdown files are copied. Bulk simulation data, CSV tables, mesh files, NumPy archives, trained weights, images, logs and archives remain in the original workspace. No originals are moved or deleted.

Folders whose names contain `result`, `graph`, `__pycache__`, `.git`, `smoke`, `checkpoint` or `cache` are excluded from this initial source snapshot, including any code inside those folders. The manifest lists every included file. This is deliberately an initial curated snapshot rather than a full backup.

## Running the first workflow

Use `research/Bilayer details/main.py` with an explicit `--data-dir` to the authorized local GROMACS directory. Each simulation stage needs its expected topology and trajectory. See `utils/dataset.py` for exact stage names and expected inputs. Keep trajectories local.

Run each experiment from its own directory because scripts reuse module names such as `utils` and `models`. Do not combine their modules into one Python package without checking imports and scientific behavior.

## FeaStNet trials

Original RUN files may refer to `inputs/`, sibling result directories, precomputed labels, meshes and fitted target scalers. Those assets are omitted here. Recover or regenerate the exact split assignments, training-only scalers and preprocessing inputs before comparing models. Do not infer reproducibility from the presence of scripts alone.

## Observed local environment

The existing `feast-gpu` environment reports:

| Package | Observed version |
| --- | --- |
| MDAnalysis | 2.10.0 |
| NumPy | 2.0.1 |
| SciPy | 1.16.0 |
| Matplotlib | 3.10.0 |
| Pillow | 11.0.0 |
| h5py | 3.13.0 |
| PyTorch | 2.5.1+cu121 |
| PyTorch Geometric | 2.6.1 |
| trimesh | 4.7.3 |

These are an environment observation, not a complete dependency lock or a claim that every experiment was run with these versions. Record dataset identifiers, code commit, environment, random seeds and split definitions with any future reported results.
