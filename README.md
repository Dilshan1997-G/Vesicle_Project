# Vesicle membrane analysis

Private research source collection for molecular dynamics analysis of lipid vesicles and exploratory FeaStNet models. It covers leaflet assignment, geometry, mesh validation, temporal membership, and learned representations of membrane structure.

## Start here

The first documented workflow is [Bilayer details](research/Bilayer%20details/README.md). It counts inner, outer and uncertain lipid assignments in each saved simulation frame. Uncertain assignments remain explicit; changes in assignment alone do not establish physical lipid transfer.

```powershell
conda activate feast-gpu
cd "research/Bilayer details"
python -B main.py --data-dir "C:\path\to\gromacs" --max-frames 3 --output-dir smoke_results
```

Replace the dataset path with the authorized local GROMACS dataset. This command processes up to three frames per available stage. Read the workflow README for stage selection and interpretation before running a full analysis.

## Organization

- `research/`: original experiment directories, source scripts and selected documentation. Directory names and local imports are preserved to minimize changes to the scientific workflows.
- `docs/source-manifest.json`: copied paths, byte sizes and SHA-256 hashes for provenance.
- `docs/preparation-checks.json`: source inventory, syntax checks and detected import roots.
- `docs/project-index.md`: links to included study directories.
- `docs/data-and-reproduction.md`: missing inputs, environment and reproduction boundaries.
- `requirements.txt`: analysis dependencies; `requirements-ml.txt` adds ML dependencies.

## Environment

Use the existing `feast-gpu` environment for the first checks. The dependency files list direct imports; they are not a fully resolved lockfile. The preparation record lists versions observed in the local environment. A clean installation of these requirements has not been validated.

Analysis uses MDAnalysis, NumPy, SciPy and Matplotlib. Some workflows additionally use Pillow and HDF5. FeaStNet experiments use PyTorch, PyTorch Geometric and trimesh; choose a PyTorch build compatible with your hardware before installing ML dependencies.

## Reproduction status

This is a source snapshot, not a complete data archive. Original trajectories, meshes, arrays, input labels, checkpoints and generated results are excluded. Some scripts still reference original absolute paths or sibling experiment outputs. Historical README and RUN instructions describe the original workspace and may require those excluded inputs; they are not evidence of a fresh reproduction from this repository.

Static syntax and source-copy checks are recorded in `docs/preparation-checks.json`. Validation does not establish scientific accuracy or reproduce the original simulation and training results. Run large analyses only after verifying input paths and output locations; some scripts overwrite prior files.

## Research status and release

Keep this repository private while research is unpublished. Review research ownership, collaborator approval, third-party attribution, dataset terms and licensing before public release. No license or permission to redistribute third-party material is implied. Original source files remain unchanged in this snapshot.
