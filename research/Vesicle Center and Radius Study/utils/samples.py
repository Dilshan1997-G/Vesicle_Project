import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np

from .dataset import load_stage, open_trajectory, source_record
from .geometry import classify, minimum_image


SELECTION = {
    'step6.0_minimization': [0], 'step6.1_minimization': [0],
    'step6.2_equilibration': [0, 10, 24, 25, 26, 27, 28, 35, 50, 75, 100],
    'step6.3_equilibration': [0, 25, 48, 49, 50, 51, 52, 75, 100],
    'step6.4_equilibration': [0, 25, 50, 75, 100], 'step6.5_equilibration': [50],
    'step6.6_equilibration': [0, 50, 100],
    'step7_production': [0, 98, 99, 100, 101, 102, 2500, 4458],
    'step7_production_longrun': [5000], 'step7_production_longrun_again': [5000],
    'step7_production_longrun_3rd': [5000],
}


def prepare(args):
    folder = Path(args.snapshot_dir)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, frames in SELECTION.items():
        missing = [f for f in frames if not (folder / '{}_{:05d}.npz'.format(name, f)).exists()]
        if not missing:
            continue
        print('Reading original MD: ' + name, flush=True)
        stage = load_stage(args.data_dir, name)
        universe = mda.Universe(str(stage['topology']))
        lipids = universe.select_atoms('resname DLPC')
        atom_ids = lipids.indices
        # Map each lipid bead to its own residue's PO4 anchor. Each small lipid
        # is made whole locally, then placed in the common vesicle image.
        owners = np.searchsorted(stage['identities'][:, 0], lipids.resindices)
        np.testing.assert_array_equal(stage['identities'][owners, 0], lipids.resindices)
        masses = lipids.masses.astype(float)
        universe.load_new(np.zeros((1, stage['n_atoms'], 3), dtype=np.float32),
                          format=mda.coordinates.memory.MemoryReader)
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError('Positive finite lipid-bead masses are required.')
        sources = [source_record(stage[k]) for k in ['topology', 'trajectory']]
        with open_trajectory(stage['trajectory']) as reader:
            assert reader.n_atoms == stage['n_atoms']
            for f in range(max(missing) + 1):
                frame = reader.read()
                if f not in missing:
                    continue
                old = classify(frame.x, frame.box, stage['indices'])
                raw_heads = frame.x[stage['indices'][:, 0]].astype(float)
                head_to_bead = minimum_image(frame.x[atom_ids] - raw_heads[owners], frame.box)
                max_bead_distance = float(np.linalg.norm(head_to_bead, axis=1).max())
                if max_bead_distance > 5:
                    raise ValueError('Lipid extent exceeds the compact-molecule reconstruction check.')
                whole_lipid_beads = old['relative'][owners] + head_to_bead
                po4_center = old['relative'].mean(axis=0)
                mass_center = np.average(whole_lipid_beads, axis=0, weights=masses)
                # Independent implementation check using the same reconstructed
                # bead coordinates and MDAnalysis's AtomGroup mass-center API.
                universe.atoms.positions = np.zeros((stage['n_atoms'], 3), dtype=np.float32)
                universe.atoms[atom_ids].positions = whole_lipid_beads * 10
                reference_com = universe.atoms[atom_ids].center_of_mass() / 10
                np.testing.assert_allclose(mass_center, reference_com, atol=1e-6, rtol=0)
                a = minimum_image(frame.x[stage['indices'][:, 1]] - raw_heads, frame.box)
                b = minimum_image(frame.x[stage['indices'][:, 2]] - raw_heads, frame.box)
                direction = -(a + b) / 2
                np.savez_compressed(folder / '{}_{:05d}.npz'.format(name, f),
                                    head_nm=old['relative'], direction_nm=direction, box_nm=frame.box,
                                    po4_center_nm=po4_center, lipid_com_nm=mass_center,
                                    center_reference_global_nm=old['center'],
                                    old_midpoint_threshold_nm=old['threshold'],
                                    original_labels=old['labels'], resids=stage['identities'][:, 1],
                                    residue_indices=stage['identities'][:, 0], stage=name, frame=f,
                                    time_ps=frame.time, lipid_beads=len(masses),
                                    lipid_mass_dalton=float(masses.sum()),
                                    max_anchor_to_bead_distance_nm=max_bead_distance,
                                    com_implementation_check_max_error_nm=float(np.abs(mass_center-reference_com).max()))
        assert sources == [source_record(stage[k]) for k in ['topology', 'trajectory']]
        manifest.append({'stage': name, 'frames': missing, 'sources': sources,
                         'source_size_mtime_unchanged': True,
                         'solvent_and_ions_excluded_from_centers': True})
    if manifest:
        (folder.parent / 'extraction_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return [folder / '{}_{:05d}.npz'.format(name, f)
            for name, frames in SELECTION.items() for f in frames]
