import hashlib
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile


STAGES = [
    'step6.0_minimization', 'step6.1_minimization',
    'step6.2_equilibration', 'step6.3_equilibration',
    'step6.4_equilibration', 'step6.5_equilibration',
    'step6.6_equilibration', 'step7_production',
    'step7_production_longrun', 'step7_production_longrun_again',
    'step7_production_longrun_3rd',
]


def load_stage(data_dir, name):
    """Read the stage's own topology; never assume atom counts match stages."""
    root = Path(data_dir)
    topology = root / (name + '.tpr')
    trajectory = root / (name + ('.trr' if 'minimization' in name else '.xtc'))
    universe = mda.Universe(str(topology))
    lipids = universe.select_atoms('resname DLPC').residues
    indices = []
    identities = []
    for lipid in lipids:
        beads = []
        for bead in ['PO4', 'C3A', 'C3B']:
            atoms = lipid.atoms.select_atoms('name ' + bead)
            if len(atoms) != 1:
                raise ValueError('Expected one {} for residue {}'.format(
                    bead, lipid.resid))
            beads.append(int(atoms.indices[0]))
        indices.append(beads)
        identities.append([int(lipid.ix), int(lipid.resid)] + beads)
    if len(lipids) == 0:
        raise ValueError('No DLPC lipids found.')
    indices = np.asarray(indices, dtype=np.int64)
    identities = np.asarray(identities, dtype=np.int64)
    signature = hashlib.sha256(identities.tobytes()).hexdigest()
    return {
        'name': name, 'topology': topology, 'trajectory': trajectory,
        'n_atoms': len(universe.atoms), 'indices': indices,
        'identities': identities, 'identity_sha256': signature,
    }


def open_trajectory(path):
    """Low-level readers return native nm and do not write offset-cache files."""
    reader = TRRFile if path.suffix == '.trr' else XTCFile
    return reader(str(path), 'r')


def source_record(path):
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns}
