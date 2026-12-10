import MDAnalysis as mda
import numpy as np

from .dataset import load_stage, open_trajectory, source_record
from .geometry import center_heads, minimum_image


def load_source(data_dir, name):
    stage = load_stage(data_dir, name)
    universe = mda.Universe(str(stage['topology']))
    lipids = universe.select_atoms('resname DLPC')
    stage['atom_ids'] = lipids.indices
    stage['owners'] = np.searchsorted(stage['identities'][:, 0], lipids.resindices)
    np.testing.assert_array_equal(stage['identities'][stage['owners'], 0], lipids.resindices)
    stage['masses'] = lipids.masses.astype(float)
    if not np.isfinite(stage['masses']).all() or np.any(stage['masses'] <= 0):
        raise ValueError('Invalid lipid-bead masses.')
    universe.load_new(np.zeros((1, stage['n_atoms'], 3), dtype=np.float32),
                      format=mda.coordinates.memory.MemoryReader)
    stage['universe'] = universe
    return stage


def payload(stage, frame, index, check_com=False):
    heads = frame.x[stage['indices'][:, 0]].astype(float)
    center, relative = center_heads(heads, frame.box)
    head_to_bead = minimum_image(frame.x[stage['atom_ids']] - heads[stage['owners']], frame.box)
    if np.linalg.norm(head_to_bead, axis=1).max() > 5:
        raise ValueError('Compact lipid reconstruction check failed.')
    whole = relative[stage['owners']] + head_to_bead
    mass_center = np.average(whole, axis=0, weights=stage['masses'])
    error = None
    if check_com:
        group = stage['universe'].atoms[stage['atom_ids']]
        group.positions = whole * 10
        error = float(np.abs(group.center_of_mass()/10-mass_center).max())
        if error > 1e-6:
            raise ValueError('Independent mass-center implementation check failed.')
    a = minimum_image(frame.x[stage['indices'][:, 1]] - heads, frame.box)
    b = minimum_image(frame.x[stage['indices'][:, 2]] - heads, frame.box)
    return {'stage': stage['name'], 'frame': index, 'time_ps': float(frame.time),
            'heads': relative, 'directions': -(a+b)/2,
            'po4_center': relative.mean(0), 'mass_center': mass_center,
            'reference_center': center}, error
