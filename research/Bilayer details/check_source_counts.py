import csv
import json
from pathlib import Path
import MDAnalysis as mda
from utils.dataset import STAGES

source = Path(r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)\DLPC_vesicle_100A\gromacs')
checks = []
for stage in STAGES:
    universe = mda.Universe(str(source / (stage + '.gro')))
    lipids = universe.select_atoms('resname DLPC').residues
    heads = universe.select_atoms('resname DLPC and name PO4')
    checks.append({'stage': stage, 'independent_gro_lipids': len(lipids),
                   'independent_gro_PO4_beads': len(heads),
                   'unique_residue_indices': len(set(lipids.ix.tolist()))})
assert all(c['independent_gro_lipids'] == c['independent_gro_PO4_beads'] == 3549 for c in checks)
Path(__file__).resolve().with_name('source_count_checks.json').write_text(
    json.dumps(checks, indent=2), encoding='utf-8')
print('All 11 independent GRO structures confirm 3549 DLPC lipids and PO4 beads.')
