import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.leaflet import LeafletFinder
from MDAnalysis.lib.mdamath import triclinic_box

from utils.method import pairs_and_geometry, split_graph


def canonical(component):
    first = np.full(int(component.max()) + 1, len(component), dtype=int)
    np.minimum.at(first, component, np.arange(len(component)))
    return first[component]


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    cases = []
    for filename in ['step6.0_minimization_00000.npz',
                     'step6.2_equilibration_00026.npz', 'step7_production_00100.npz']:
        with np.load(root / 'inputs' / 'snapshots' / filename) as sample:
            heads, box = sample['head_nm'], sample['box_nm']
            pairs, distance, _, _ = pairs_and_geometry(heads, sample['direction_nm'], box)
            universe = mda.Universe.empty(len(heads), trajectory=True)
            universe.atoms.positions = heads * 10
            universe.dimensions = triclinic_box(*(box * 10))
            for cutoff in [1.2, 1.4, 1.6]:
                _, actual, _ = split_graph(heads, pairs[distance <= cutoff])
                finder = LeafletFinder(universe, universe.atoms,
                                      cutoff=cutoff * 10, pbc=True, sparse=True)
                reference = np.zeros(len(heads), dtype=int)
                for i, group in enumerate(finder.components):
                    reference[group] = i
                np.testing.assert_array_equal(canonical(actual), canonical(reference))
                cases.append({'snapshot': filename, 'cutoff_nm': cutoff,
                              'all_node_components_match_LeafletFinder': True})
    results = root / 'results'
    run = results / (results / 'LATEST_RUN.txt').read_text().strip()
    (run / 'validation' / 'reference_graph_checks.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')
    print('All 9 distance-graph cases match the actual MDAnalysis LeafletFinder components.')
