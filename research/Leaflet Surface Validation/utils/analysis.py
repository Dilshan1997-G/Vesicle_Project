import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import MDAnalysis as mda
import numpy as np

from .samples import ensure_snapshots
from .surfaces import make_universe, graph_assignment, stable_plateau, local_normals


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    started = time.time()
    output = Path(args.output_dir) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['tables', 'assignments', 'figures', 'validation']:
        (output / folder).mkdir(parents=True, exist_ok=False)
    cutoff_values = np.round(np.arange(args.cutoff_min, args.cutoff_max + 1e-8,
                                       args.cutoff_step), 6)
    if len(cutoff_values) < 3:
        raise ValueError('At least three cutoff values are needed.')
    settings = vars(args).copy()
    settings.update(MDAnalysis=mda.__version__, cutoffs_nm=cutoff_values.tolist(),
                    graph_method='MDAnalysis LeafletFinder, pbc=True, sparse=True',
                    plateau_rule='at least 3 adjacent plausible cutoffs with identical memberships and specified minimum physical span',
                    candidate_rules={'two_group_coverage_min': .99, 'each_group_fraction_min': .1,
                                     'nesting_positive_fraction_min': .99},
                    local_normal_neighbors=12, local_normal_nonplanarity_max=.1,
                    local_direction_cosine_min=.2,
                    note='Diagnostic criteria; not proof of physical membership or a full-trajectory assignment.')
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    paths = ensure_snapshots(args)
    summaries, all_scan_rows = [], []
    from visualization import plot_diagnostic, plot_summary
    for path in paths:
        with np.load(path) as archive:
            sample = {key: archive[key].copy() for key in archive.files}
        name = str(sample['stage'])
        f = int(sample['frame'])
        key = '{}_{:05d}'.format(name, f)
        print('Scanning ' + key, flush=True)
        heads, directions = sample['head_nm'], sample['direction_nm']
        universe = make_universe(heads, sample['box_nm'])
        rows, labels, components = [], [], []
        for cutoff in cutoff_values:
            row, assignment, component = graph_assignment(universe, heads, cutoff)
            row = {'stage': name, 'frame': f, **row}
            rows.append(row)
            labels.append(assignment)
            components.append(component)
        labels, components = np.stack(labels), np.stack(components)
        plateau = stable_plateau(rows, labels, args.plateau_width)
        if plateau:
            chosen = plateau[len(plateau) // 2]
            working = labels[chosen].copy()
        else:
            # Save the best candidate for inspection, but accept no working labels.
            chosen = max(range(len(rows)), key=lambda i: (
                rows[i]['plausible_two_surface_candidate'], rows[i]['two_group_coverage'],
                rows[i]['nesting_positive_fraction']))
            working = np.full(len(heads), -1, dtype=np.int8)
        candidate = labels[chosen]
        normals, local_cosine, nonplanarity = local_normals(heads, directions, candidate)
        good_patch = np.isfinite(nonplanarity) & (nonplanarity <= .1)
        local_support = good_patch & (local_cosine >= .2)
        local_opposition = good_patch & (local_cosine <= -.2)
        baseline = sample['baseline_labels']
        unknown = baseline < 0
        valid = working >= 0
        row = {
            'stage': name, 'frame': f, 'time_ps': float(sample['time_ps']), 'total': len(heads),
            'baseline_inner': int((baseline == 0).sum()),
            'baseline_outer': int((baseline == 1).sum()),
            'baseline_uncertain': int(unknown.sum()),
            'stable_plateau': bool(plateau),
            'plateau_cutoff_min_nm': float(cutoff_values[plateau[0]]) if plateau else '',
            'plateau_cutoff_max_nm': float(cutoff_values[plateau[-1]]) if plateau else '',
            'plateau_cutoffs_count': len(plateau),
            'display_cutoff_nm': float(cutoff_values[chosen]),
            'graph_inner': int((working == 0).sum()),
            'graph_outer': int((working == 1).sum()),
            'graph_unassigned': int((working < 0).sum()),
            'uncertain_with_stable_graph_label': int((unknown & valid).sum()),
            'uncertain_with_graph_and_local_direction_support': int((unknown & valid & local_support).sum()),
            'uncertain_with_graph_but_opposite_local_direction': int((unknown & valid & local_opposition).sum()),
            'graph_disagrees_original_confident': int((valid & (baseline >= 0) & (working != baseline)).sum()),
            'graph_disagrees_radial_only': int((valid & (working != sample['radial_labels'])).sum()),
            'graph_disagrees_global_direction_only': int((valid & (working != sample['orientation_labels'])).sum()),
            'graph_with_local_direction_support': int((valid & local_support).sum()),
            'graph_with_opposite_local_direction': int((valid & local_opposition).sum()),
        }
        assert row['graph_inner'] + row['graph_outer'] + row['graph_unassigned'] == len(heads)
        np.savez_compressed(output / 'assignments' / (key + '.npz'),
                            cutoff_nm=cutoff_values, candidate_labels=labels,
                            component_ids=components, plateau_indices=np.array(plateau, dtype=int),
                            chosen_index=chosen, graph_labels=working,
                            original_labels=baseline, resids=sample['resids'],
                            residue_indices=sample['residue_indices'],
                            local_normal=normals, local_cosine=local_cosine,
                            local_nonplanarity=nonplanarity)
        lipid_rows = []
        for i in range(len(heads)):
            lipid_rows.append({
                'residue_index_0based': int(sample['residue_indices'][i]),
                'resid': int(sample['resids'][i]), 'baseline_label': int(baseline[i]),
                'radial_label': int(sample['radial_labels'][i]),
                'global_direction_label': int(sample['orientation_labels'][i]),
                'stable_graph_label': int(working[i]), 'display_candidate_label': int(candidate[i]),
                'radius_nm': float(sample['radius_nm'][i]),
                'global_cosine': float(sample['cosine'][i]),
                'local_cosine': float(local_cosine[i]),
                'local_patch_nonplanarity': float(nonplanarity[i]),
                'local_direction_support': bool(local_support[i]),
                'local_direction_opposition': bool(local_opposition[i]),
            })
        write_csv(output / 'tables' / (key + '_lipids.csv'), lipid_rows)
        write_csv(output / 'tables' / (key + '_cutoff_scan.csv'), rows)
        plot_diagnostic(sample, candidate, local_cosine, rows, plateau, chosen,
                        output / 'figures' / (key + '.png'))
        summaries.append(row)
        all_scan_rows.extend(rows)
        write_csv(output / 'frame_summary.csv', summaries)
        print('  stable={}, inner/outer/unassigned={}/{}/{}, former uncertainty with graph+direction={}/{}'.format(
            bool(plateau), row['graph_inner'], row['graph_outer'], row['graph_unassigned'],
            row['uncertain_with_graph_and_local_direction_support'], row['baseline_uncertain']), flush=True)
    write_csv(output / 'all_cutoff_scans.csv', all_scan_rows)
    plot_summary(summaries, output / 'figures' / 'comparison_summary.png')
    totals = {
        'snapshots': len(summaries), 'stages': len(set(r['stage'] for r in summaries)),
        'cutoff_graphs': len(all_scan_rows),
        'snapshots_with_stable_plateau': sum(r['stable_plateau'] for r in summaries),
        'baseline_uncertain_lipid_snapshot_cases': sum(r['baseline_uncertain'] for r in summaries),
        'uncertain_with_stable_graph_label': sum(r['uncertain_with_stable_graph_label'] for r in summaries),
        'uncertain_with_graph_and_local_direction_support': sum(r['uncertain_with_graph_and_local_direction_support'] for r in summaries),
        'uncertain_with_graph_but_opposite_local_direction': sum(r['uncertain_with_graph_but_opposite_local_direction'] for r in summaries),
        'runtime_seconds': round(time.time() - started, 2),
    }
    (output / 'totals.json').write_text(json.dumps(totals, indent=2), encoding='utf-8')
    write_report(output, totals, summaries, args)
    code_root = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in code_root.rglob('*.py')}
    (output / 'validation' / 'code_sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


def write_report(output, totals, summaries, args):
    lines = ['# Independent leaflet surface diagnostic', '',
             '**{} selected snapshots from {} stages; {} LeafletFinder cutoff graphs.**'.format(
                 totals['snapshots'], totals['stages'], totals['cutoff_graphs']), '',
             '{} snapshots passed the stability and nesting screen.'.format(totals['snapshots_with_stable_plateau']), '',
             'Among {} originally uncertain lipid–snapshot cases, {} have a stable graph label; {} also have supporting local head-to-tail direction. {} oppose the local direction despite a stable graph label.'.format(
                 totals['baseline_uncertain_lipid_snapshot_cases'], totals['uncertain_with_stable_graph_label'],
                 totals['uncertain_with_graph_and_local_direction_support'], totals['uncertain_with_graph_but_opposite_local_direction']), '',
             'These are diagnostic working assignments, not established physical truth or results for all 34,969 frames. The same lipid can appear in several snapshot cases. No previous assignments have been overwritten.', '',
             '| Stage | Frame | Original uncertain | Stable graph? | Inner | Outer | Unassigned | Uncertain with graph + local direction |',
             '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            r['stage'], r['frame'], r['baseline_uncertain'], r['stable_plateau'],
            r['graph_inner'], r['graph_outer'], r['graph_unassigned'],
            r['uncertain_with_graph_and_local_direction_support']))
    lines += ['', '## What was tested', '',
              'The graph calculation uses **all 3,549 PO4 heads**, independently of original radial/orientation labels. It connects nearby heads under periodic boundaries using the actual MDAnalysis LeafletFinder implementation. This run scans {:.2f}–{:.2f} nm at {:.2f} nm intervals. No target leaflet count or balance constraint is imposed.'.format(args.cutoff_min, args.cutoff_max, args.cutoff_step), '',
              'For each cutoff all connected components are saved. The two largest are candidates. They must together cover at least 99% of heads, each contain at least 10%, and pass a nesting check: outer radii exceed inner radii in at least 99% of matched angular neighborhoods. These are explicit heuristic screens, not universal physical criteria.', '',
              'A stable plateau requires at least three adjacent screened cutoffs with **identical candidate membership**, spanning at least {:.2f} nm. The longest plateau is selected, breaking ties toward smaller cutoffs. Members outside its two main surfaces retain label -1. If no plateau exists, no working graph assignment is accepted; the best candidate is shown only for inspection. A narrow separation at a single cutoff is not accepted as a robust assignment.'.format(args.plateau_width), '',
              'Local surface normals come from PCA of the 12 closest heads on the same candidate leaflet. Their signs point away from the closest opposite leaflet. Head-to-tail arrows are compared with these local normals, rather than only the vesicle-center direction. A cosine >=0.2 on a locally planar patch supports the direction; <=-0.2 opposes it. Local nonplanarity is the smallest covariance eigenvalue divided by their sum and must be <=0.1. These thresholds require further validation.', '',
              'The local normal depends on the candidate graph surface, so agreement is supporting evidence rather than a fully independent ground-truth measurement. Angular nesting still assumes vesicle-like shells. Nearby surfaces can bridge in the graph, and sparse sampling can fragment it; failed cutoffs and small components remain recorded.', '',
              'This step deliberately tests geometry rather than extending the earlier temporal smoothing. Strongly supported graph labels that disagree with original confident labels are explicitly listed in the tables, not silently adopted.', '',
              '## Figures and data', '',
              '- figures/<stage>_<frame>.png: full 3D candidate surfaces; a magnified disputed patch with actual tail-to-head arrows; radius/direction disagreement; cutoff sweep and plateau.',
              '- frame_summary.csv and all_cutoff_scans.csv: comparisons and every tested cutoff.',
              '- tables/*_lipids.csv: every lipid, original and graph labels, local direction diagnostics.',
              '- assignments/*.npz: every component ID and candidate label for every cutoff, accepted working labels, IDs and local normals.',
              '- inputs/snapshots: original selected head/tail coordinates in nm, box, identities and baseline labels. Default reruns use these bundled snapshots, so the diagnostic can be rerun without the full trajectories.',
              '- inputs/extraction_manifest.json records extraction and matching to baseline labels, plus source sizes/mtimes before and after reading.', '',
              'The images limit arrows to 60 deterministic examples in the magnified patch for legibility. All lipid measurements are available in tables. No coordinates have been changed, no lipid removed, and no pore constructed.', '',
              'Initial production frame 4458 is the last readable snapshot in that source segment. The known damaged tail was not reconstructed. Minimization snapshots are optimization configurations, not physical MD time.', '',
              'Before wider use, inspect disputed patches, test local-normal neighborhood sensitivity, assess adjacent snapshots with physical-time-aware tracking, and validate on additional difficult frames. Once a pore joins the surfaces, two disconnected graph components can no longer be assumed.', '',
              'Method reference: https://docs.mdanalysis.org/2.10.0/documentation_pages/analysis/leaflet.html', '',
              '```json', json.dumps(totals, indent=2), '```']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
