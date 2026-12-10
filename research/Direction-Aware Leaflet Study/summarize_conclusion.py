import csv
from pathlib import Path


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'frame_summary.csv').open(encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))
    distance = sum(int(r['distance_unresolved']) for r in frames)
    aware = sum(int(r['aware_unresolved']) for r in frames)
    frame10 = next(r for r in frames if r['stage'] == 'step6.2_equilibration' and r['frame'] == '10')
    frame26 = next(r for r in frames if r['stage'] == 'step6.2_equilibration' and r['frame'] == '26')
    text = [
        '# Outcome and next decision', '',
        '**The tested direction-aware rule gave only a small real-data coverage improvement. It did not solve the difficult early-stage assignments.**', '',
        '- Across {} snapshots, unresolved lipid–snapshot cases changed from {} (distance only) to {} (direction aware): {} fewer.'.format(len(frames), distance, aware, distance-aware),
        '- Step 6.2 frame 10: {} unresolved with distance only versus {} with direction-aware checks.'.format(frame10['distance_unresolved'], frame10['aware_unresolved']),
        '- Step 6.2 frame 26: {} remain unresolved under this ensemble rule. {} of 81 direction-aware settings yield a valid surface partition.'.format(frame26['aware_unresolved'], frame26['aware_valid_settings']), '',
        'The current confidence rule requires votes from at least half of all configurations. When usable partitions exist only over a narrow region of parameter space, no nodes meet that support requirement. Thus all-unresolved here means insufficient support under our selected rule, not absence of recognizable membrane surfaces or proof of physical disorder.', '',
        'The local-normal checks are also intentionally conservative: a supported label must agree at all three scales. The report distinguishes graph-only uncertainty from uncertainty after local checks. Treat the thresholds as hypotheses to validate, not established physical laws.', '',
        'The method correctly handles the controlled synthetic examples, including deformed shells and reversed molecular directions. Those examples are simpler than the real early equilibration snapshots; passing them does not establish real-data accuracy.', '',
        'The invalid giant-group/tiny-fragment fallback has been corrected. Each configuration, every connected component and all lipid IDs remain saved. Original labels were not overwritten.', '',
        '## Recommended next investigation', '',
        'Inspect the few graph edges that join otherwise distinct surfaces in difficult frames, and distinguish genuine membrane proximity from noisy lipid directions or a globally inappropriate connection distance. An adaptive local-neighbor or weighted graph-partition method is a possible next experiment, but has not been validated here. Also separate the amount of evidence for a stable surface core from the breadth of parameter settings that produce any usable partition; the present all-settings fraction is overly restrictive for some examples.', '',
        'Any revision should preserve this negative result, freeze its settings before evaluating further frames, and retain known-geometry and independent checks. Do not choose thresholds merely to reproduce initial counts, reduce uncertainty, or force a desired energy trend.', '',
        'The eight holdout frames are additional samples from the same trajectories and have no independent real-data ground-truth labels. The time-block suggestions are context only and never overwrite spatial decisions. No physical lipid-transfer rate or pore behavior is inferred.',
    ]
    (run / 'CONCLUSION.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print('\n'.join(text[:8]))
