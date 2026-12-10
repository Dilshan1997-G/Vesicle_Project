import csv
from pathlib import Path


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    run = root / 'results' / (root / 'results' / 'LATEST_RUN.txt').read_text().strip()
    with (run / 'stage_summary.csv').open(encoding='utf-8') as stream:
        stages = list(csv.DictReader(stream))
    examples, failures = [], []
    for stage in stages:
        with (run / 'counts' / (stage['stage']+'.csv')).open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        accepted = [r for r in rows if r['po4_cog_clear_valley'] == 'True']
        selected = {0, len(rows)-1}
        if accepted:
            selected.add(next(i for i, r in enumerate(rows) if r['po4_cog_clear_valley'] == 'True'))
        for i in sorted(selected):
            r = rows[i]
            examples.append({key: r[key] for key in ['stage', 'frame', 'time_ps', 'total',
                                                     'po4_cog_inner', 'po4_cog_outer', 'po4_cog_undefined',
                                                     'po4_cog_threshold_nm', 'po4_cog_decision']})
        for r in rows:
            if r['po4_cog_clear_valley'] == 'False':
                failures.append({key: r[key] for key in ['stage', 'frame', 'time_ps', 'po4_cog_valid_settings',
                                                        'po4_cog_threshold_spread_nm', 'po4_cog_decision',
                                                        'po4_cog_radial_labels_sensitive_to_threshold']})
    for filename, rows in [('representative_frames.csv', examples), ('primary_rejected_frames.csv', failures)]:
        if rows:
            with (run / filename).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    total = sum(int(s['frames']) for s in stages)
    accepted = sum(int(s['po4_cog_clear_valley_frames']) for s in stages)
    lines = ['# Results from step 6.2 frame index 50 onward', '',
             '**{} readable frames analyzed; {} pass the unchanged primary-center valley criteria ({:.3f}%).**'.format(total, accepted, 100*accepted/total), '',
             'Steps 6.0/6.1 and step 6.2 indices 0–49 were excluded. Later stages start at their own index 0. Original stage-local clocks and duplicate boundaries remain preserved.', '',
             '| Stage | Source frames | Analyzed | Accepted primary valleys |',
             '|---|---|---:|---:|']
    for s in stages:
        lines.append('| {} | {}–{} | {} | {} ({:.2f}%) |'.format(
            s['stage'], s['first_frame'], s['last_frame'], s['frames'],
            s['po4_cog_clear_valley_frames'], float(s['po4_cog_clear_valley_percent'])))
    first = stages[0]
    lines += ['', '## Interpretation', '',
              'Starting at step 6.2 frame 50 does not automatically give a clear radial separation: {} of its {} analyzed frames pass. This is an observed distribution/screening result, not proof that lipids are physically undefined.'.format(first['po4_cog_clear_valley_frames'], first['frames']), '',
              'The same method and thresholds were retained. Rejection means either insufficient clear histogram settings or exceeding the numerical threshold-spread cutoff. Those failure classes are separated in stage_summary.csv and primary_rejected_frames.csv. A threshold-spread failure can occur even when almost all radial assignments agree; do not call every failure a physically overlapping membrane.', '',
              'Every accepted or rejected frame still contains 3,549 lipid IDs. Supported inner/outer labels are provisional geometric assignments. Stage count ranges on accepted frames exclude whole-frame rejection rows and must be read alongside acceptance rates.', '',
              'The known initial-production compression error is recorded after the readable source tail. Every later source stage was still analyzed. No unreadable configurations were invented.', '',
              'See counts/all_frames.csv for every frame; representative_frames.csv for first/last/first-accepted examples; and plot_frame.py to draw any archived radius distribution or export its per-lipid CSV without reading the original MD again.', '',
              'These results do not alter prior assignments, create a pore, or provide new energy labels.']
    (run / 'FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    with (run / 'counts' / 'all_frames.csv').open(encoding='utf-8') as stream:
        all_rows = list(csv.DictReader(stream))
    from visualization import plot_summary
    plot_summary(all_rows, stages, run / 'figures' / 'full_run_summary.png')
    print('\n'.join(lines[:13]))
