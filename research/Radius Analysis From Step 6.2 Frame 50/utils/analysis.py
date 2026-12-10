import csv
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import h5py

from .dataset import STAGES, open_trajectory, source_record
from .source import load_source, payload
from .compute import process_frame
from .storage import StageWriter


def run(args):
    started = time.time()
    output = Path(args.output_dir) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    for folder in ['stages', 'counts', 'figures', 'validation']:
        (output / folder).mkdir(parents=True, exist_ok=False)
    selected_stages = STAGES[2:]
    settings = {**vars(args), 'stages': selected_stages,
                'first_stage_start_frame_index': 50, 'other_stages_start_frame_index': 0,
                'frame_indexing': 'original zero-based indices; 50 is the 51st saved snapshot',
                'method': 'unchanged radius.py from the previous selected-frame center study',
                'centers': ['PBC PO4 center of geometry', 'PBC all-DLPC-bead center of mass'],
                'bin_widths_nm': [.1, .15, .2], 'smooth_widths_nm': [.1, .2],
                'histogram_order': [[w, s] for w in [.1, .15, .2] for s in [.1, .2]],
                'primary_center_index': 0, 'all_radii_stored_float32': True,
                'raw_histograms_and_smoothed_curves_stored_for_every_frame': True}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    from check_results import method_checks
    (output / 'validation' / 'method_checks.json').write_text(json.dumps(method_checks(), indent=2), encoding='utf-8')
    from visualization import plot_arrays, plot_summary
    summaries, all_rows, source_checks, com_checks = [], [], [], []
    global_file = (output / 'counts' / 'all_frames.csv').open('w', newline='', encoding='utf-8')
    hist_file = (output / 'histogram_settings.csv').open('w', newline='', encoding='utf-8')
    shift_file = (output / 'center_sensitivity.csv').open('w', newline='', encoding='utf-8')
    global_writer = hist_writer = shift_writer = None
    print('Saving to ' + str(output), flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for name in selected_stages:
                stage = load_source(args.data_dir, name)
                first = 50 if name == 'step6.2_equilibration' else 0
                records = []
                pending = deque()
                before = [source_record(stage[k]) for k in ['topology', 'trajectory']]
                archive = StageWriter(output / 'stages' / (name + '.h5'), stage['identities'])
                stage_file = (output / 'counts' / (name + '.csv')).open('w', newline='', encoding='utf-8')
                stage_writer = None
                read_status, read_error = 'complete', ''
                frame_index, submitted = 0, 0

                def consume(future):
                    nonlocal global_writer, hist_writer, shift_writer, stage_writer
                    row, configs, shifts, arrays = future.result()
                    if global_writer is None:
                        global_writer = csv.DictWriter(global_file, fieldnames=list(row))
                        global_writer.writeheader()
                    if stage_writer is None:
                        stage_writer = csv.DictWriter(stage_file, fieldnames=list(row))
                        stage_writer.writeheader()
                    if hist_writer is None:
                        hist_writer = csv.DictWriter(hist_file, fieldnames=list(configs[0]))
                        hist_writer.writeheader()
                    if shift_writer is None:
                        shift_writer = csv.DictWriter(shift_file, fieldnames=list(shifts[0]))
                        shift_writer.writeheader()
                    global_writer.writerow(row)
                    stage_writer.writerow(row)
                    hist_writer.writerows(configs)
                    shift_writer.writerows(shifts)
                    archive.append(arrays)
                    records.append(row)
                    all_rows.append(row)
                    if row['frame'] in {first, 50, 75, 100, 1000, 5000, 10000}:
                        plot_arrays(arrays, row, output / 'figures' / '{}_{:05d}.png'.format(name, row['frame']))
                    if len(records) % 250 == 0:
                        global_file.flush()
                        stage_file.flush()
                        print('{}: {} frames; latest {}; elapsed {:.1f}s'.format(
                            name, len(records), row['frame'], time.time()-started), flush=True)

                try:
                    with open_trajectory(stage['trajectory']) as reader:
                        assert reader.n_atoms == stage['n_atoms']
                        while True:
                            if args.max_frames_per_stage and submitted >= args.max_frames_per_stage:
                                read_status = 'limited_smoke_test'
                                break
                            try:
                                frame = reader.read()
                            except (EOFError, StopIteration):
                                break
                            except OSError as error:
                                read_status, read_error = 'read_error', repr(error)
                                print('{}: source error at frame {}: {}'.format(name, frame_index, error), flush=True)
                                break
                            if frame_index >= first:
                                item, error = payload(stage, frame, frame_index,
                                                      check_com=submitted == 0 or frame_index % 1000 == 0)
                                if error is not None:
                                    com_checks.append({'stage': name, 'frame': frame_index,
                                                       'max_error_nm': error})
                                pending.append(executor.submit(process_frame, item))
                                submitted += 1
                                if len(pending) >= args.workers * 3:
                                    consume(pending.popleft())
                            frame_index += 1
                    while pending:
                        consume(pending.popleft())
                    archive.file.attrs['source_read_status'] = read_status
                    archive.file.attrs['source_read_error'] = read_error
                    archive.file.attrs['first_source_frame'] = first
                    archive.close()
                except Exception:
                    archive.close(complete=False)
                    raise
                finally:
                    stage_file.close()
                if not records:
                    raise RuntimeError('No selected readable frames in ' + name)
                after = [source_record(stage[k]) for k in ['topology', 'trajectory']]
                assert before == after, 'Source data changed during analysis.'
                source_checks.append({'stage': name, 'source_files': before,
                                      'size_mtime_unchanged': True})
                summary = {'stage': name, 'first_frame': records[0]['frame'],
                           'last_frame': records[-1]['frame'], 'frames': len(records),
                           'read_status': read_status, 'read_error': read_error,
                           'total_lipids_per_frame': 3549,
                           'max_center_difference_nm': max(r['center_difference_nm'] for r in records)}
                for prefix in ['po4_cog', 'lipid_com']:
                    clear = [r for r in records if r[prefix+'_clear_valley']]
                    summary[prefix+'_clear_valley_frames'] = len(clear)
                    summary[prefix+'_clear_valley_percent'] = 100*len(clear)/len(records)
                    summary[prefix+'_threshold_spread_rejections'] = sum(r[prefix+'_decision']=='threshold_spread_screen' for r in records)
                    summary[prefix+'_insufficient_clear_histograms'] = sum(r[prefix+'_decision']=='insufficient_clear_histograms' for r in records)
                    summary[prefix+'_mean_undefined_on_accepted_frames'] = float(np.mean([r[prefix+'_undefined'] for r in clear])) if clear else np.nan
                    for side in ['inner', 'outer', 'undefined']:
                        values = [r[prefix+'_'+side] for r in clear]
                        summary[prefix+'_'+side+'_min_on_accepted'] = min(values) if values else ''
                        summary[prefix+'_'+side+'_max_on_accepted'] = max(values) if values else ''
                summaries.append(summary)
                write_csv(output / 'stage_summary.csv', summaries)
                (output / 'validation' / 'source_checks.json').write_text(json.dumps(source_checks, indent=2), encoding='utf-8')
                (output / 'validation' / 'mass_center_checks.json').write_text(json.dumps(com_checks, indent=2), encoding='utf-8')
                print('Finished {}: {} frames; primary valleys {}/{}'.format(
                    name, len(records), summary['po4_cog_clear_valley_frames'], len(records)), flush=True)
    finally:
        global_file.close()
        hist_file.close()
        shift_file.close()
    plot_summary(all_rows, summaries, output / 'figures' / 'full_run_summary.png')
    totals = {'frames': len(all_rows), 'stages': len(summaries),
              'primary_clear_valley_frames': sum(s['po4_cog_clear_valley_frames'] for s in summaries),
              'com_clear_valley_frames': sum(s['lipid_com_clear_valley_frames'] for s in summaries),
              'max_center_difference_nm': max(s['max_center_difference_nm'] for s in summaries),
              'runtime_seconds': time.time()-started, 'smoke_test': bool(args.max_frames_per_stage)}
    (output / 'totals.json').write_text(json.dumps(totals, indent=2), encoding='utf-8')
    write_report(output, totals, summaries)
    root = Path(__file__).resolve().parents[1]
    (output / 'validation' / 'code_sha256.json').write_text(json.dumps({
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob('*.py')}, indent=2), encoding='utf-8')
    (Path(args.output_dir) / 'LATEST_RUN.txt').write_text(output.name, encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, totals, stages):
    lines = ['# Radius analysis from step 6.2 frame index 50', '',
             '**{} readable frames across {} stages were analyzed.**'.format(totals['frames'], totals['stages']), '',
             'Steps 6.0 and 6.1 are excluded. Step 6.2 starts at original zero-based index 50 (the 51st saved snapshot); later stages start at index 0. Stage boundaries, local frame numbers, local times and duplicate endpoints are retained.', '',
             'The selected-frame histogram method and numerical settings are unchanged: bin widths 0.10/0.15/0.20 nm, smoothing 0.10/0.20 nm, two prominent peaks, valley <=50% of the smaller peak, >=4/6 usable settings, threshold spread <=0.30 nm, radial margin 0.15 nm and directional cosine margin 0.2. A broad raw empty gap uses its midpoint. No threshold is forced when the screens fail.', '',
             'Primary center: periodic reconstructed mean of all PO4 heads. Alternative: periodic mass center of all DLPC beads only, excluding solvent/ions. Both centers and all radii are computed independently per frame. Compact molecules are reconstructed relative to their PO4 anchors. Independent MDAnalysis mass-center checks are sampled at each stage start and every 1,000 source frames; their errors are saved.', '',
             '| Stage | Frames | Source indices | Primary clear valleys | Lipid-COM clear valleys |',
             '|---|---:|---|---:|---:|']
    for stage in stages:
        lines.append('| {} | {} | {}–{} | {} ({:.2f}%) | {} ({:.2f}%) |'.format(
            stage['stage'], stage['frames'], stage['first_frame'], stage['last_frame'],
            stage['po4_cog_clear_valley_frames'], stage['po4_cog_clear_valley_percent'],
            stage['lipid_com_clear_valley_frames'], stage['lipid_com_clear_valley_percent']))
    lines += ['', '## Overall', '',
              '- Primary-center accepted valley: {} of {} frames ({:.3f}%).'.format(totals['primary_clear_valley_frames'], totals['frames'], 100*totals['primary_clear_valley_frames']/totals['frames']),
              '- Lipid-mass-center accepted valley: {} of {} frames.'.format(totals['com_clear_valley_frames'], totals['frames']),
              '- Maximum difference between center definitions: {:.6f} nm.'.format(totals['max_center_difference_nm']), '',
              'Acceptance is a diagnostic criterion, not physical accuracy. All-undefined frames may fail the peak/overlap screens or the numerical threshold-spread screen. These reasons are separated in the tables. In particular, a broad empty gap can give slightly different numerical thresholds while very few lipid labels change; rejection must not automatically be called loss of the physical leaflets.', '',
              'All 3,549 lipid identities remain represented. Directions and radius labels are provisional. Original coordinates and prior analyses are not changed. Centers are defined averages, not guaranteed geometric truth for a deformed vesicle.', '',
              '## Saved data', '',
              '- counts/all_frames.csv and per-stage CSVs: every frame, both centers, thresholds, counts and acceptance reasons.',
              '- stage_summary.csv: stage coverage and count ranges on accepted frames. These ranges exclude whole-frame rejection rows.',
              '- histogram_settings.csv: all 12 per-frame center/bin/smoothing combinations.',
              '- center_sensitivity.csv: all six +/-0.1 nm primary-center shifts per frame.',
              '- stages/*.h5: every lipid radius, direction cosine and label for both centers, all raw/smoothed histograms, centers, IDs and source frame/time.',
              '- figures/: stage summaries and representative distributions. Use plot_frame.py to draw any archived frame without re-reading MD.',
              '- validation/: method tests, source checks, sampled independent COM checks, full saved-data checks and code hashes.', '',
              'HDF5 radii/cosines are saved as float32 (approximately 1e-6 nm radius precision at these sizes); computations and summary decisions use float64. Histogram integer counts are exact. Histogram bins are reconstructed from hist_start_nm, hist_bins and the fixed width/order in settings.json; unused padded bins are zero.', '',
              'The initial-production trajectory contains a known compression error after its readable tail. The stage summary records exactly where reading stopped; no counts are invented for unreadable frames. An archive marked complete means all successfully decoded selected frames were stored, not that a damaged source trajectory was repaired.', '',
              '```json', json.dumps(totals, indent=2), '```']
    (output / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
