import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from .model import SWITCH_PROBABILITIES, estimate_emissions, posterior_outer
from .temporal import observations, window_evidence, retention, persistent_runs
from .local import audit

STAGES = ['step6.2_equilibration', 'step6.3_equilibration', 'step6.4_equilibration',
          'step6.5_equilibration', 'step6.6_equilibration', 'step7_production',
          'step7_production_longrun', 'step7_production_longrun_again', 'step7_production_longrun_3rd']


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot_paths(args, stage):
    directory = args.step62_views/'snapshots' if stage == STAGES[0] else args.simple_views/stage/'results'/'snapshots'
    return sorted(directory.glob('frame_*.npz'))


def run_stage(args, stage, root):
    out = root/stage
    for name in ['figures', 'tables', 'validation']:
        (out/name).mkdir(parents=True, exist_ok=False)
    source = args.archive/'stages'/(stage+'.h5')
    stat_before = (source.stat().st_size, source.stat().st_mtime_ns)
    print('Reading consecutive archived frames: '+stage, flush=True)
    with h5py.File(source, 'r') as archive:
        frames, times = archive['frame'][:], archive['time_ps'][:]/1000
        identities = archive['identities'][:]
        radius, cosine = archive['radii_nm'][:, 0], archive['cosines'][:, 0]
        previous = archive['labels'][:, 0]
        thresholds = archive['thresholds_nm'][:, 0]
        source_status = {key: str(archive.attrs[key]) for key in ['source_read_status', 'source_read_error']}
    assert np.array_equal(np.diff(frames), np.ones(len(frames)-1))
    assert np.all(np.diff(times) > 0)
    assert np.allclose(np.diff(times), np.median(np.diff(times)), atol=1e-6, rtol=1e-4)
    assert len(identities) == len(np.unique(identities[:, 0])) == 3549
    threshold, radial, direction, mismatch, symbols = observations(radius, cosine, thresholds)
    fraction, window_n, coverage = window_evidence(direction)
    emissions, prior, anchors, anchor_states, training, numbers = estimate_emissions(symbols, direction)
    print('  Fitting emission counts from {} inner / {} outer training proxy tracks'.format(*numbers), flush=True)
    model_info = {'emission_symbols': 'radius label (inner=0,outer=1,missing=2)*3 + direction label (inner=0,outer=1,weak=2)',
                  'emissions': emissions.tolist(), 'initial_outer': prior,
                  'anchor_inner_training_lipids': numbers[0], 'anchor_outer_training_lipids': numbers[1],
                  'anchor_rule': '>=80% strong frames, >=10 strong frames, >=95% directional majority',
                  'holdout_rule': 'lipid indices divisible by 5; never used to estimate emissions',
                  'switch_probabilities_per_saved_frame_assumed_not_fitted': SWITCH_PROBABILITIES,
                  'nominal_switch_probability': .01,
                  'calibration': 'proxy-label internal consistency only; no true-label calibration',
                  'source': str(source), 'source_status': source_status}
    probability = None
    lower = np.ones(direction.shape, dtype=np.float32)
    upper = np.zeros(direction.shape, dtype=np.float32)
    for q in SWITCH_PROBABILITIES:
        print(f'  Forward/backward, assumed switch probability {q}', flush=True)
        current = posterior_outer(symbols, emissions, q, prior)
        np.minimum(lower, current, out=lower)
        np.maximum(upper, current, out=upper)
        if q == .01:
            probability = current
        else:
            del current
    assert np.isfinite(probability).all() and probability.min() >= 0 and probability.max() <= 1
    assert (lower <= probability+1e-7).all() and (upper >= probability-1e-7).all()
    # Robust candidate requires both model agreement and direct window evidence.
    supported = np.full(direction.shape, -1, dtype=np.int8)
    adequate = (window_n >= 6) & (coverage >= .6) & (upper-lower <= .1)
    supported[adequate & (probability <= .05) & (fraction <= .1)] = 0
    supported[adequate & (probability >= .95) & (fraction >= .9)] = 1
    with h5py.File(out/'probabilities.h5', 'w') as dest:
        dest.attrs['interpretation'] = 'exploratory model posterior, not calibrated physical membership or kinetic rate'
        dest.attrs['states'] = '0 inner, 1 outer; candidate_label -1 unresolved'
        dest.attrs['stage_local_time_units'] = 'ns; no stage concatenation'
        for name, values in [('frame', frames), ('time_ns', times), ('identities', identities),
                             ('candidate_threshold_nm', threshold), ('p_outer_model', probability),
                             ('p_outer_prior_min', lower), ('p_outer_prior_max', upper),
                             ('window_outer_direction_fraction', fraction), ('window_strong_count', window_n),
                             ('window_strong_coverage', coverage), ('candidate_label', supported),
                             ('mismatch', mismatch), ('radius_labels', radial), ('direction_labels', direction)]:
            dest.create_dataset(name, data=values, compression='gzip', compression_opts=4, shuffle=True)
    held = anchors & ~training
    predicted = (probability.mean(axis=0) >= .5).astype(int)
    model_info['heldout_proxy_anchor_tracks'] = int(held.sum())
    model_info['heldout_proxy_majority_agreement'] = float((predicted[held] == anchor_states[held]).mean()) if held.any() else None
    (out/'model.json').write_text(json.dumps(model_info, indent=2))
    per_frame = []
    for t, frame in enumerate(frames):
        mask = mismatch[t]
        per_frame.append({'stage': stage, 'frame': int(frame), 'time_ns': float(times[t]), 'total': 3549,
            'mismatch': int(mask.sum()), 'mismatch_candidate_inner': int((mask & (supported[t] == 0)).sum()),
            'mismatch_candidate_outer': int((mask & (supported[t] == 1)).sum()),
            'mismatch_unresolved': int((mask & (supported[t] < 0)).sum()),
            'all_candidate_inner': int((supported[t] == 0).sum()),
            'all_candidate_outer': int((supported[t] == 1).sum()),
            'all_unresolved': int((supported[t] < 0).sum())})
    write_csv(out/'tables'/'every_frame.csv', per_frame)
    lipid_rows = []
    for i in range(3549):
        mask = mismatch[:, i]
        lipid_rows.append({'residue_index': int(identities[i, 0]), 'resid': int(identities[i, 1]),
            'mismatch_frames': int(mask.sum()), 'total_frames': len(frames),
            'mismatch_time_fraction': float(mask.mean()),
            'mean_p_inner_at_mismatch': float((1-probability[mask, i]).mean()) if mask.any() else '',
            'mean_p_outer_at_mismatch': float(probability[mask, i].mean()) if mask.any() else '',
            'mismatch_candidate_inner_frames': int((mask & (supported[:, i] == 0)).sum()),
            'mismatch_candidate_outer_frames': int((mask & (supported[:, i] == 1)).sum()),
            'mismatch_unresolved_frames': int((mask & (supported[:, i] < 0)).sum()),
            'training_proxy_anchor': bool(anchors[i] and training[i]),
            'heldout_proxy_anchor': bool(anchors[i] and not training[i])})
    write_csv(out/'tables'/'every_lipid.csv', lipid_rows)
    # Export only mismatch observations to a readable CSV; full probabilities
    # for every lipid/frame are in HDF5 and export_lipid.py.
    fields = ['frame', 'time_ns', 'resid', 'radius_label', 'direction_label',
              'p_inner_model', 'p_outer_model', 'p_outer_prior_min', 'p_outer_prior_max',
              'window_outer_direction_fraction', 'window_strong_count', 'candidate_label']
    with (out/'tables'/'mismatch_probabilities.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for t, i in zip(*np.where(mismatch)):
            writer.writerow(dict(zip(fields, [int(frames[t]), float(times[t]), int(identities[i, 1]),
                int(radial[t, i]), int(direction[t, i]), float(1-probability[t, i]), float(probability[t, i]),
                float(lower[t, i]), float(upper[t, i]), float(fraction[t, i]), int(window_n[t, i]), int(supported[t, i])])))
    staying = []
    for name, labels in [('strict_previous_radius_direction', previous), ('strong_direction_only', direction)]:
        staying.extend([{'evidence': name, **row} for row in retention(labels, times)])
    write_csv(out/'tables'/'observed_staying.csv', staying)
    events = persistent_runs(previous, frames, times)
    for event in events:
        event['resid'] = int(identities[event['lipid_index'], 1])
    event_fields = ['lipid_index', 'from_label', 'to_label', 'last_old_frame', 'first_new_frame',
                    'new_run_frames', 'new_run_duration_ns', 'unknown_or_short_run_gap_frames', 'interpretation', 'resid']
    write_csv(out/'tables'/'strict_label_change_candidates.csv', events, event_fields)
    # Audit local neighborhoods on existing real coordinate snapshots.
    local_rows, local_frames = [], []
    for path in snapshot_paths(args, stage):
        frame = int(path.stem.split('_')[-1])
        indices = np.flatnonzero(frames == frame)
        if not len(indices):
            continue
        t = int(indices[0])
        with np.load(path) as data:
            heads = data['heads_nm']
            vectors = data['vectors_nm'] if 'vectors_nm' in data.files else data['direction_nm']
            actual_ids = data['identities'][:, :2] if 'identities' in data.files else np.c_[data['residue_indices'], data['resids']]
            np.testing.assert_array_equal(actual_ids, identities[:, :2])
            np.testing.assert_allclose(np.linalg.norm(heads, axis=1), radius[t], atol=2e-6, rtol=0)
            raw_cos = np.sum(heads*vectors, axis=1)/(np.linalg.norm(heads, axis=1)*np.linalg.norm(vectors, axis=1))
            np.testing.assert_allclose(raw_cos, cosine[t], atol=1e-7, rtol=0)
        votes, local_cos, nonplanarity, local_label = audit(heads, vectors, direction[t])
        for i in np.flatnonzero(mismatch[t]):
            local_rows.append({'frame': frame, 'resid': int(identities[i, 1]),
                'p_outer_model': float(probability[t, i]), 'candidate_label': int(supported[t, i]),
                'radius_label': int(radial[t, i]), 'direction_label': int(direction[t, i]),
                'neighbor_outer_fraction_8': float(votes[0, i]), 'neighbor_outer_fraction_12': float(votes[1, i]),
                'neighbor_outer_fraction_16': float(votes[2, i]), 'local_normal_cosine': float(local_cos[i]),
                'local_nonplanarity': float(nonplanarity[i]), 'local_supported_label': int(local_label[i]),
                'candidate_and_local_agree': bool(supported[t, i] >= 0 and supported[t, i] == local_label[i])})
        local_frames.append(frame)
    local_fields = ['frame', 'resid', 'p_outer_model', 'candidate_label', 'radius_label', 'direction_label',
                    'neighbor_outer_fraction_8', 'neighbor_outer_fraction_12', 'neighbor_outer_fraction_16',
                    'local_normal_cosine', 'local_nonplanarity', 'local_supported_label', 'candidate_and_local_agree']
    write_csv(out/'tables'/'local_mismatch_audit.csv', local_rows, local_fields)
    # Simple probability timelines: one axes plus a compact table.
    from visualization import plot_track, plot_staying
    counts = mismatch.sum(axis=0)
    example_lipids = np.argsort(-counts, kind='stable')[:3]
    for i in example_lipids:
        if counts[i]:
            plot_track(stage, int(identities[i, 1]), times, probability[:, i], lower[:, i], upper[:, i],
                       mismatch[:, i], fraction[:, i], supported[:, i], out/'figures'/f'resid_{identities[i, 1]}_probability.png')
    if mismatch.any():
        sensitive = np.where(mismatch, upper-lower, -1)
        _, i = np.unravel_index(np.argmax(sensitive), sensitive.shape)
        plot_track(stage, int(identities[i, 1]), times, probability[:, i], lower[:, i], upper[:, i],
                   mismatch[:, i], fraction[:, i], supported[:, i], out/'figures'/'most_prior_sensitive_mismatch.png')
        del sensitive
    plot_staying(stage, staying, out/'figures'/'observed_staying.png')
    from .cohort import mismatch_cohort_staying
    mismatch_cohort_staying(previous, direction, mismatch, times, identities, out)
    assert stat_before == (source.stat().st_size, source.stat().st_mtime_ns)
    mismatch_count = int(mismatch.sum())
    summary = {'stage': stage, 'frames': len(frames), 'first_frame': int(frames[0]), 'last_frame': int(frames[-1]),
        'start_ns': float(times[0]), 'end_ns': float(times[-1]), 'dt_ns': float(np.median(np.diff(times))),
        'total_lipids': 3549, 'mismatch_observations': mismatch_count, 'lipids_ever_mismatch': int((counts > 0).sum()),
        'mismatch_candidate_inner': sum(r['mismatch_candidate_inner'] for r in per_frame),
        'mismatch_candidate_outer': sum(r['mismatch_candidate_outer'] for r in per_frame),
        'mismatch_unresolved': sum(r['mismatch_unresolved'] for r in per_frame),
        'strict_label_change_candidates': len(events), 'local_snapshots_checked': len(local_frames),
        'local_mismatch_observations_checked': len(local_rows),
        'local_supported_mismatches': sum(r['local_supported_label'] >= 0 for r in local_rows),
        'local_supported_candidate_agreements': sum(r['candidate_and_local_agree'] for r in local_rows),
        'heldout_proxy_agreement': model_info['heldout_proxy_majority_agreement']}
    assert summary['mismatch_candidate_inner']+summary['mismatch_candidate_outer']+summary['mismatch_unresolved'] == mismatch_count
    (out/'validation'/'checks.json').write_text(json.dumps({'consecutive_uniform_times': True,
        'unique_lipid_identities': 3549, 'probabilities_finite_bounded': True, 'prior_range_contains_nominal': True,
        'mismatch_partition_sums': True, 'coordinate_audit_frames': local_frames,
        'input_size_mtime_unchanged': True}, indent=2))
    print('  Completed '+stage+': '+str(mismatch_count)+' mismatch observations', flush=True)
    return summary


def run(args):
    root = args.output_dir/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    from check_results import synthetic_checks
    checks = synthetic_checks()
    (root/'synthetic_checks.json').write_text(json.dumps(checks, indent=2))
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(window_half_width_frames=10, nominal_assumed_switch_probability=.01,
        switch_probability_sensitivity=SWITCH_PROBABILITIES, posterior_support=.95,
        window_direction_support=.9, window_min_strong_count=6, window_min_strong_coverage=.6,
        max_prior_probability_spread=.1, stages_analyzed_separately=True,
        physical_flipflop_rate_estimated=False, local_geometry_used='90 existing snapshot audits, not all-frame model inputs')
    (root/'settings.json').write_text(json.dumps(settings, indent=2))
    summaries = []
    for stage in args.stages or STAGES:
        summaries.append(run_stage(args, stage, root))
        write_csv(root/'stage_summary.csv', summaries)
    write_report(root, summaries)
    code_root = Path(__file__).resolve().parent.parent
    (root/'code_sha256.json').write_text(json.dumps({str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in code_root.rglob('*.py')}, indent=2))
    (args.output_dir/'LATEST_RUN.txt').write_text(root.name)
    print(str(root), flush=True)


def write_report(root, rows):
    lines = ['# Temporal leaflet membership and observed staying', '',
        'Analyzed {} consecutive frames across {} stage(s). Every frame retains 3,549 identities. Stages are never stitched. Source clocks are converted from ps to ns. The full default analysis begins at Step 6.2 frame 50; the known truncated initial production file contributes only its 4,459 readable frames.'.format(sum(int(r['frames']) for r in rows), len(rows)), '',
        '## Meaning of the probabilities', '',
        'p_outer_model is an exploratory two-state categorical-HMM smoothed posterior; p_inner_model = 1-p_outer_model. It uses earlier AND later observations, so it is not a real-time forecast. It is not a calibrated probability of physical membership. Emissions are estimated from stable directional proxy tracks, not known true labels; held-out lipid checks measure internal consistency with that proxy only.', '',
        'The observation is the JOINT radius/direction category, retaining missing and weak categories. Candidate radius selection is identical to the preceding visual comparison. Stage-specific emissions can learn that global-radius mismatches occur disproportionately in otherwise consistently oriented tracks. This remains a model assumption, not proof that direction is always right.', '',
        'Switch probabilities .001, .01 and .1 per saved frame are ASSUMED sensitivity settings, not fitted kinetic rates. The prior_min/max columns are a sensitivity envelope, not a confidence interval. The nominal setting is .01. A candidate label also requires >=90% matching directional evidence in a clipped +/-10-frame window, >=6 strong observations, >=60% strong coverage, posterior >=95%, and prior-sensitivity spread <=0.1. Otherwise it stays unresolved. Window fractions are observed support, not independent Bernoulli trials.', '',
        '## Local geometry checks', '',
        'The 90 previously saved coordinate snapshots (ten per stage) are independently matched to archived identities, radii and cosines. For mismatch lipids, 8/12/16-neighbor direction votes exclude the target; a 12-neighbor PCA normal checks local alignment and planarity. These are consistency audits only: neighbor direction and the radial normal-orientation convention are not independent ground truth. They are NOT fed into the all-frame HMM, and no all-frame local-surface calculation is claimed. Discordant/unsupported local evidence remains explicitly saved.', '',
        '## Observed staying', '',
        'observed_staying.csv reports two separate proxies: unchanged strict radius+direction labels from the preceding study, and strong direction-only labels. Endpoint retention asks whether both endpoints have the same supported label. Observed persistence asks whether EVERY SAVED snapshot in the interval has that label, excluding windows with unknown labels. Unobserved movement between snapshots is not resolved. Counts and coverage are reported; uncertainty is never treated as a crossing. No-data cases are blank, not zero or 100%. No physical flip-flop rate is inferred and no independence-based confidence interval is applied to correlated overlapping windows.', '',
        'Lag times are 0.01, 0.1, 1 and 10 ns, only when representable by that stage sampling and duration. Equilibration and production are analyzed separately; assumed HMM switching is never reported as measured staying. Three-frame sustained strict-label changes are exported as candidates only, not confirmed membrane crossings.', '',
        'mismatch_cohort_staying.csv repeats observed staying specifically for the unique lipids that ever show a mismatch in that stage. mismatch_lipid_staying.csv reports those values separately for EACH affected lipid. Their complete within-stage histories are used. Cohort selection uses future observations too, so this is descriptive and not a causal forecast of a newly observed mismatch. Per-lipid and cohort count sums are independently checked.', '',
        '| Stage | Frames | Mismatch observations | Candidate inner | Candidate outer | Unresolved |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| {} | {} | {} | {} | {} | {} |'.format(r['stage'], r['frames'], r['mismatch_observations'],
            r['mismatch_candidate_inner'], r['mismatch_candidate_outer'], r['mismatch_unresolved']))
    lines += ['', 'A mismatch observation is ONE lipid in ONE frame. It is not a unique lipid or an independent event. every_lipid.csv gives distinct IDs and their complete stage histories; every_frame.csv gives frame counts. mismatch_probabilities.csv contains every mismatch observation. probabilities.h5 contains all-frame/all-lipid posteriors, window evidence, original observation labels, sensitivity envelopes and proposed candidate labels. Earlier assignments are never overwritten.', '',
        '## Run and inspect', '',
        'Open the project folder in VS Code and select feast-gpu. Run python main.py; each run creates a new timestamped folder. python check_results.py verifies the latest results. python export_lipid.py --stage step6.3_equilibration --resid 1 exports one complete probability timeline from HDF5. Edit the paths with main.py options if folders move. No network or new package installation is needed.', '',
        '## References', '',
        '- HMM forward/backward model concepts: https://deeptime-ml.github.io/latest/notebooks/hmm.html',
        '- Persistence requirements in flip-flop analysis: https://lipyphilic.readthedocs.io/en/v0.12.0/reference/analysis/flip_flop.html', '',
        'This implementation is explicit NumPy/SciPy code; it does not call deeptime or LiPyphilic. Synthetic checks validate algorithm arithmetic, not real-data physical labels.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
