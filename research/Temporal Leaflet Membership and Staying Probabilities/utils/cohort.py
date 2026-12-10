"""Staying evidence specifically for the lipids that ever show a mismatch."""
from .temporal import retention


def mismatch_cohort_staying(previous, direction, mismatch, times, identities, out):
    from .analysis import write_csv
    from visualization import plot_staying
    ever = mismatch.any(axis=0)
    aggregate, details = [], []
    for name, labels in [('strict_previous_radius_direction', previous), ('strong_direction_only', direction)]:
        per_lipid = []
        rows = retention(labels[:, ever], times, detail_rows=per_lipid, resids=identities[ever, 1])
        aggregate.extend([{'evidence': name, 'cohort': 'lipids_ever_mismatch_in_this_stage',
                           'cohort_lipids': int(ever.sum()), **row} for row in rows])
        details.extend([{'evidence': name, **row} for row in per_lipid])
    write_csv(out/'tables'/'mismatch_cohort_staying.csv', aggregate)
    fields = ['evidence', 'resid', 'leaflet', 'lag_ns', 'start_opportunities', 'endpoint_evaluable',
              'endpoint_same', 'endpoint_retention', 'endpoint_coverage', 'path_evaluable', 'path_same',
              'observed_persistence', 'path_coverage']
    write_csv(out/'tables'/'mismatch_lipid_staying.csv', details, fields)
    plot_staying(out.name+' | ever-mismatch cohort', aggregate, out/'figures'/'mismatch_cohort_staying.png')
    return len(details)
