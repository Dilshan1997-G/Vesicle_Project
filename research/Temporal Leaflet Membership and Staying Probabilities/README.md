# Temporal Leaflet Membership and Staying Probabilities

This new experiment follows the same 3,549 lipid IDs through **every consecutive archived frame**, from Step 6.2 frame 50 through the last production stage. It preserves all prior studies and original MD files. Separate result folders are created for the nine stages. No stage boundaries are joined.

## Open in VS Code

1. Open this folder in VS Code.
2. Select the existing **feast-gpu** Python interpreter.
3. Open a terminal here and run:

```powershell
python main.py
python check_results.py
```

The first command creates a fresh `results/run_YYYYMMDD_HHMMSS` folder. The second independently verifies the latest completed run. No GPU or internet is required. The code uses the installed NumPy, SciPy, h5py and Matplotlib packages. The command-line main script, simple utility functions, and separate plotting module follow the supplied FeaStNet reference's organization; this is a scientific analysis, not a neural network training task.

To run just one stage:

```powershell
python main.py --stages step6.3_equilibration
```

Default input folders point to the earlier studies in your specified vesicle project location. These are read only. If folders move, use `--archive`, `--simple-views` and `--step62-views` to specify their new locations. The archive is the full previous radius analysis, not a new MD simulation. This avoids rereading the very large original trajectories. The three preceding analyses must remain available to rerun; this folder contains its own complete output arrays for inspecting results independently.

## What the numbers mean, simply

- **Inner/outer model probability:** an exploratory estimate using radius/direction observations before and after the current frame. Inner = 1 minus outer. This is a smoothed interpretation of the recorded trajectory, not a prediction of the future or a calibrated physical certainty.
- **Window outer-direction fraction:** the fraction of strong directional observations pointing outward in a +/-10-frame window. This is direct evidence, not a model probability. The number of usable observations and their coverage are also saved.
- **Prior sensitivity:** how much the estimate changes when the model's assumed switching tendency changes. It is not a statistical confidence interval.
- **Candidate inner/outer:** posterior >=95%, direct directional window support >=90%, sufficient window coverage, and small prior sensitivity. Anything else remains unresolved. These labels never replace the earlier study's assignments.
- **Observed staying:** how often the previous strict labels (or, separately, direction-only labels) remain unchanged over a stated lag time. We report endpoints and uninterrupted labels at every SAVED frame separately. Uncertain observations are excluded and coverage is reported. This is a label-persistence proxy, not proof that a lipid physically stayed there between saved snapshots.

Emissions are learned from stable directional proxy tracks. A deterministic 20% of lipid IDs are held out of emission fitting. Agreement with those same kind of proxy labels is an internal check, NOT known true-label accuracy. Switch probabilities 0.001, 0.01 and 0.1 per saved frame are assumptions; they are never presented as measured leaflet-switching rates. The nominal value is 0.01. The three settings have different physical timescales between stages because output intervals differ; do not compare them as physical rates.

Local neighbor and surface-normal checks use the 90 real coordinate snapshots saved by the preceding visualization analyses. They audit consistency; they are not all-frame surface models and are not HMM inputs. The target lipid is excluded from its neighbor vote. Unsupported or conflicting local checks are retained, not hidden.

The full report gives the exact rules and limitations. Zero confirmed events does not imply zero physical transition probability. Strict-label changes are saved as **candidates**, not physical flip-flops. No arbitrary kinetic probability or physical flip-flop rate is fitted from them.

## Where to look

`results/LATEST_RUN.txt` names the latest completed run. Inside that run:

- `REPORT.md`: method explanation and stage summaries.
- `stage_summary.csv`: mismatch observations, distinct affected lipids, candidate memberships and unresolved counts.
- Each stage's `figures/`: simple probability timelines and an observed-staying plot.
- `tables/mismatch_probabilities.csv`: inner/outer estimate for every mismatch observation.
- `tables/every_lipid.csv`: one summary row for each lipid ID.
- `tables/every_frame.csv`: one row per frame.
- `tables/observed_staying.csv`: retention and persistence, with lag times, counts and coverage.
- `tables/mismatch_cohort_staying.csv`: the same staying analysis restricted to lipids that ever show a mismatch in that stage.
- `tables/mismatch_lipid_staying.csv`: inner/outer staying evidence for EACH individual affected lipid, with evaluable counts and coverage. No evaluable observations means blank, never a fabricated probability.
- `tables/local_mismatch_audit.csv`: neighbor/surface checks for mismatch lipids in sampled coordinate snapshots.
- `tables/strict_label_change_candidates.csv`: sustained strict-label changes requiring further review.
- `probabilities.h5`: complete probabilities, sensitivity ranges, window evidence and observation labels for every frame and lipid.
- `model.json`, `settings.json`, `validation/`: reproducibility and verification records.

A mismatch observation means one lipid in one frame. A lipid that is mismatched in 20 frames contributes 20 observations, but is still one unique lipid. Frames are correlated, so these observations are not treated as independent statistical samples.

The ever-mismatch cohort is a descriptive selection using the complete stage history. Its staying values describe those affected lipids; they are not causal predictions of what a newly mismatched lipid will do. Their full within-stage histories are used, including frames in which they are not mismatched. Observations are not stitched across stages.

## Export one lipid to a readable CSV

```powershell
python export_lipid.py --stage step6.3_equilibration --resid 1
```

This reads the saved HDF5 probabilities and writes a CSV in that stage's tables folder. It never opens original MD data. Use `--run` to select an earlier run and `--output` for a different output filename. Existing exports are preserved.

## Code map

`main.py` selects paths and starts the run. `utils/analysis.py` handles the analysis and outputs; `utils/temporal.py` has the count/window/persistence calculations; `utils/model.py` contains the small explicit two-state HMM; `utils/local.py` contains local-neighbor checks; `visualization.py` makes the simple figures. `check_results.py` has known-answer synthetic checks plus full saved-data verification.

References: https://deeptime-ml.github.io/latest/notebooks/hmm.html and https://lipyphilic.readthedocs.io/en/v0.12.0/reference/analysis/flip_flop.html. The implementation uses NumPy/SciPy directly, not either cited package.
