"""Evaluate and plot a matched Step 6.4 pooling comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import csv


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "Graphs - Simple Labels"
NAMES = ("separate_leaflet_pooling", "global_mean_pooling")
LABELS = ("Separate leaflet pooling", "Global mean pooling")
COLORS = ("#245582", "#aa472c")
CHECKPOINTS = ("Best validation", "Epoch 10,000")
EPOCHS = 10000
ENERGY = "Energy (kBT)"
RMSE = "Energy RMSE (kBT)"
FORMULA = "Direct geometric formula"
REF = "Reference energy"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#dce5ee",
    "axes.labelcolor": "#23394f",
    "text.color": "#172b42",
    "savefig.facecolor": "white",
    "font.size": 10,
})


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def summarize(reference, predicted):
    error = predicted - reference
    squares = error ** 2
    return dict(
        frames=len(reference),
        rmse_kBT=float(np.sqrt(np.mean(squares))),
        mae_kBT=float(np.mean(abs(error))),
        mean_bias_kBT=float(np.mean(error)),
        r2=float(1 - np.sum(squares) / np.sum((reference - reference.mean()) ** 2)),
    )


def save(fig, title, name):
    fig.suptitle(title, fontweight="bold", fontsize=16)
    fig.savefig(FIGURES / name, dpi=170, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def evaluate():
    inputs = csv_rows(ROOT / "inputs" / "frame_energy_and_splits.csv")
    test = [i for i, row in enumerate(inputs) if row["split"] == "test"]
    assert [(inputs[i]["stage"], int(inputs[i]["frame"])) for i in test] == [
        ("step6.4_equilibration", frame) for frame in range(101)
    ]
    folders = [OUTPUTS / name for name in NAMES]
    energy_metric = "energy_rmse_kBT"
    training = [read_json(folder / "settings.json") for folder in folders]
    for field in ("heads", "batch_size", "seed", "learning_rate", "max_epochs",
                  "early_stop_patience", "energy_mean_kBT", "energy_std_kBT",
                  "split_counts", "reconstruction_weight", "device"):
        assert training[0][field] == training[1][field], field
    histories = [csv_rows(folder / "history.csv") for folder in folders]
    best_metrics = [read_json(folder / "metrics.json") for folder in folders]
    prediction_rows = [csv_rows(folder / "predictions.csv") for folder in folders]
    best_epochs = [metrics["best_epoch"] for metrics in best_metrics]
    times = []
    results = []
    convergence = []
    reference = column([inputs[i] for i in test], "total_energy_kBT")
    formula = column([inputs[i] for i in test], "formula_on_pore_kBT")
    predicted = [[], []]
    all_test_rows = [dict(row=int(idx), stage=inputs[idx]["stage"], frame=int(inputs[idx]["frame"]),
                          reference_energy_kBT=float(reference[i]), formula_on_pore_kBT=float(formula[i]))
                     for i, idx in enumerate(test)]

    for i, folder in enumerate(folders):
        history = histories[i]
        best_epoch = best_epochs[i]
        assert best_metrics[i]["epochs_completed"] == EPOCHS
        assert list(column(history, "epoch")) == list(range(1, EPOCHS + 1))
        validation_loss = column(history, "validation_loss")
        assert validation_loss[best_epoch - 1] <= validation_loss.min() + 1e-6
        times.append(float(column(history, "elapsed_seconds").sum()))
        for step in sorted({1, 45, 500, 1000, best_epoch, EPOCHS}):
            convergence.append(dict(pooling=LABELS[i], **history[step - 1]))
        best_test = [row for row in prediction_rows[i] if row["split"] == "test"]
        final_test = csv_rows(folder / "epoch_10000_test_predictions.csv")
        for j, rows in enumerate((best_test, final_test)):
            assert [int(row["frame"]) for row in rows] == list(range(101))
            assert [int(row["row"]) for row in rows] == list(test)
            np.testing.assert_allclose(column(rows, "reference_energy_kBT"), reference, rtol=0, atol=1e-9)
            np.testing.assert_allclose(column(rows, "formula_on_pore_kBT"), formula, rtol=0, atol=1e-9)
            energy = column(rows, "predicted_energy_kBT")
            predicted[j].append(energy)
            metrics = summarize(reference, energy)
            recorded = best_metrics[i]["test"] if j == 0 else read_json(
                folder / "epoch_10000_test_metrics.json")
            np.testing.assert_allclose(metrics["rmse_kBT"], recorded[energy_metric], rtol=1e-5)
            step = best_epoch if j == 0 else EPOCHS
            results.append(dict(pooling=LABELS[i], checkpoint=CHECKPOINTS[j], epoch=step, **metrics))
            prefix = NAMES[i] + ("_best" if j == 0 else "_final")
            for row, estimate, residual in zip(all_test_rows, energy, energy - reference):
                row[prefix + "_prediction_kBT"] = float(estimate)
                row[prefix + "_residual_kBT"] = float(residual)

    for label, estimate in ((FORMULA, formula),
                            ("Training mean", np.full(len(test), training[0]["energy_mean_kBT"]))):
        results.append(dict(pooling=label, checkpoint="Baseline", epoch="",
                            **summarize(reference, estimate)))
    write_csv(OUTPUTS / "checkpoint_comparison.csv", results)
    write_csv(OUTPUTS / "step_6_4_predictions_comparison.csv", all_test_rows)
    write_csv(OUTPUTS / "convergence_checkpoints.csv", convergence)
    return histories, best_epochs, times, results, reference, formula, predicted, prediction_rows


def make_graphs(histories, best_epochs, results, reference, formula, predicted, prediction_rows):
    FIGURES.mkdir(exist_ok=True)
    for filename, title, field, ylabel in (
        ("01_learning_objective.png", "Standardized energy loss during training", "loss", "Mean squared error"),
        ("02_energy_error_during_training.png", "Energy prediction error during training", "energy_rmse_kBT", RMSE),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
        for ax, history, label, best in zip(axes, histories, LABELS, best_epochs):
            steps = column(history, "epoch")
            ax.plot(steps, column(history, "train_" + field), color="#245582", label="Training", alpha=0.85)
            ax.plot(steps, column(history, "validation_" + field), color="#ad502d", label="Validation", alpha=0.85)
            ax.axvline(best, color="#475569", linestyle=":", label=f"Best validation · epoch {best:,}")
            ax.set(xlabel="Training epoch (log scale)", ylabel=ylabel, xscale="log", yscale="log", title=label)
            ax.legend()
        save(fig, title, filename)

    fig, ax = plt.subplots(figsize=(9.5, 4.5), layout="constrained")
    for history, label, color in zip(histories, LABELS, COLORS):
        ax.step(column(history, "epoch"), column(history, "learning_rate"),
                where="post", label=label, color=color)
    ax.set(xlabel="Training epoch (log scale)", ylabel="Learning rate", xscale="log", yscale="log")
    ax.legend()
    save(fig, "Learning rate during training", "03_learning_rate.png")

    frames = np.arange(len(reference))
    for mode, filename, title, ylabel in (
        ("curve", "04_step_6_4_total_energy.png", "Reference and predicted Step 6.4 energy", ENERGY),
        ("parity", "05_predicted_vs_reference.png", "Predicted versus reference energy on Step 6.4", "Predicted energy (kBT)"),
        ("residual", "06_residual_by_frame.png", "Signed energy error on Step 6.4", "Prediction minus reference (kBT)"),
        ("histogram", "07_residual_distribution.png", "Distribution of Step 6.4 energy errors", "Number of test frames"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
        all_values = np.r_[reference, formula, np.ravel(predicted)]
        errors = np.r_[formula - reference, np.ravel(np.array(predicted) - reference)]
        bins = np.histogram_bin_edges(errors, bins=20)
        for ax, checkpoint, pair in zip(axes, CHECKPOINTS, predicted):
            ax.set_title(checkpoint)
            ax.set_ylabel(ylabel)
            if mode == "curve":
                ax.plot(frames, reference, color="#111827", linewidth=2.2, label=REF)
                ax.plot(frames, formula, color="#218277", linestyle="--", label=FORMULA)
            elif mode == "parity":
                limits = [float(all_values.min()) - 8, float(all_values.max()) + 8]
                ax.plot(limits, limits, color="#64748b", linestyle=":", label="Perfect prediction")
                ax.scatter(reference, formula, color="#218277", s=12, alpha=0.65, label=FORMULA)
                ax.set(xlim=limits, ylim=limits)
                ax.set_aspect("equal", adjustable="box")
            elif mode == "residual":
                ax.axhline(0, color="#64748b", linestyle=":")
                ax.plot(frames, formula - reference, color="#218277", linestyle="--", label=FORMULA)
            else:
                ax.axvline(0, color="#64748b", linestyle=":")
                ax.hist(formula - reference, bins=bins, histtype="step", color="#218277", linewidth=1.6, label=FORMULA)
            for values, label, color in zip(pair, LABELS, COLORS):
                if mode == "curve":
                    ax.plot(frames, values, color=color, label=label)
                elif mode == "parity":
                    ax.scatter(reference, values, color=color, s=12, alpha=0.72, label=label)
                elif mode == "residual":
                    ax.plot(frames, values - reference, color=color, label=label)
                else:
                    ax.hist(values - reference, bins=bins, histtype="step", linewidth=1.6, color=color, label=label)
            ax.set_xlabel("Reference energy (kBT)" if mode == "parity" else
                          ("Prediction minus reference (kBT)" if mode == "histogram" else "Step 6.4 frame index"))
            ax.legend(fontsize=8)
        save(fig, title, filename)

    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    x = np.arange(2)
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        values = [results[2 * i + j]["rmse_kBT"] for j in range(2)]
        bars = ax.bar(x + (i - 0.5) * 0.32, values, width=0.32, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3)
    formula_rmse = results[-2]["rmse_kBT"]
    ax.axhline(formula_rmse, color="#218277", linestyle="--", label=f"{FORMULA} · {formula_rmse:.2f}")
    ax.margins(y=0.15)
    ax.set(xticks=x, xticklabels=CHECKPOINTS, ylabel=RMSE)
    ax.legend()
    save(fig, "Held-out energy error by pooling method", "08_test_error_summary.png")

    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    labels = ("Step 6.2 train", "Step 6.3 train", "Step 6.3 validation", "Step 6.4 test")
    groups = (("step6.2_equilibration", "train"), ("step6.3_equilibration", "train"),
              ("step6.3_equilibration", "validation"), ("step6.4_equilibration", "test"))
    for i, (rows, label, color) in enumerate(zip(prediction_rows, LABELS, COLORS)):
        values = []
        for stage, split in groups:
            group = [row for row in rows if row["stage"] == stage and row["split"] == split]
            values.append(float(np.sqrt(np.mean(column(group, "residual_kBT") ** 2))))
        bars = ax.bar(np.arange(len(groups)) + (i - 0.5) * 0.32, values,
                      width=0.32, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.margins(y=0.15)
    ax.set(xticks=np.arange(len(labels)), xticklabels=labels, ylabel=RMSE)
    ax.legend()
    save(fig, "Energy error by stage and split at the validation-selected checkpoints",
         "09_energy_error_by_stage.png")

    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    splits = ("train", "validation", "test")
    split_colors = ("#245582", "#ad502d", "#218277")
    for index, (split, color) in enumerate(zip(splits, split_colors)):
        values = column([row for row in prediction_rows[0] if row["split"] == split], "reference_energy_kBT")
        ax.hlines(index, values.min(), values.max(), linewidth=5, color=color)
        ax.scatter(values, np.full(len(values), index), color=color, s=13, alpha=0.6)
        ax.text(values.max() + 25, index, f"{values.min():.2f}–{values.max():.2f}", va="center")
    ax.set(yticks=np.arange(3), yticklabels=("Training", "Validation", "Test"), xlabel=ENERGY)
    ax.set_xlim(475, 2150)
    ax.set_ylim(-0.55, 2.55)
    save(fig, "Reference energy ranges by data split", "10_energy_ranges_by_split.png")


def write_report(best_epochs, times, results, histories):
    lines = [
        "# FeaStNet energy-only pooling comparison",
        "",
        "The global mean averages the 128 features over the whole connected pore mesh. "
        "The previous model averages each leaflet separately and concatenates the two summaries. "
        "The downstream input width changes from 256 to 128, reducing the first pooled linear layer by 16,384 weights.",
        "",
        "Both runs use the same intact-frame energy labels and pore graphs, 148 training frames "
        "from Steps 6.2 and 6.3, 19 validation frames from Step 6.3, and all 101 Step 6.4 test frames. "
        "Five boundary and gap frames are excluded. The split, seed, batch size, optimizer, scheduler, "
        "and 10,000-epoch budget match the previous energy-only run. Step 6.4 is below the training energy range.",
        "",
        "The loss is mean squared error on total energy standardized with the training mean "
        "(1054.395 kBT) and standard deviation (306.099 kBT). Both models use seed 42, "
        "batch size 8, four FeaStConv heads, AdamW at 0.001 with weight decay 0.0001, "
        "and ReduceLROnPlateau with factor 0.5, patience 4, and minimum learning rate 0.00001.",
        "",
        "## Step 6.4 test results",
        "",
        "| Pooling method or baseline | Checkpoint | Epoch | RMSE (kBT) | MAE (kBT) | Mean signed error (kBT) | R² |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['pooling']} | {row['checkpoint']} | {row['epoch']} | "
            f"{row['rmse_kBT']:.2f} | {row['mae_kBT']:.2f} | {row['mean_bias_kBT']:+.2f} | {row['r2']:.3f} |"
        )
    for index, checkpoint in enumerate(CHECKPOINTS):
        separate = results[index]["rmse_kBT"]
        whole = results[2 + index]["rmse_kBT"]
        direction = "lower" if whole < separate else "higher"
        lines.append(f"\nAt **{checkpoint.lower()}**, global pooling had **{abs(whole - separate):.2f} kBT** "
                     f"{direction} test RMSE than separate pooling.")
    lines.extend([
        "",
        "Checkpoint selection uses the Step 6.3 validation loss. Epoch 10,000 is the prespecified end "
        "of training. These are single-seed results for the next stage of the same trajectory.",
        "",
        "## Convergence and runtime",
        "",
        "| Pooling | Training loss, first → last | Validation loss, first → best → last | Logged training time |",
        "|---|---|---|---:|",
    ])
    for label, best, seconds, history in zip(LABELS, best_epochs, times, histories):
        train, val = column(history, "train_loss"), column(history, "validation_loss")
        lines.append(f"| {label} | {train[0]:.6g} → {train[-1]:.6g} | "
                     f"{val[0]:.6g} → {val[best - 1]:.6g} → {val[-1]:.6g} | {seconds / 60:.1f} min |")
    lines.extend([
        "",
        "## Graphs",
        "",
    ])
    descriptions = (
        "Standardized training and validation loss",
        "Training and validation RMSE in kBT",
        "Learning-rate schedule",
        "Energy versus Step 6.4 frame",
        "Predicted versus reference energy",
        "Signed error versus frame",
        "Signed error distribution",
        "Test RMSE by checkpoint",
        "Energy RMSE by stage and split",
        "Reference energy ranges",
    )
    graphs = sorted(FIGURES.glob("*.png"))
    assert len(graphs) == len(descriptions)
    for description, path in zip(descriptions, graphs):
        lines.append(f"- [{description}](Graphs%20-%20Simple%20Labels/{path.name})")
    lines.extend([
        "",
        "## Saved files",
        "",
        "- The inputs folder contains the matched mesh arrays, target energies, split and provenance.",
        "- Each method has its per-epoch history, settings, validation-selected and final checkpoints, metrics and predictions.",
        "- The outputs folder contains the checkpoint comparison, all test predictions side by side by frame key, "
        "and convergence snapshots.",
        "",
        "To reproduce global training in the same feast-gpu environment, run the following in a fresh output directory.",
        "",
        "```powershell",
        "python main.py --epochs 10000 --patience 10001 --batch 8 --heads 4 --lr 0.001 --seed 42 --output outputs_repeat",
        "```",
        "",
        "The baseline architecture is included in models/separate_leaflet_networks.py, and its existing "
        "run artifacts are copied into outputs/separate_leaflet_pooling. Run python evaluate_final.py and python compare_pooling.py "
        "after the primary run has finished to regenerate this comparison.",
    ])
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    histories, best_epochs, times, results, ref, formula, predicted, rows = evaluate()
    make_graphs(histories, best_epochs, results, ref, formula, predicted, rows)
    write_report(best_epochs, times, results, histories)
    print(f"Verified {EPOCHS:,} epochs per method and {len(ref)} matched Step 6.4 test frames.", flush=True)


if __name__ == "__main__":
    main()



