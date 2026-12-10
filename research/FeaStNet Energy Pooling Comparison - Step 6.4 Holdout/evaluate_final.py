"""Evaluate the final global-pooling checkpoint and verify checkpoint epochs."""
import json
from pathlib import Path

import torch

from models.networks import FeaStNet
from utils.dataset import TrialData, write_csv
from utils.train_eval import epoch


ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    dataset = TrialData(ROOT, device)
    test = dataset.groups["test"]
    assert [(dataset.rows[i]["stage"], int(dataset.rows[i]["frame"])) for i in test] == [
        ("step6.4_equilibration", frame) for frame in range(101)
    ]

    for name in ("separate_leaflet_pooling", "global_mean_pooling"):
        folder = ROOT / "outputs" / name
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        assert best["epoch"] == metrics["best_epoch"]
        final = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        assert final["epoch"] == metrics["epochs_completed"] == 10000

    settings = final["settings"]
    assert settings["pooling"] == "global_mean"
    model = FeaStNet(dataset.reference, heads=settings["heads"]).to(device)
    model.load_state_dict(final["model"])
    metrics, rows, _ = epoch(model, dataset, test, settings["batch_size"], joint=False,
                             weight=0, collect=True)
    write_csv(folder / "epoch_10000_test_predictions.csv", rows)
    (folder / "epoch_10000_test_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified both checkpoint pairs and evaluated the final global model.", flush=True)


if __name__ == "__main__":
    main()
