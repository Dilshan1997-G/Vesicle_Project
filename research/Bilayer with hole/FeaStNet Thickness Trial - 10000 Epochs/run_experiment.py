"""Train, evaluate, plot, and verify the 10,000-epoch thickness experiment."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from PIL import Image


ROOT = Path(__file__).resolve().parent
STATUS = ROOT / 'run_status.json'
EPOCHS = 10_000


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def status(stage, detail=None):
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(stage=stage, detail=detail, pid=os.getpid(),
                                         updated_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding='utf-8')
    temporary.replace(STATUS)


def run(script, *args):
    environment = os.environ.copy()
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        environment[variable] = '1'
    subprocess.run([sys.executable, '-B', str(ROOT / script), *args], cwd=ROOT, env=environment, check=True)


def verify():
    frames = read_csv(ROOT / 'inputs' / 'frame_thickness_and_splits.csv')
    assert len(frames) == 475
    test_ids = {row['row'] for row in frames if row['split'] == 'test'}
    assert len(test_ids) == 79
    for name in ('thickness_only', 'joint'):
        folder = ROOT / 'outputs' / name
        history = read_csv(folder / 'history.csv')
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        assert [int(row['epoch']) for row in history] == list(range(1, EPOCHS + 1))
        assert metrics['epochs_completed'] == EPOCHS
        selected = float(history[metrics['best_epoch'] - 1]['validation_loss'])
        assert selected <= min(float(row['validation_loss']) for row in history) + 1e-6
        test = [row for row in read_csv(folder / 'predictions.csv') if row['split'] == 'test']
        assert {row['row'] for row in test} == test_ids and len(test) == 79
        rmse = math.sqrt(sum(float(row['residual_nm'])**2 for row in test) / len(test))
        assert math.isclose(rmse, metrics['test']['thickness_rmse_nm'], rel_tol=1e-6)
        assert all((folder / file).stat().st_size > 0 for file in ('best.pt', 'final.pt', 'resume.pt'))
    joint = ROOT / 'outputs' / 'joint'
    assert len(read_csv(joint / 'reconstruction_geometry_qc.csv')) == 79
    assert len(list((joint / 'reconstructed_ply').rglob('*.ply'))) == 79
    results = ROOT / '10000 Epoch Results and Graphs'
    assert (results / 'RESULTS.md').is_file() and len(read_csv(results / 'held_out_frame_results.csv')) == 79
    plots = list(results.glob('*.png'))
    assert len(plots) == 10
    for plot in plots:
        with Image.open(plot) as image:
            image.verify()


if __name__ == '__main__':
    try:
        status('checking GPU and inputs')
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('The Feast GPU environment does not see a CUDA device')
        run('main.py', '--stage', 'smoke')
        status('training', 'See outputs/thickness_only/history.csv and outputs/joint/history.csv for epoch progress.')
        run('main.py', '--stage', 'train', '--epochs', str(EPOCHS), '--patience', str(EPOCHS + 1))
        status('exporting results')
        run('visualization.py')
        run('plot_results.py')
        verify()
        status('complete', 'Verified 10,000 epochs per model, 79 test predictions per model, 79 PLYs, and 10 labeled graphs.')
        print('Run complete. Test metrics and plots were verified.', flush=True)
    except Exception as error:
        status('failed', repr(error))
        raise
