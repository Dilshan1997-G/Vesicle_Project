"""Compare the validation-selected and epoch-10000 checkpoints on Step 6.4."""
import json
from pathlib import Path

import numpy as np
import torch

from models.networks import FeaStNet
from utils.dataset import TrialData, csv_rows, write_csv
from utils.train_eval import epoch


ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    dataset = TrialData(ROOT, device)
    test = dataset.groups['test']
    assert len(test) == 101
    assert all(dataset.rows[i]['stage'] == 'step6.4_equilibration' for i in test)
    comparison = []
    for name, joint in [('energy_only', False), ('joint', True)]:
        folder = ROOT / 'outputs' / name
        history = csv_rows(folder / 'history.csv')
        assert [int(row['epoch']) for row in history] == list(range(1, 10001))
        metrics = json.loads((folder / 'metrics.json').read_text())
        assert metrics['epochs_completed'] == 10000
        selected = metrics['best_epoch']
        assert float(history[selected-1]['validation_loss']) <= min(
            float(row['validation_loss']) for row in history) + 1e-6
        selected_checkpoint = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
        assert selected_checkpoint['epoch'] == selected
        checkpoint = torch.load(folder / 'final.pt', map_location=device, weights_only=True)
        assert checkpoint['epoch'] == 10000
        settings = checkpoint['settings']
        model = FeaStNet(dataset.reference, heads=settings['heads']).to(device)
        model.load_state_dict(checkpoint['model'])
        final, predictions, _ = epoch(model, dataset, test, settings['batch_size'], joint,
                                      settings['reconstruction_weight'], collect=True)
        if joint:
            final['rim_rmse_nm'] = float(np.sqrt(np.mean([r['rim_rmse_nm']**2 for r in predictions])))
        write_csv(folder / 'epoch_10000_test_predictions.csv', predictions)
        (folder/'epoch_10000_test_metrics.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
        for label, step, result in [('Best validation', selected, metrics['test']),
                                    ('Final epoch', 10000, final)]:
            comparison.append(dict(model=name, checkpoint=label, epoch=step,
                                   energy_rmse_kBT=result['energy_rmse_kBT'],
                                   energy_mae_kBT=result['energy_mae_kBT'],
                                   position_rmse_nm=result.get('position_rmse_nm',''),
                                   rim_rmse_nm=result.get('rim_rmse_nm','')))
    write_csv(ROOT / 'outputs' / 'checkpoint_comparison.csv', comparison)
    lines = ['# Checkpoints evaluated on Step 6.4', '',
             'All rows use the same 101 test frames. Checkpoint selection used validation frames from Step 6.3.',
             '', '| Model | Checkpoint | Epoch | Energy RMSE (kBT) | Position RMSE (nm) | Rim RMSE (nm) |',
             '|---|---|---:|---:|---:|---:|']
    for row in comparison:
        cells = [row['model'].replace('_', ' '), row['checkpoint'], str(row['epoch']),
                 f"{row['energy_rmse_kBT']:.2f}"]
        cells.extend(f'{row[key]:.3f}' if row[key] != '' else '—'
                     for key in ('position_rmse_nm','rim_rmse_nm'))
        lines.append('| ' + ' | '.join(cells) + ' |')
    (ROOT / 'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Verified 10,000 logged epochs per model and evaluated both final checkpoints.', flush=True)


if __name__ == '__main__':
    main()

