"""Build and check separate leaflet meshes from Step 6.2 frame 30 onward."""
import argparse
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from utils.dataset import STAGES
from utils.pipeline import run


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    project = Path(r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026')
    fixed = project/'Fixed Leaflet Labels from Step 6.0'/'results'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)\DLPC_vesicle_100A\gromacs'))
    parser.add_argument('--fixed-run', type=Path, default=fixed/'run_20261108_182204')
    parser.add_argument('--output-dir', type=Path, default=root/'results')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--stages', nargs='+', choices=STAGES[2:])
    parser.add_argument('--max-frames', type=int, default=0, help='Limit each stage for a quick trial')
    args = parser.parse_args()
    if args.workers < 1 or args.max_frames < 0:
        parser.error('Use at least one worker and a nonnegative frame limit.')
    run(args)
