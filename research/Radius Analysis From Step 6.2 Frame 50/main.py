import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import os.path as osp

from utils.analysis import run


root = osp.dirname(osp.realpath(__file__))
parser = argparse.ArgumentParser(description='Full radius study from step 6.2 frame index 50')
parser.add_argument('--data-dir', default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--output-dir', default=osp.join(root, 'results'))
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--max-frames-per-stage', type=int, default=0,
                    help='0 processes every readable frame; positive values are smoke tests only.')


if __name__ == '__main__':
    args = parser.parse_args()
    if args.workers < 1 or args.max_frames_per_stage < 0:
        parser.error('Invalid worker or frame limit.')
    run(args)
