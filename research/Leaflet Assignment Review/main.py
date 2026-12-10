import argparse
import os.path as osp

from utils.analysis import run


parser = argparse.ArgumentParser(description='Review uncertain leaflet assignments')
parser.add_argument('--data-dir', default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--baseline-dir', default=osp.join(
    osp.dirname(osp.realpath(__file__)), 'inputs', 'baseline'))
parser.add_argument('--output-dir', default=osp.join(
    osp.dirname(osp.realpath(__file__)), 'results'))
parser.add_argument('--window', type=int, default=5,
                    help='Maximum distance to each original confident frame.')
parser.add_argument('--stages', nargs='+', default=None)


if __name__ == '__main__':
    args = parser.parse_args()
    if args.window < 1:
        parser.error('window must be positive')
    run(args)
