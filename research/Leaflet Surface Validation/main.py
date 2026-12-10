import argparse
import os.path as osp

from utils.analysis import run


root = osp.dirname(osp.realpath(__file__))
parser = argparse.ArgumentParser(description='Independent vesicle leaflet surface diagnostic')
parser.add_argument('--data-dir', default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--baseline-dir', default=(
    r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1'
    r'\New Bilayer Project - NOV 2026\Bilayer details\results\run_20261105_120938'))
parser.add_argument('--snapshot-dir', default=osp.join(root, 'inputs', 'snapshots'))
parser.add_argument('--output-dir', default=osp.join(root, 'results'))
parser.add_argument('--cutoff-min', type=float, default=.8)
parser.add_argument('--cutoff-max', type=float, default=2.)
parser.add_argument('--cutoff-step', type=float, default=.1)
parser.add_argument('--plateau-width', type=float, default=.1,
                    help='Minimum physical cutoff span of a stable plateau, nm.')


if __name__ == '__main__':
    args = parser.parse_args()
    if not 0 < args.cutoff_min < args.cutoff_max or args.cutoff_step <= 0:
        parser.error('Invalid cutoff range.')
    run(args)
