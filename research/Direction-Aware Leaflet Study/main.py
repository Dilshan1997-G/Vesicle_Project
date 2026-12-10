import argparse
import os.path as osp

from utils.analysis import run


root = osp.dirname(osp.realpath(__file__))
parser = argparse.ArgumentParser(description='Direction-aware per-lipid leaflet study')
parser.add_argument('--data-dir', default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--baseline-dir', default=(
    r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1'
    r'\New Bilayer Project - NOV 2026\Bilayer details\results\run_20261105_120938'))
parser.add_argument('--snapshot-dir', default=osp.join(root, 'inputs', 'snapshots'))
parser.add_argument('--output-dir', default=osp.join(root, 'results'))


if __name__ == '__main__':
    run(parser.parse_args())
