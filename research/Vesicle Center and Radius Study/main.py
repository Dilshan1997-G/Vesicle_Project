import argparse
import os.path as osp

from utils.analysis import run


root = osp.dirname(osp.realpath(__file__))
parser = argparse.ArgumentParser(description='Vesicle center, radius valley and lipid direction study')
parser.add_argument('--data-dir', default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--snapshot-dir', default=osp.join(root, 'inputs', 'snapshots'))
parser.add_argument('--output-dir', default=osp.join(root, 'results'))


if __name__ == '__main__':
    run(parser.parse_args())
