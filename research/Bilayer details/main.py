import argparse
import os.path as osp

from utils import run


parser = argparse.ArgumentParser(description='DLPC bilayer leaflet census')
parser.add_argument('--data-dir', type=str, default=(
    r'C:\Users\dmg9499\Downloads\DLPC_vesicle_100A (1)'
    r'\DLPC_vesicle_100A\gromacs'))
parser.add_argument('--output-dir', type=str, default=None)
parser.add_argument('--stages', nargs='+', default=None,
                    help='Optional stage names, without file extensions.')
parser.add_argument('--max-frames', type=int, default=0,
                    help='0 reads every available frame; otherwise a smoke run.')
parser.add_argument('--cos-min', type=float, default=0.20)
parser.add_argument('--radial-margin', type=float, default=0.15,
                    help='Uncertainty band on each side of the shell split, nm.')


if __name__ == '__main__':
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = osp.join(osp.dirname(osp.realpath(__file__)), 'results')
    if not 0 <= args.cos_min < 1 or args.radial_margin < 0:
        parser.error('Invalid classification thresholds.')
    run(args)
