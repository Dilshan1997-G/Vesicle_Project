"""Run stage-wise temporal analysis; all previous inputs remain read-only."""
import argparse
from pathlib import Path
from utils.analysis import run


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    project = Path(r'C:\Users\dmg9499\Documents\ANACONDA\Vesicle_Project\Project_1\New Bilayer Project - NOV 2026')
    parser = argparse.ArgumentParser(description='Temporal leaflet evidence and exploratory probabilities')
    parser.add_argument('--archive', type=Path, default=project/'Radius Analysis From Step 6.2 Frame 50'/'results'/'run_20261108_111258')
    parser.add_argument('--simple-views', type=Path, default=project/'Random Frame Simple Views - Steps 6.3 Onward')
    parser.add_argument('--step62-views', type=Path, default=project/'Step 6.2 Visual Comparison - 10 Frames'/'results'/'run_20261108_134239')
    parser.add_argument('--output-dir', type=Path, default=root/'results')
    parser.add_argument('--stages', nargs='*', default=None)
    run(parser.parse_args())
