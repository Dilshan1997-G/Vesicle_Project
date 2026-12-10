"""Export one frame as separate PLYs and make a quality review image."""
import argparse
from pathlib import Path

from utils.review import export_frame


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run or root/'results'/(root/'results'/'LATEST_RUN.txt').read_text().strip()
    output = args.output or root/'exports'/args.stage/f'frame_{args.frame:05d}'
    export_frame(run, args.stage, args.frame, output)
    print(output)
