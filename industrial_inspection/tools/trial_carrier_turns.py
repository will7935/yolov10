"""Opt-in acceptance runner; never changes the production configuration file."""
from pathlib import Path
import argparse
import sys
from datetime import datetime

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    parser=argparse.ArgumentParser(description='定向试验独立转位路径；生产默认开关保持不变。')
    parser.add_argument('sources',type=Path,nargs='+',help='一个或多个原始视频路径')
    parser.add_argument('--roi-file',type=Path)
    parser.add_argument('--output-root',type=Path)
    args=parser.parse_args()
    from industrial_inspection.tools import predict_slot_groups as prediction
    prediction.INDEPENDENT_TURN_ENABLED=True
    roi=args.roi_file or prediction.base.DEFAULT_SLOT_ROI_FILE
    prediction.REGRESSION_TEST_VIDEOS=tuple((f'{i+1}_{p.stem}',p,roi)
                                          for i,p in enumerate(args.sources))
    prediction.REGRESSION_OUTPUT_ROOT=(args.output_root or
        prediction.ROOT/'runs'/'carrier_turn_trials'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    prediction.run_regression_suite()


if __name__=='__main__':main()
