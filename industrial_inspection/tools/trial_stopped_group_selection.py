"""Run selected videos with independent stopped-group selection enabled."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from industrial_inspection.tools import predict_slot_groups as predict


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',nargs='+',type=Path)
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--roi-file',type=Path,default=predict.base.DEFAULT_SLOT_ROI_FILE)
    args=parser.parse_args(argv)
    for source in args.sources:
        if not source.is_file():parser.error(f'Video does not exist: {source}')
    output=args.output_root or predict.OUTPUT_ROOT/('stopped_selection_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True,exist_ok=True)
    code_root=Path(__file__).parent
    files=('roi_group_sequence.py','slot_group_tracker.py','slot_stopped_group_selection.py',
           'slot_process_config.py','predict_slot_groups.py','slot_two_point_contact.py')
    def hashes():return {name:hashlib.sha256((code_root/name).read_bytes()).hexdigest() for name in files}
    manifest=dict(sources=[str(p) for p in args.sources],roi_file=str(args.roi_file),
        runtime_overrides={'STOPPED_GROUP_SELECTION_ENABLED':True},code_hashes_before=hashes())
    (output/'verification_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    predict.STOPPED_GROUP_SELECTION_ENABLED=True
    predict.REGRESSION_TEST_VIDEOS=tuple((p.stem,p,args.roi_file) for p in args.sources)
    predict.REGRESSION_OUTPUT_ROOT=output
    result=predict.run_regression_suite()
    manifest.update(code_hashes_after=hashes(),report_path=str(result['report_path']))
    manifest['code_changed_during_run']=manifest['code_hashes_before']!=manifest['code_hashes_after']
    (output/'verification_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':main()
