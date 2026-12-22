"""Run actual White Teeth inference at source resolution and verify transport invariants."""
import argparse
import json
import shutil
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

from beautystudio.engines import Engines
from beautystudio.imaging import load_rgb
from beautystudio.model_store import digest
from beautystudio.pipeline import RunOptions, run_pipeline
from scripts.validate_photometric_highres import peak_working_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be new or empty.')
    args.output.mkdir(parents=True, exist_ok=True)
    original_hash = digest(args.source)
    shutil.copyfile(args.source, args.output / 'input.png')
    engines = Engines(device=args.device)
    try:
        try:
            report = run_pipeline(args.output, RunOptions(module='white_teeth', feather=1), engines,
                                  Event(), lambda p, s: print(s, flush=True))
        except ValueError as error:
            if not str(error).startswith('Зубы не выделены'):
                raise
            assert not (args.output / 'result.png').exists()
            report = {'no_confident_tooth_mask': True, 'message': str(error), 'no_result_created': True}
        if not report.get('no_confident_tooth_mask'):
            source, source_profile = load_rgb(args.source)
            result, profile = load_rgb(args.output / 'result.png')
            mask = np.array(Image.open(args.output / 'mask.png'))
            protected = np.array(Image.open(args.output / 'protected.png'))
            assert result.dtype == source.dtype and result.shape == source.shape and source_profile == profile
            assert np.array_equal(result[mask == 0], source[mask == 0])
            assert np.array_equal(result[protected > 0], source[protected > 0])
            report['profile_preserved'] = True
            report['changed_pixels'] = int(np.count_nonzero(np.any(result != source, axis=-1)))
        assert digest(args.source) == original_hash == digest(args.output / 'input.png')
        report.update(source_sha256=original_hash, original_unchanged=True, peak_working_set_bytes=peak_working_set(),
                      limitation='Technical transport/inference validation, no whitening reference or expert quality rating.')
        (args.output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({key: value for key, value in report.items() if key not in ('face_analysis', 'teeth_analysis')}, ensure_ascii=False))
    finally:
        engines.close()


if __name__ == '__main__':
    main()
