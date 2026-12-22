"""Acquire pinned MIT-labelled eye weights and provenance, without training photographs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from beautystudio.model_store import digest
from .periorbital import (CHECKPOINT_BYTES, CHECKPOINT_SHA256, MODEL_REPOSITORY,
                         MODEL_REVISION, SOURCE_REVISION)

CODE_BASE = 'https://raw.githubusercontent.com/aiolab/periorbital-dataset/' + SOURCE_REVISION + '/'
MODEL_BASE = 'https://huggingface.co/' + MODEL_REPOSITORY + '/resolve/' + MODEL_REVISION + '/'
ASSETS = {
    'LICENSE': (CODE_BASE + 'LICENSE', 1097, 'e8eb96a43e2c61bb4fd3a277330fca6b2717de774ed5133687a00833ee1badb6'),
    'README.md': (CODE_BASE + 'README.md', 1962, '0075bdc893d102dcf44db15dc30092338584de962a125a051f1e57d1fc9ccac3'),
    'full_tester.py': (CODE_BASE + 'full_tester.py', 20759, '9e54d15f043598c871b67b4d99f32c63856f58022ae62a0e34781e1050926bba'),
    'full_test_utils.py': (CODE_BASE + 'full_test_utils.py', 4671, '616d74f5ed5ca645f060fdd184998328a7657fc16a1bcaa8e6b8cdd021f9e60e'),
    'hf-readme.md': (MODEL_BASE + 'README.md', 24, 'd8d7a46d41a1a37fe4f0a5f637bf55c649310185329127d8a2204632e480be17'),
    'combine.pth': (MODEL_BASE + 'combine.pth', CHECKPOINT_BYTES, CHECKPOINT_SHA256),
    'periorbital_package-0.1.3-py3-none-any.whl': (
        'https://files.pythonhosted.org/packages/11/42/9ade87f8337967b118955cee88e9e9ce3661078e07c528d2b303657a0ad0/'
        'periorbital_package-0.1.3-py3-none-any.whl', 25009,
        '81c46011948bfb4483e34d72c672bbb9e8756d0a3b480716536f5341835ab5dd'),
}


def acquire(output, verify_existing=False):
    if not verify_existing:
        output.mkdir(parents=True, exist_ok=False)
    records = []
    for name, (url, size, checksum) in ASSETS.items():
        path = output / name
        if not verify_existing:
            temporary = path.with_name(path.name + '.part')
            request = Request(url, headers={'User-Agent': 'BeautyStudioAI-local-research'})
            actual_size, started, actual_hash = 0, time.monotonic(), hashlib.sha256()
            with urlopen(request, timeout=45) as response, temporary.open('xb') as stream:
                while chunk := response.read(256 * 1024):
                    actual_size += len(chunk)
                    if actual_size > size or time.monotonic() - started > 600:
                        raise ValueError('Periorbital acquisition exceeded its bounds.')
                    actual_hash.update(chunk)
                    stream.write(chunk)
            if actual_size != size or actual_hash.hexdigest() != checksum:
                raise ValueError('Publisher file checksum mismatch; partial file retained.')
            temporary.rename(path)
        if path.stat().st_size != size or digest(path) != checksum:
            raise ValueError('Pinned periorbital asset mismatch: ' + name)
        records.append({'filename': name, 'url': url, 'bytes': size, 'sha256': checksum})
    record = {'model_revision': MODEL_REVISION, 'source_revision': SOURCE_REVISION, 'files': records,
              'publisher_weights_license': 'MIT', 'training_photos_downloaded': False,
              'publisher_code_executed': False, 'training_performed': False, 'production_enabled': False,
              'underlying_data': 'CFD and CelebAMask-HQ have separate non-commercial terms; their photos are not acquired.',
              'redistributable_production_bundle': False}
    (output / 'acquisition.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({'verified_assets': len(records), 'training_photos_downloaded': False}))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-existing', action='store_true', help='Verify every pinned file without downloading or replacing it.')
    args = parser.parse_args()
    acquire(args.output, args.verify_existing)
