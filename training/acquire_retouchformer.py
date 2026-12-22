"""Obtain pinned reference assets for a separate local audit, without photographs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest
from training.retouchformer_reference import CATALOG, verify_assets


def acquire(output, verify_existing=False, catalog_path=CATALOG):
    output = output.resolve()
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    for row in catalog['assets']:
        path = (output / row['path']).resolve()
        if not path.is_relative_to(output) or not row['url'].startswith('https://'):
            raise ValueError('Invalid reference asset location.')
        if not path.exists():
            if verify_existing:
                raise ValueError('Missing reference asset: ' + row['path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name+'.part')
            if not partial.resolve().is_relative_to(output):
                raise ValueError('Partial download escapes the reference directory.')
            checksum, size = hashlib.sha256(), 0
            request = Request(row['url'], headers={'User-Agent': 'BeautyStudioAI local reference audit'})
            with urlopen(request, timeout=60) as response, partial.open('wb') as stream:
                while block := response.read(1024*1024):
                    size += len(block)
                    if size > row['bytes']:
                        raise ValueError('Reference asset exceeds its pinned size.')
                    checksum.update(block)
                    stream.write(block)
            if size != row['bytes'] or checksum.hexdigest() != row['sha256']:
                raise ValueError('Downloaded reference differs from pinned metadata.')
            partial.replace(path)
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Existing reference differs; refusing overwrite: ' + row['path'])
    verify_assets(output, catalog_path)
    report = {'assets_verified': len(catalog['assets']), 'catalog_sha256': digest(catalog_path),
              'photographs_downloaded': False, 'reference_code_redistributed': False,
              'production_enabled': False}
    (output / 'retouchformer-assets-verified.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/retouchformer-reference-v1')
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    acquire(args.output, args.verify_existing)
