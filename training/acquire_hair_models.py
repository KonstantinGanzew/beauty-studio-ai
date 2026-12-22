"""Acquire pinned Apache-2.0 portrait matting/hair models; no photographs."""
import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

CATALOG = ROOT / 'data/examples/hair-model-assets-v1.json'


def acquire(output, verify_existing=False, catalog_path=CATALOG):
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    for row in catalog['assets']:
        if Path(row['filename']).name != row['filename'] or not row['url'].startswith('https://'):
            raise ValueError('Invalid pinned asset location.')
        path = output / row['filename']
        if not path.exists():
            if verify_existing:
                raise ValueError('Missing research asset: ' + row['filename'])
            request = Request(row['url'], headers={'User-Agent': 'BeautyStudioAI local model acquisition'})
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=45) as response:
                        payload = response.read(row['bytes'] + 1)
                    break
                except HTTPError as error:
                    if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                        raise
                    delay = error.headers.get('Retry-After', str(2 ** attempt))
                    error.close()
                    if not delay.isdigit() or int(delay) > 30:
                        raise RuntimeError('Retry later according to server Retry-After.') from None
                    time.sleep(max(1, int(delay)))
            import hashlib
            if len(payload) != row['bytes'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError('Downloaded asset differs from the pinned source.')
            with path.open('xb') as stream:
                stream.write(payload)
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Research asset checksum mismatch: ' + row['filename'])
    report = {'assets_verified': len(catalog['assets']), 'catalog_sha256': digest(catalog_path),
              'photographs_downloaded': False, 'photographs_uploaded': False, 'production_enabled': False}
    (output / 'acquisition.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/hair-models-v1')
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    acquire(args.output, args.verify_existing)
