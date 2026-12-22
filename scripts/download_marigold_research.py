"""Acquire pinned public fp16 weights for a separate, local research evaluation."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

CATALOG = ROOT / 'data/examples/marigold-iid-assets-v1.json'
CATALOG_SHA = '43397f8bdaff725b9a7d6d52ecc6ce11d5120570b3f3a5e8183e8b2056139823'


def download():
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError('The pinned model asset catalog changed.')
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    root = (ROOT / '.artifacts/marigold-audit-v1/model').resolve()
    for row in catalog['assets']:
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Asset path escapes the model directory.')
        if path.exists():
            if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
                raise ValueError('Existing asset differs: ' + row['path'])
            continue
        if row['kind'] != 'weights':
            raise ValueError('Run metadata acquisition first.')
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.part')
        print(json.dumps({'downloading': row['path'], 'bytes': row['bytes']}), flush=True)
        try:
            request = Request(row['url'], headers={'User-Agent': 'BeautyStudioAI-local-research'})
            with urlopen(request, timeout=60) as response, partial.open('xb') as stream:
                received = 0
                while chunk := response.read(4 * 1024 * 1024):
                    received += len(chunk)
                    if received > row['bytes']:
                        raise ValueError('Asset exceeds its pinned size.')
                    stream.write(chunk)
        except HTTPError as error:
            raise RuntimeError(f"Asset {row['path']}: HTTP {error.code}") from None
        except URLError:
            raise RuntimeError(f"Asset {row['path']}: network failure") from None
        if partial.stat().st_size != row['bytes'] or digest(partial) != row['sha256']:
            raise ValueError('Downloaded asset failed verification: ' + row['path'])
        partial.rename(path)
        print(json.dumps({'verified': row['path'], 'sha256': row['sha256']}), flush=True)


if __name__ == '__main__':
    download()
