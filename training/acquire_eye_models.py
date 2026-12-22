"""Download pinned public eye-network workspaces for local research conversion only."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

REPOSITORY = 'gnousias/blink_detection_and_classification'
REVISION = '8492c38175324258260a03d228e9d17cf1b70c73'
ASSETS = {
    'LICENSE': (1065, 'a55d43eadae851fcde8171695a4a046877f41e822d213e4dab7c6a57014f6970'),
    'README.md': (2818, 'f9a38a71a3a19ffc92206329701d62d78f3312a1bc1d52a6799c39234054ccb6'),
    'code/main.m': (1169, '6bd28bf21891a1f70c86d0eba22b0d19ac0e954a9f343123c37a148eae07a557'),
    'code/predictImg.m': (751, '2441992bf1f37d18738f864f164b5ae034d348752b5d53e9180ce8a43720bbfd'),
    'code/eyelid_deeplabv3+.mat': (19786941, '79e7b210679ddf7fc8809079ecb28969bdf679fd6fe6c60e6ea5059fd0ddce19'),
    'code/iris_deeplabv3+.mat': (19480635, '2ac14fd4a503df0f72cc1f6ed0309cbb6b5de52c3b15b7a6f6b8e777fc6f6e38'),
}


def acquire(output):
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for name, (expected_size, expected_hash) in ASSETS.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.part')
        request = Request(f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{quote(name)}',
                          headers={'User-Agent': 'BeautyStudioAI-local-research'})
        checksum, size, started = hashlib.sha256(), 0, time.monotonic()
        with urlopen(request, timeout=45) as response, temporary.open('xb') as stream:
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > expected_size or time.monotonic() - started > 300:
                    raise ValueError('Eye model download exceeded its size or time bound.')
                checksum.update(chunk)
                stream.write(chunk)
        if size != expected_size or checksum.hexdigest() != expected_hash:
            raise ValueError('Published eye model checksum mismatch; partial file retained for inspection.')
        temporary.rename(path)
        records.append({'path': name, 'bytes': size, 'sha256': expected_hash})
        print(json.dumps({'verified': name, 'bytes': size}), flush=True)
    metadata = {'repository': 'https://github.com/' + REPOSITORY, 'revision': REVISION, 'files': records,
                'scope': 'Local research conversion; no source code is executed by acquisition.',
                'mat_workspaces_contain_embedded_example_and_path_data': True,
                'only_network_properties_are_exported': True,
                'production_enabled': False, 'redistributable_production_bundle': False}
    (output / 'acquisition.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    acquire(args.output)
