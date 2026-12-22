"""Bundle the verified optional research model; never include photographs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from beautystudio import __version__
from beautystudio.frequency import FrequencyModel
from beautystudio.model_store import ROOT, digest


def build(directory):
    model = FrequencyModel(directory, 'cpu')
    model.close()
    if (directory / 'LICENSE').read_bytes() != (ROOT / 'licenses/DeepFSPIS-MIT.txt').read_bytes():
        raise ValueError('Missing or altered upstream license.')
    names = ('deepfspis.onnx', 'model-card.json', 'LICENSE', 'README.md',
             'batch_inference.py', 'models-__init__.py')
    for name in names:
        if not (directory / name).is_file():
            raise ValueError('Incomplete model bundle: ' + name)
    archive = ROOT / 'dist' / f'BeautyStudioAI-{__version__}-frequency-research-model.zip'
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name in names:
            bundle.write(directory / name, 'deepfspis-native-v1/onnx/' + name)
        guide = (ROOT / 'docs/FREQUENCY_SEPARATION.md').read_text(encoding='utf-8')
        # This guide is extracted into runs/, one directory beside docs/.
        bundle.writestr('FREQUENCY_SEPARATION.md', guide.replace('(results/', '(../docs/results/'))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for name in names:
            assert hashlib.sha256(bundle.read('deepfspis-native-v1/onnx/' + name)).hexdigest() == digest(directory / name)
    checksum = digest(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{checksum}  {archive.name}\n', encoding='ascii')
    print(json.dumps({'archive': archive.name, 'bytes': archive.stat().st_size, 'sha256': checksum}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    build(parser.parse_args().model_dir)
