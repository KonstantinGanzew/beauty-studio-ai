"""Copy a paired dataset to faster local storage with byte-for-byte verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from beautystudio.model_store import digest
from training.data import local_path


def stage(manifest, output, reserve_bytes=4*1024**3):
    manifest = manifest.resolve()
    source = manifest.parent
    output = output.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Source and cache directories must be separate.')
    data = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if data.get('format_version') != 1 or not isinstance(data.get('samples'), list) or not data['samples']:
        raise ValueError('Expected a nonempty paired dataset manifest.')
    files = {manifest.name}
    for row in data['samples']:
        for key in ('image', 'target', 'editable_mask', 'protected_mask'):
            path = local_path(source, row[key])
            relative = path.relative_to(source).as_posix()
            # Preserve the manifest's paths, including assets shared by variants.
            if Path(row[key]).as_posix() != relative:
                raise ValueError('Cache inputs must use canonical relative paths.')
            files.add(relative)
    for entry in data.get('dataset', {}).get('license_files', []):
        path = local_path(source, entry['path'])
        if digest(path) != entry['sha256']:
            raise ValueError('Dataset license checksum mismatch.')
        files.add(path.relative_to(source).as_posix())
    for name in ('ATTRIBUTION.json', 'audit.json'):
        if (source / name).is_file():
            files.add(name)
    total = sum((source / name).stat().st_size for name in files)
    output.mkdir(parents=True, exist_ok=True)
    manifest_hash = digest(manifest)
    plan_path = output / 'cache-plan.json'
    plan = {'protocol': 'paired-storage-cache-v1', 'source_manifest_sha256': manifest_hash,
            'manifest_filename': manifest.name, 'files': sorted(files), 'source_bytes': total}
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing cache belongs to a different source dataset.')
    elif any(output.iterdir()):
        raise ValueError('New cache directory must be empty.')
    else:
        plan_path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    remaining = sum((source / name).stat().st_size for name in files if not (output / name).exists())
    if shutil.disk_usage(output).free < remaining + reserve_bytes:
        raise ValueError('Insufficient free cache storage after the requested reserve.')
    started, records = time.perf_counter(), []
    for index, name in enumerate(sorted(files)):
        original, destination = source / name, output / name
        if not destination.resolve().is_relative_to(output):
            raise ValueError('Cache destination escapes its root.')
        stat_before = original.stat()
        if destination.exists():
            checksum = digest(original)
            if digest(destination) != checksum:
                raise ValueError('Existing cache file differs; refusing overwrite: ' + name)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.part')
            checksum_state = hashlib.sha256()
            with original.open('rb') as src, temporary.open('wb') as dst:
                for block in iter(lambda: src.read(1024*1024), b''):
                    checksum_state.update(block)
                    dst.write(block)
            checksum = checksum_state.hexdigest()
            if digest(temporary) != checksum:
                raise ValueError('Copied cache bytes differ from source.')
            os.replace(temporary, destination)
        stat_after = original.stat()
        if (stat_before.st_size, stat_before.st_mtime_ns) != (stat_after.st_size, stat_after.st_mtime_ns):
            raise ValueError('Source file changed while staging.')
        records.append({'path': name, 'bytes': stat_before.st_size, 'sha256': checksum})
        if (index + 1) % 500 == 0:
            print(json.dumps({'verified_files': index + 1, 'total_files': len(files)}), flush=True)
    if digest(output / manifest.name) != manifest_hash or digest(manifest) != manifest_hash:
        raise ValueError('Manifest changed while staging.')
    result = {**plan, 'complete': True, 'records': records, 'seconds': time.perf_counter()-started,
              'source_modified': False, 'test_inference_performed': False,
              'purpose': 'Storage optimization only; copies preserve all train/validation/test splits.'}
    (output / 'cache-index.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'cache_manifest': str(output / manifest.name), 'files': len(files),
                      'bytes': total, 'seconds': result['seconds'], 'complete': True}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stage(args.manifest, args.output)
