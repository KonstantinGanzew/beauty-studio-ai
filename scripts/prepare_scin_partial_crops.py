"""Prepare native SCIN annotation crops with source/case lineage and no test access."""
import json
import shutil

from PIL import Image, ImageDraw

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import ROOT, digest


def prepare():
    plan_path = ROOT / 'data/examples/scin-partial-crops-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    selection_path = ROOT / plan['selection_plan']
    if digest(selection_path) != plan['selection_plan_sha256']:
        raise ValueError('SCIN selection changed.')
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    sources = {row['id']: row for row in selection['samples']}
    output = ROOT / 'data/local/scin-partial-skin-v1'
    review = ROOT / '.artifacts/scin-partial-native-review-v1'
    if output.exists() or review.exists():
        raise ValueError('Use the existing crops; do not overwrite source lineage.')
    (output / 'images').mkdir(parents=True)
    review.mkdir()
    rows = []
    for crop in plan['crops']:
        row = sources[crop['source_id']]
        if row['split'] not in ('train', 'validation') or row['id'] in selection['reserved_test_cases_not_loaded']:
            raise ValueError('Reserved test access is forbidden.')
        path = ROOT / row['image']
        if digest(path) != row['image_sha256']:
            raise ValueError('Source image changed.')
        pixels, profile = load_rgb(path)
        left, top = crop['origin_xy']
        size = plan['size']
        if not (0 <= left <= pixels.shape[1]-size and 0 <= top <= pixels.shape[0]-size):
            raise ValueError('Native annotation crop must fit without resizing or padding.')
        values = pixels[top:top+size, left:left+size]
        destination = output / 'images' / (crop['id']+'.png')
        save_rgb(destination, values, profile)
        grid = Image.new('RGB', (416, 416), '#181a20')
        grid.paste(Image.fromarray(values), (32, 32))
        draw = ImageDraw.Draw(grid)
        for coordinate in range(0, 384, 32):
            draw.text((coordinate+33, 6), str(coordinate), fill='white')
            draw.text((1, coordinate+32), str(coordinate), fill='white')
            draw.line((32+coordinate, 32, 32+coordinate, 415), fill=(120, 140, 150), width=1)
            draw.line((32, 32+coordinate, 415, 32+coordinate), fill=(120, 140, 150), width=1)
        grid.save(review / (crop['id']+'-grid.png'))
        rows.append({**crop, 'case_id': row['case_id'], 'split': row['split'],
                     'source_image': row['image'], 'source_image_sha256': row['image_sha256'],
                     'image': destination.relative_to(output).as_posix(), 'image_sha256': digest(destination),
                     'size': size, 'resized': False})
    shutil.copyfile(ROOT / selection['license_file'], output / 'SCIN.txt')
    manifest = {'format_version': 1, 'kind': 'partial-skin-source-pilot',
                'dataset': selection['dataset'], 'license_file': 'SCIN.txt',
                'license_sha256': digest(output / 'SCIN.txt'), 'samples': rows,
                'selection_sha256': digest(selection_path), 'crop_plan_sha256': digest(plan_path),
                'expert_verified': False, 'test_pixels_read': False, 'production_enabled': False}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'manifest': str(output / 'manifest.json'), 'sha256': digest(output / 'manifest.json'),
                      'crops': len(rows), 'test_pixels_read': False}))


if __name__ == '__main__':
    prepare()
