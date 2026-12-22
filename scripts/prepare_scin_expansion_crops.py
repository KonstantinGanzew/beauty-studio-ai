"""Expand native SCIN training crops while preserving the original nine files exactly."""
import json
import shutil

from PIL import Image, ImageDraw

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import ROOT, digest
from training.partial_skin import validate_groups


def prepare():
    plan_path = ROOT/'data/examples/scin-expansion-crops-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    selection_path, previous_path = ROOT/plan['selection_plan'], ROOT/plan['previous_manifest']
    if digest(selection_path) != plan['selection_sha256'] or digest(previous_path) != plan['previous_manifest_sha256']:
        raise ValueError('Frozen expansion sources changed.')
    sources = {r['id']: r for r in json.loads(selection_path.read_text(encoding='utf-8'))['samples']}
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    if any(row['split'] != 'train' for row in sources.values()):
        raise ValueError('Expansion must only read preassigned training cases.')
    output = ROOT/'data/local/scin-partial-skin-v2'
    review = ROOT/'.artifacts/scin-expansion-native-review-v1'
    if output.exists() or review.exists():
        raise ValueError('Refusing to overwrite expansion sources.')
    (output/'images').mkdir(parents=True)
    review.mkdir(parents=True)
    rows = list(previous['samples'])
    for row in rows:
        path = previous_path.parent/row['image']
        if digest(path) != row['image_sha256']:
            raise ValueError('Previous native crop changed.')
        shutil.copyfile(path, output/row['image'])
    for crop in plan['crops']:
        row = sources[crop['source_id']]
        path = ROOT/row['image']
        if digest(path) != row['image_sha256']:
            raise ValueError('Training source changed.')
        pixels, profile = load_rgb(path)
        x, y = crop['origin_xy']
        size = plan['size']
        if not (0 <= x <= pixels.shape[1]-size and 0 <= y <= pixels.shape[0]-size):
            raise ValueError('Crop must fit natively without padding.')
        values = pixels[y:y+size, x:x+size]
        target = output/'images'/(crop['id']+'.png')
        save_rgb(target, values, profile)
        grid = Image.new('RGB', (416, 416), '#181a20')
        grid.paste(Image.fromarray(values), (32, 32))
        draw = ImageDraw.Draw(grid)
        for coordinate in range(0, 384, 32):
            draw.text((coordinate+33, 6), str(coordinate), fill='white')
            draw.text((1, coordinate+32), str(coordinate), fill='white')
            draw.line((32+coordinate, 32, 32+coordinate, 415), fill=(120, 140, 150))
            draw.line((32, 32+coordinate, 415, 32+coordinate), fill=(120, 140, 150))
        grid.save(review/(crop['id']+'-grid.png'))
        rows.append({**crop, 'case_id': row['case_id'], 'split': 'train', 'source_image': row['image'],
                     'source_image_sha256': row['image_sha256'], 'image': target.relative_to(output).as_posix(),
                     'image_sha256': digest(target), 'size': size, 'resized': False})
    validate_groups(rows)
    license_path = previous_path.parent/previous['license_file']
    if digest(license_path) != previous['license_sha256']:
        raise ValueError('SCIN license changed.')
    shutil.copyfile(license_path, output/'SCIN.txt')
    manifest = {**previous, 'samples': rows, 'previous_manifest_sha256': digest(previous_path),
                'expansion_selection_sha256': digest(selection_path), 'expansion_crop_plan_sha256': digest(plan_path),
                'previous_crops_unchanged': True, 'test_pixels_read_in_this_expansion': False}
    destination = output/'manifest.json'
    destination.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'crops': len(rows), 'manifest_sha256': digest(destination)}))


if __name__ == '__main__':
    prepare()
