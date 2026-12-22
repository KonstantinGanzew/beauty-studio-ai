"""Native-size visual review of sparse draft masks and optional neural predictions."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import digest
from training.partial_skin import load


def review(manifest, output, run=None):
    _, samples = load(manifest, allow_drafts=True)
    report = json.loads((run / 'report.json').read_text(encoding='utf-8')) if run else None
    if report and report['manifest_sha256'] != digest(manifest):
        raise ValueError('Run belongs to another dataset.')
    output.mkdir(parents=True, exist_ok=False)
    blocks, counts = [], []
    for row, rgb, labels in samples:
        overlay = rgb.copy()
        for value, color in ((1, [255, 65, 75]), (0, [0, 240, 220])):
            mask = labels == value
            overlay[mask] = np.rint(.55*rgb[mask]+.45*np.array(color)).astype(np.uint8)
        panels = [('source', rgb), ('draft', overlay)]
        if run:
            for kind in ('baseline', 'selected'):
                path = run / (row['id']+'-'+kind+'.npy')
                if digest(path) != report['files_sha256'][path.name]:
                    raise ValueError('Neural prediction checksum changed.')
                scores = np.load(path, allow_pickle=False)
                visual = rgb.copy()
                predicted = scores >= .5
                visual[predicted] = np.rint(.5*rgb[predicted]+.5*np.array([255, 65, 75])).astype(np.uint8)
                panels.append((kind+' threshold 0.5', visual))
        items = []
        for index, (title, pixels) in enumerate(panels):
            name = row['id']+'-'+str(index)+'.png'
            Image.fromarray(pixels).save(output / name)
            items.append(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{name}"><img width="384" height="384" src="{name}" alt="{html.escape(title)}"></a></figure>')
        blocks.append(f'<section><h2>{row["id"]} · {row["split"]}</h2><div class="panels">'+''.join(items)+'</div></section>')
        counts.append({'id': row['id'], 'split': row['split'], **{str(v): int((labels == v).sum()) for v in (0, 1, 255)}})
    document = '<!doctype html><meta charset="utf-8"><title>Partial skin research</title><style>body{background:#181b22;color:#e8eaf0;font:16px sans-serif;margin:24px}.panels{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0}img{display:block}figcaption{padding:8px}a{color:#8ee8db}</style><h1>Partial skin · assistant drafts</h1><p>Coral: candidate; cyan: retain; unmarked: UNKNOWN. No expert ground truth. Native 384px images. Predictions are not labels. No automatic retouching.</p>'+''.join(blocks)
    (output / 'index.html').write_text(document, encoding='utf-8')
    result = {'manifest_sha256': digest(manifest), 'run_report_sha256': digest(run/'report.json') if run else None,
              'samples': counts, 'expert_verified': False, 'production_enabled': False}
    (output / 'review.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'samples': len(samples), 'output': str(output), 'counts': {str(v): sum(c[str(v)] for c in counts) for v in (0, 1, 255)}}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    review(args.manifest, args.output, args.run)
