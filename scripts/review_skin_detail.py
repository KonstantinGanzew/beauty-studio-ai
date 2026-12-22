"""Build an attributed offline comparison of facial-skin masks and provided annotations."""
import argparse
import html
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT


def build(directory):
    report = json.loads((directory / 'report.json').read_text())
    if report.get('mediapipe_region') != 'face':
        raise ValueError('Only a face-to-face comparison is valid for this reference.')
    for language in ('en', 'ru'):
        shutil.copyfile(ROOT / f'licenses/EasyPortrait-{language}.pdf', directory / f'EasyPortrait-{language}.pdf')
    (directory / 'ATTRIBUTION.json').write_text(json.dumps(report['dataset_attribution'], indent=2))
    summary, cards = [], []
    names = {'mediapipe': 'Обычная маска лица', 'full_frame': 'Детальная маска лица'}
    for key, name in names.items():
        metrics = report['summary'][key]
        summary.append(f"<tr><th>{name}</th><td>{metrics['precision']:.2%}</td><td>{metrics['recall']:.2%}</td><td>{metrics['iou']:.2%}</td><td>{metrics['boundary_f1']:.2%}</td></tr>")
    for index, row in enumerate(report['per_image']):
        asset = row['assets']
        if Path(asset).name != asset:
            raise ValueError('Unsafe asset path.')
        folder = directory / asset
        source = np.array(Image.open(folder / 'source-preview.png'))
        size = source.shape[1::-1]
        reference = np.array(Image.open(folder / 'reference.png').resize(size, Image.Resampling.NEAREST)) > 0
        images = [f'<figure><img loading="lazy" src="{asset}/source-preview.png" alt="Исходный снимок"><figcaption>Исходник</figcaption></figure>']
        for key, name in names.items():
            predicted = np.array(Image.open(folder / f'{key}.png').resize(size, Image.Resampling.NEAREST)) > 0
            overlay = source.copy()
            overlay[reference & predicted] = [40, 220, 100]
            overlay[predicted & ~reference] = [255, 70, 70]
            overlay[reference & ~predicted] = [80, 140, 255]
            Image.fromarray(overlay).save(folder / f'{key}-overlay.png')
            images.append(f'<figure><img loading="lazy" src="{asset}/{key}-overlay.png" alt="{name}: ошибки маски"><figcaption>{name} · IoU {row["methods"][key]["iou"]:.2%} · <a href="{asset}/{key}.png">маска</a></figcaption></figure>')
        delta = row['methods']['full_frame']['iou'] - row['methods']['mediapipe']['iou']
        cards.append(f'<article data-worse="{str(delta < 0).lower()}"><h2>{index + 1}. {html.escape(row["id"])}</h2><p>Разница IoU {delta * 100:+.2f} п.п. · <a href="{asset}/reference.png">разметка</a></p><div class="images">{"".join(images)}</div></article>')
    page = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Проверка маски лица</title>
<style>body{{font:16px/1.5 system-ui;background:#17191e;color:#eee;max-width:1450px;margin:24px auto;padding:0 20px}}a{{color:#a1dbff}}table{{border-collapse:collapse}}td,th{{padding:8px;border:1px solid #555}}article{{border-top:1px solid #555;margin-top:24px}}h2{{font-size:17px;overflow-wrap:anywhere}}.images{{display:flex;gap:12px}}figure{{flex:1;min-width:0;margin:0}}img{{width:100%;height:auto}}figcaption{{font-size:14px}}button{{padding:10px;margin:8px;cursor:pointer}}[hidden]{{display:none}}@media(max-width:700px){{.images{{display:block}}}}</style>
<h1>Кожа лица · {html.escape(report['split'])} · {report['samples']} снимков</h1>
<p>Сравнивается только лицо: разметка EasyPortrait не включает кожу шеи, рук и тела. Порог 0.55, защита глаз/губ/бровей с запасом 1.5% ширины лица; дополнительное SAM2 и смягчение края выключены. F1 границ: допуск 2 px после уменьшения длинной стороны до 1024 px.</p>
<table><tr><th>Режим</th><th>Precision</th><th>Recall</th><th>IoU</th><th>F1 границ</th></tr>{''.join(summary)}</table>
<p>Зелёный: совпадение · красный: лишнее · синий: пропуск. Это проверка сегментации по предоставленной разметке; профессиональное качество ретуши и маски тела не оценивается. Улучшение средних метрик не означает улучшения каждого кадра.</p>
<p>EasyPortrait: Alexander Kapitanov, Karina Kvanchiani и участники. <a href="https://github.com/hukenovs/easyportrait">Источник</a> · <a href="EasyPortrait-en.pdf">Полные условия</a> · <a href="report.json">Метрики JSON</a>. Наложения созданы BEAUTY STUDIO AI; распространяйте производные изображения с авторством и на условиях EasyPortrait.</p>
<nav><button data-filter="all">Все кадры</button><button data-filter="worse">Кадры с ухудшением IoU</button></nav>{''.join(cards)}
<script>document.querySelectorAll('button').forEach(function(b){{b.onclick=function(){{document.querySelectorAll('article').forEach(function(a){{a.hidden=b.dataset.filter==='worse'&&a.dataset.worse!=='true';}});}};}});</script></html>'''
    (directory / 'index.html').write_text(page, encoding='utf-8')
    print(f'Created {directory / "index.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    build(parser.parse_args().directory)
