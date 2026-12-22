"""Create a local, attributed HTML viewer for an existing tooth-mask evaluation."""
import argparse
import html
import json
import shutil
from pathlib import Path

from beautystudio.model_store import ROOT


def build(directory):
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    for language in ('en', 'ru'):
        shutil.copyfile(ROOT / f'licenses/EasyPortrait-{language}.pdf', directory / f'EasyPortrait-{language}.pdf')
    (directory / 'ATTRIBUTION.json').write_text(json.dumps(report['dataset_attribution'], indent=2), encoding='utf-8')
    threshold = report['display_threshold']
    summary = next(row for row in report['summary'] if row['threshold'] == threshold)
    cards = []
    for index, row in enumerate(report['per_image']):
        asset = row['assets']
        if Path(asset).name != asset:
            raise ValueError('Unsafe asset directory.')
        scores = row['thresholds'][str(threshold)]
        cards.append(f'''<article data-kind="{html.escape(row['kind'])}"><h2>{index + 1}. {html.escape(row['id'])}</h2>
<p>{html.escape(row['kind'])} · TP {scores['tp']} · FP {scores['fp']} · FN {scores['fn']}</p>
<div class="images"><figure><img loading="lazy" src="{asset}/source-preview.png" alt="Исходный снимок"><figcaption>Исходник</figcaption></figure>
<figure><img loading="lazy" src="{asset}/overlay.png" alt="Совпадения и ошибки маски"><figcaption>Зелёный: совпадение · красный: лишнее · синий: пропуск</figcaption></figure></div>
<p><a href="{asset}/predicted.png">Маска модели</a> · <a href="{asset}/reference.png">Маска разметки</a> · <a href="{asset}/protected.png">Защита</a></p></article>''')
    page = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>White Teeth — проверка масок</title><style>body{{font:16px/1.5 system-ui;background:#17191e;color:#eee;margin:24px auto;max-width:1180px;padding:0 20px}}a{{color:#a1dbff}}h1{{font-size:30px}}h2{{font-size:18px;overflow-wrap:anywhere}}article{{border-top:1px solid #525866;margin-top:30px}}.images{{display:flex;gap:12px}}figure{{margin:0;flex:1;min-width:0}}img{{width:100%;height:auto}}figcaption{{font-size:14px}}button{{padding:10px;margin:6px;border:1px solid #aaa;border-radius:4px;cursor:pointer}}[hidden]{{display:none}}@media(max-width:600px){{.images{{display:block}}}}</style>
<h1>White Teeth · {html.escape(report['split'])} · {report['samples']} снимков</h1>
<p>Порог {threshold:.2f}; эрозия {report['erosion']} пикселя при анализе 1024×1024; контекст лица.
Precision {summary['micro_precision']:.2%}, recall {summary['micro_recall']:.2%}, IoU {summary['micro_iou']:.2%}.
Это метрики сегментации по предоставленной разметке, а не оценка естественности отбеливания.</p>
<p>Сбалансированная малая выборка с разными людьми, половина кадров без зубов. Не представляет частоту случаев в работе ретушёра.
Границы разметки бывают неточными. Синие области показывают неполное покрытие; отдельные зубы могут быть пропущены целиком.</p>
<p>Фотографии и разметка: EasyPortrait, Alexander Kapitanov, Karina Kvanchiani и участники проекта.
<a href="https://github.com/hukenovs/easyportrait">Официальный источник</a> ·
<a href="EasyPortrait-en.pdf">Полные условия</a> · <a href="report.json">Метрики JSON</a>.
Наложения созданы BEAUTY STUDIO AI; распространяйте производные изображения с атрибуцией на условиях EasyPortrait.
Этот набор не включён в архив исходников.</p>
<nav aria-label="Фильтр примеров"><button data-filter="all">Все</button><button data-filter="positive">С зубами</button><button data-filter="negative">Без зубов</button></nav>
{''.join(cards)}<script>document.querySelectorAll('button[data-filter]').forEach(function(b){{b.onclick=function(){{document.querySelectorAll('article').forEach(function(a){{a.hidden=b.dataset.filter!=='all'&&a.dataset.kind!==b.dataset.filter;}});}};}});</script></html>'''
    output = directory / 'index.html'
    output.write_text(page, encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(build(parser.parse_args().directory))
