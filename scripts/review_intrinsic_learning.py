"""Build a complete, local validation gallery after checkpoint and metric verification."""
import html
import json
import re
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.intrinsic_features import LIMIT

STYLE = ('body{background:#17191d;color:#eee;font:16px sans-serif;margin:28px;max-width:1800px}'
         'a{color:#8ed8eb}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #444;text-align:left}'
         '.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}'
         'figure{margin:0}figure img{width:100%;height:auto}figcaption{text-align:center}'
         '.portrait{width:96px;vertical-align:middle}details{margin:12px 0 32px}.note{color:#c8cbd0;line-height:1.5}')


def page(title, body):
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>'+html.escape(title)+'</title><style>'+STYLE+'</style><h1>'+html.escape(title)+'</h1>'+body+'</html>')


def figure(filename, label, link=None):
    return ('<figure><a href="'+html.escape(link or filename, quote=True)+'"><img src="'
            +html.escape(filename, quote=True)+'" alt="'+html.escape(label, quote=True)+'"></a><figcaption>'
            +html.escape(label)+'</figcaption></figure>')


def build():
    plan_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    run = ROOT/'runs/intrinsic-field-learning-v1'
    report_path = run/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    verification_path = ROOT/'.artifacts/intrinsic-field-verification-v1/report.json'
    verification = json.loads(verification_path.read_text(encoding='utf-8'))
    if (not report['completed'] or report['plan_sha256'] != digest(plan_path)
            or verification['training_report_sha256'] != digest(report_path)
            or len(verification['comparisons']) != 2
            or not all(item['metrics_recomputed_exactly'] for item in verification['comparisons'])):
        raise ValueError('Completed and independently verified training results are required.')
    rows = [row for row in plan['samples'] if row['split'] == 'validation']
    groups = {}
    for row in rows:
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+', row[key]) for key in ('id', 'subject_id')):
            raise ValueError('Unsafe gallery identifier.')
        groups.setdefault(row['subject_id'], []).append(row)
    if len(rows) != 128 or len(groups) != 32:
        raise ValueError('The complete frozen validation cohort is required.')
    variants = {item['variant']: item for item in report['variants']}
    if set(variants) != {'rgb-control', 'rgb-intrinsic'}:
        raise ValueError('Both predefined ablations are required.')
    fields, metrics = {}, {}
    for name, item in variants.items():
        path = run/name/'validation-fields.npy'
        if digest(path) != item['validation_fields_sha256']:
            raise ValueError('Saved validation fields changed.')
        array = np.load(path, allow_pickle=False)
        if array.shape != (128, 1, 96, 96) or not np.isfinite(array).all() or np.abs(array).max() > LIMIT+1e-6:
            raise ValueError('Invalid saved exposure fields.')
        fields[name] = {row['id']: value for row, value in zip(rows, array, strict=True)}
        metrics[name] = {row['id']: row for row in item['metrics']['rows']}
    manifest = ROOT/plan['manifest']
    if digest(manifest) != plan['manifest_sha256']:
        raise ValueError('Source manifest changed.')
    output = ROOT/'.artifacts/intrinsic-learning-review-v1'
    output.mkdir(exist_ok=False)
    (output/'licenses').mkdir()
    for item in plan['dataset']['license_files']:
        source = local_path(manifest.parent, item['path'])
        if digest(source) != item['sha256']:
            raise ValueError('Source license changed.')
        shutil.copyfile(source, output/'licenses'/source.name)
    (output/'dataset-provenance.json').write_text(json.dumps(plan['dataset'], indent=2), encoding='utf-8')
    attribution = ('<p class="note">Данные: EasyPortrait — Alexander Kapitanov, Karina Kvanchiani и участники проекта. '
                   'Кропы и искусственные изменения для локального исследования. Собственная лицензия EasyPortrait; '
                   'это не экспертные эталоны Beauty/Fashion.</p>')
    summary = ['<p class="note">Все 32 validation-участника, по четыре входа. Люди не пересекаются с train, '
               'но эта validation-выборка уже использовалась в прежних исследованиях. Test не открыт. '
               'Цель — исходная фотография до искусственного изменения, не профессиональная ретушь. '
               'Размер анализа 384×384; сохранение пор на полном разрешении здесь не подтверждается.</p>']
    summary.append('<table><tr><th>Вариант</th><th>Улучшение коррекций</th><th>Изменение исходных контролей, RGB8</th><th>Все критерии</th></tr>')
    for name, item in variants.items():
        value = item['metrics']
        summary.append(f'<tr><td>{html.escape(name)}</td><td>{100*value["correction_error_improvement"]:.2f}%</td>'
                       f'<td>{value["identity_mean_change_rgb8"]:.4f}; худшее {value["identity_worst_mean_change_rgb8"]:.4f}</td>'
                       f'<td>{"Пройдены" if value["passed"] else "Не пройдены"}</td></tr>')
    summary.append('</table><h2>Все участники</h2><table><tr><th>Вход</th><th>Участник</th><th>Четыре сравнения</th></tr>')
    pages = []
    for subject in sorted(groups):
        cases = groups[subject]
        if len(cases) != 4 or sum(row['pair_kind'] == 'identity' for row in cases) != 1:
            raise ValueError('Unexpected validation subject membership.')
        destination = output/subject
        destination.mkdir()
        body = ['<p><a href="../index.html">Все участники</a></p>', attribution]
        for row in cases:
            case = destination/row['id']
            case.mkdir()
            for key, name in (('image', 'input.png'), ('target', 'target.png'),
                              ('editable_mask', 'mask.png'), ('protected_mask', 'protected.png')):
                source = local_path(manifest.parent, row[key])
                if digest(source) != row['files_sha256'][key]:
                    raise ValueError('Frozen validation source changed.')
                shutil.copyfile(source, case/name)
            for name in variants:
                source = run/name/'validation'/(row['id']+'.png')
                if digest(source) != metrics[name][row['id']]['result_sha256']:
                    raise ValueError('Saved validation rendering changed.')
                shutil.copyfile(source, case/(name+'.png'))
                field = fields[name][row['id']]
                np.save(case/(name+'-field.npy'), field, allow_pickle=False)
                ev = np.clip(field[0]/LIMIT, -1, 1)
                colour = np.full((*ev.shape, 3), 127., np.float32)
                colour[..., 0] += 128*ev
                colour[..., 2] -= 128*ev
                Image.fromarray(np.round(np.clip(colour, 0, 255)).astype(np.uint8)).save(case/(name+'-field.png'))
            name = html.escape(row['id'])
            body.append('<h2>'+name+' · '+html.escape(row['pair_kind'])+'</h2><div class="row">')
            for filename, label in (('input.png', 'Вход'), ('rgb-control.png', 'RGB-контроль'),
                                    ('rgb-intrinsic.png', 'RGB + Marigold'), ('target.png', 'Цель обратимости')):
                body.append(figure(row['id']+'/'+filename, label))
            body.append('</div><p>')
            for variant in variants:
                values = metrics[variant][row['id']]
                body.append(f'{html.escape(variant)}: ошибка {values["before_mae_rgb8"]:.4f} → {values["after_mae_rgb8"]:.4f}; '
                            f'изменение входа {values["mean_change_rgb8"]:.4f} RGB8. ')
            body.append('</p><details><summary>Маски и поля экспозиции</summary><p>Синий — затемнение, оранжевый — осветление, '
                        'серый — ноль. Одна шкала ±0,8 EV для всех полей.</p><div class="row">')
            for variant in variants:
                body.append(figure(row['id']+'/'+variant+'-field.png', variant+' · EV', row['id']+'/'+variant+'-field.npy'))
            body.extend((figure(row['id']+'/mask.png', 'Маска применения'),
                         figure(row['id']+'/protected.png', 'Защищённые зоны'), '</div></details>'))
        body.append('<p><a href="../licenses/EasyPortrait-en.pdf">Лицензия</a> · '
                    '<a href="../dataset-provenance.json">Происхождение данных</a></p>')
        (destination/'index.html').write_text(page('Проверочный участник '+subject, ''.join(body)), encoding='utf-8')
        identity = next(row for row in cases if row['pair_kind'] == 'identity')
        thumbnail = subject+'/'+identity['id']+'/input.png'
        summary.append(f'<tr><td><img class="portrait" src="{thumbnail}" alt="Исходный контроль"></td>'
                       f'<td>{html.escape(subject)}</td><td><a href="{subject}/index.html">Открыть все сравнения</a></td></tr>')
        pages.append({'path': subject+'/index.html', 'subject_id': subject, 'case_ids': [row['id'] for row in cases], 'images': 32})
    summary.extend(('</table>', attribution, '<p><a href="licenses/EasyPortrait-en.pdf">Лицензия</a> · '
                    '<a href="dataset-provenance.json">Происхождение данных</a> · <a href="report.json">Отчёт галереи</a></p>'))
    (output/'index.html').write_text(page('Dodge & Burn: сравнение обученных декодеров', ''.join(summary)), encoding='utf-8')
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path), 'training_report_sha256': digest(report_path),
              'verification_report_sha256': digest(verification_path), 'index_images': 32, 'pages': pages,
              'validation_cases': 128, 'professional_targets': False, 'test_images_included': False,
              'code_sha256': {'scripts/review_intrinsic_learning.py': digest(ROOT/'scripts/review_intrinsic_learning.py')}}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'subjects': len(pages), 'cases': 128, 'total_images': 32+32*32}))


if __name__ == '__main__':
    build()
