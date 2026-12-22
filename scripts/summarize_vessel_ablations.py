"""Compare all fixed-data vessel experiments without promoting a quality claim."""
import argparse
import html
import json
from pathlib import Path
import shutil

from beautystudio.model_store import ROOT, digest
from training.train_vessels import metrics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(output, html_output):
    definitions = [('raw-batch-v1', 'RGB · batch, исходный опыт', 'vessel-partial-v1', 'vessel-review-v2', 'vessel-runtime-v1', 'onnx-last'),
                   ('raw-hard-v2', 'RGB · по кропам', 'vessel-raw-hard-v2', 'vessel-raw-hard-v2-review', 'vessel-raw-hard-v2-runtime', 'onnx-review'),
                   ('contrast-batch-v2', 'Контраст · batch', 'vessel-contrast-batch-v2', 'vessel-contrast-batch-v2-review', 'vessel-contrast-batch-v2-runtime', 'onnx-review'),
                   ('contrast-hard-v2', 'Контраст · по кропам', 'vessel-contrast-hard-v2', 'vessel-contrast-hard-v2-review', 'vessel-contrast-hard-v2-runtime', 'onnx-review')]
    records, reviews, review_paths = [], [], []
    reference = None
    for identifier, name, run_name, review_name, runtime_name, model_name in definitions:
        run, review_path = ROOT / 'runs' / run_name, ROOT / '.artifacts' / review_name
        trained, history, review = read(run / 'report.json'), read(run / 'history.json'), read(review_path / 'report.json')
        card, runtime = read(run / model_name / 'model-card.json'), read(ROOT / '.artifacts' / runtime_name / 'report.json')
        fingerprint = (trained['manifest_sha256'], trained['annotation_sha256'], trained['training_sources'], trained['validation_sources'])
        if reference is not None and fingerprint != reference:
            raise ValueError('Ablations must use the same frozen photographs, labels, and splits.')
        reference = fingerprint
        for name_key, source_file in [('manifest_sha256', 'source-manifest.json'), ('annotation_sha256', 'partial-annotations.json')]:
            if digest(run / source_file) != trained[name_key] or review[name_key] != trained[name_key]:
                raise ValueError('Training/review provenance mismatch.')
        if (digest(run / model_name / 'vessels.onnx') != card['sha256'] or review['model_sha256'] != card['sha256']
                or runtime['model_sha256'] != card['sha256']):
            raise ValueError('Export/runtime model mismatch.')
        for source_file, sha in trained['source_hashes_at_run'].items():
            if digest(ROOT / source_file) != sha or digest(run / 'source-snapshot' / source_file) != sha:
                raise ValueError('Executed source snapshot changed.')
        for threshold in ('0.5', '0.9', '0.95'):
            actual = metrics([p['thresholds'][threshold] for p in review['patches'] if p['split'] == 'val'])
            if actual != review['aggregates']['val'][threshold]:
                raise ValueError('Per-patch metrics differ from aggregates.')
        records.append({'id': identifier, 'name': name, 'parameters': trained['parameters'],
                        'objective': trained.get('objective', 'batch'), 'steps': trained['steps_completed'],
                        'elapsed_training_seconds': history[-1]['elapsed_seconds'],
                        'initial_loss': history[0]['validation']['mean_patch_partial_loss'],
                        'lowest_loss': trained['validation']['mean_patch_partial_loss'],
                        'last_loss': history[-1]['validation']['mean_patch_partial_loss'],
                        'lowest_loss_step': trained['best_step'], 'inspected_step': review['checkpoint_step'],
                        'inspected_checkpoint': card['checkpoint_filename'], 'model_sha256': card['sha256'],
                        'model_bytes': card['bytes'], 'validation_cpu': review['aggregates']['val'],
                        'training_report_validation_cuda': trained['validation'],
                        'runtime': runtime,
                        'max_torch_cpu_onnx_error': max(p['torch_onnx_max_absolute_error'] for p in review['patches']),
                        'max_cpu_directml_error': max(p['cpu_auto_max_absolute_error'] for p in review['patches']),
                        'threshold_disagreement_pixels': {key: {t: sum(p[key][t] for p in review['patches']) for t in ('0.5', '0.9', '0.95')}
                                                          for key in ('cpu_auto_threshold_differing_pixels', 'torch_onnx_threshold_differing_pixels')}})
        reviews.append(review)
        review_paths.append(review_path)
    report = {'protocol': 'vessel-ablation-summary-v2', 'checked_on': '2026-12-22',
              'manifest_sha256': reference[0], 'annotation_sha256': reference[1],
              'training_sources': reference[2], 'validation_sources': reference[3], 'experiments': records,
              'new_training_runs': 3, 'new_optimizer_steps': 3000, 'labels_changed_between_experiments': False,
              'expert_review_performed': False, 'independent_test_performed': False, 'reserved_source_loaded': False,
              'rgb_retouched': False, 'production_enabled': False,
              'finding': 'Per-crop supervision improved the validation-loss criterion but did not isolate thin vessels. '
              'Added local contrast did not solve generalization. High-threshold zero false positives on sparse labels '
              'does not validate unknown regions or whole-image precision. All candidates remain research-only.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    html_output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(output, html_output / 'report.json')
    annotations = read(ROOT / 'data/examples/eye-vessel-annotations-v1.json')
    credits = {row['id']: row for row in annotations['patches']}
    table, figures = [], []
    for row in records:
        m = row['validation_cpu']['0.5']
        table.append(f'<tr><td>{html.escape(row["name"])}</td><td>{row["lowest_loss_step"]}</td>'
                     f'<td>{html.escape(row["inspected_checkpoint"])} · {row["inspected_step"]}</td>'
                     f'<td>{m["precision_on_labelled_pixels"]:.1%}</td><td>{m["recall_on_labelled_pixels"]:.1%}</td>'
                     f'<td>{m["fp"]}</td><td>{m["selected_unknown"]}</td></tr>')
    for index, patch in enumerate(reviews[0]['patches']):
        if patch['split'] != 'val':
            continue
        credit = credits[patch['id']]
        cells = []
        filename = f'{patch["id"]}-source.png'
        shutil.copyfile(review_paths[0] / f'patch-{index:02d}-source.png', html_output / filename)
        cells.append(f'<div>Исходник<img src="{filename}" alt="Исходный кроп"></div>')
        for model_index, (row, review, path) in enumerate(zip(records, reviews, review_paths, strict=True)):
            if review['patches'][index]['id'] != patch['id']:
                raise ValueError('Review crop ordering differs.')
            filename = f'{patch["id"]}-model-{model_index}.png'
            shutil.copyfile(path / f'patch-{index:02d}-predicted.png', html_output / filename)
            cells.append(f'<div>{html.escape(row["name"])}<img src="{filename}" alt="Предсказание при пороге 0,5"></div>')
        figures.append(f'<h2>{html.escape(patch["id"])} · {html.escape(credit["author"])} · '
                       f'<a href="{html.escape(credit["source_page"], quote=True)}">Источник</a> · '
                       f'<a href="{html.escape(credit["license_url"], quote=True)}">{html.escape(credit["license"])}</a></h2>'
                       '<div class="grid">' + ''.join(cells) + '</div>')
    (html_output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · контролируемое сравнение обучения</title><style>body{background:#16191f;color:#eee;font:15px/1.5 system-ui;margin:28px}
table{border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #444;text-align:left}.grid{display:grid;grid-template-columns:repeat(5,minmax(180px,1fr));gap:10px;overflow:auto}
img{width:100%;display:block;image-rendering:pixelated}a{color:#8ed8eb}h2{font-size:18px}</style>
<h1>Eyes · контролируемое сравнение обучения</h1><p>Одна и та же частичная разметка ассистента, три train-источника и один повторно используемый validation-источник.
Независимый тест и экспертная оценка не проводились. Порог изображений и таблицы — 0,5. Ни одна модель не включена в автоматическую ретушь.</p>
<p>Минимальный loss определяет checkpoint. Если победил необученный шаг 0, для анализа ошибок показан последний обученный checkpoint.
Зелёный: найденная положительная метка; розовый: ошибочно выделенный сохраняемый пиксель; жёлтый: выбранный пиксель без метки.
Precision и recall рассчитаны только на отмеченных пикселях.</p>
<table><tr><th>Вариант</th><th>Минимум loss, шаг</th><th>Показанный checkpoint</th><th>Precision</th><th>Recall</th><th>FP</th><th>Выбрано неизвестных</th></tr>'''
        + ''.join(table) + '</table>' + ''.join(figures) + '<p><a href="report.json">Численный отчёт</a></p>', encoding='utf-8')
    print(json.dumps({'experiments': len(records), 'new_steps': 3000, 'source_provenance_verified': True,
                      'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--html', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.output, args.html)
