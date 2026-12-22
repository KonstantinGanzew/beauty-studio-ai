"""Offline visual review of detector predictions; never applies retouching or installs weights."""
import html
import json

import numpy as np
from PIL import Image

from .calibrate import load_policy
from .candidate import Candidate
from .data import read_sample
from .metrics import PixelMetrics, prediction_tiles


def overlays(prediction, target, protected):
    predicted = np.zeros((*target.shape, 4), dtype=np.uint8)
    predicted[prediction] = (255, 190, 40, 160)
    labels = np.zeros_like(predicted)
    labels[target] = (80, 225, 160, 170)
    labels[protected] = (70, 155, 255, 190)
    errors = np.zeros_like(predicted)
    errors[prediction & ~target] = (255, 70, 80, 210)
    errors[~prediction & target] = (255, 195, 40, 210)
    errors[prediction & protected] = (220, 80, 255, 230)
    return predicted, labels, errors


def write_html(path, report):
    escape = html.escape
    cases = []
    for row in report["per_image"]:
        if "assets" not in row:
            continue
        folder = row["assets"]
        cases.append(f'''<details open class="case"><summary>{escape(row['id'])}
          · precision {row['precision']:.3f} · recall {row['recall']:.3f}
          · ошибок на защите: {row['protected_false_positive_pixels']}</summary>
          <div class="controls"><label>Слой <select aria-label="Слой наложения">
          <option value="errors">Ошибки</option><option value="prediction">Предсказание</option>
          <option value="labels">Разметка</option><option value="original">Исходник</option>
          </select></label><label><input class="native" type="checkbox"> Масштаб 100%</label>
          <a href="{folder}/probability.png">Вероятности · PNG 16 бит</a>
          <a href="{folder}/mask.png">Бинарная маска</a></div>
          <div class="viewport"><div class="stage" style="--native-width:{row['width']}px">
          <img class="base" src="{folder}/original.png" alt="Исходное изображение" loading="lazy">
          <img class="overlay" src="{folder}/errors.png" data-folder="{folder}" alt="Наложение" loading="lazy">
          </div></div></details>''')
    metrics = report["pixel_aggregate"]
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>BEAUTY STUDIO AI · Проверка детектора</title>
<style>body{background:#15171c;color:#eef0f6;font:15px/1.5 system-ui;margin:0;padding:24px}
main{max-width:1200px;margin:auto}h1{font-size:25px}p{max-width:1000px}.muted{color:#b4bdce}
.notice{border-left:3px solid #edba58;padding:10px 16px;background:#28241e}
.case{margin:20px 0;border:1px solid #454c5a;border-radius:8px;padding:12px}summary{cursor:pointer}
.controls{display:flex;flex-wrap:wrap;gap:18px;margin:12px 0;align-items:center}select{padding:5px}
a{color:#b1ccff}.viewport{max-height:760px;overflow:auto;background:#080a0e}
.stage{position:relative;width:var(--native-width);max-width:100%}.stage img{display:block;width:100%;height:auto}
.stage .overlay{position:absolute;inset:0}.viewport.at-native .stage{max-width:none}
.red{color:#ff4650}.amber{color:#ffc328}.purple{color:#dc50ff}.green{color:#50e1a0}.blue{color:#469bff}
</style><main><h1>BEAUTY STUDIO AI · Проверка детектора</h1>
<p class="notice">Исследовательская модель. Этот отчёт не подтверждает качество Beauty-ретуши и не включает автоматический Heal в Photoshop.</p>
'''
    document += (f"<p>Часть: <strong>{escape(report['split'])}</strong> · порог: {report['threshold']:.4f} · "
                 f"оценено снимков: {len(report['per_image'])} · показано: {report['visualized_images']}.</p>"
                 f"<p>Precision: {metrics['precision']:.4f} · recall: {metrics['recall']:.4f} · "
                 f"Dice: {metrics['dice_f1']:.4f} · ошибок на защите: "
                 f"{metrics['protected_false_positive_pixels']} / {metrics['protected_pixels']} пикселей.</p>"
                 "<p class='muted'>Метрики рассчитаны по всем пикселям выбранной части, до округления PNG. "
                 "Показаны первые снимки в порядке манифеста; исходный масштаб сохранён. "
                 "Результаты зависят от полноты и правильности разметки.</p>"
                 "<p><span class='red'>Красный — ложное срабатывание</span> · "
                 "<span class='amber'>жёлтый — пропуск дефекта</span> · "
                 "<span class='purple'>фиолетовый — срабатывание на защите</span>.<br>"
                 "Разметка: <span class='green'>зелёный — дефект</span>, "
                 "<span class='blue'>синий — защищённый участок</span>.</p>")
    kinds = report.get("annotation_kinds", {})
    if kinds and set(kinds) == {"synthetic"}:
        document += "<p class='notice'>Синтетические тестовые фигуры. Эти метрики не измеряют качество обнаружения дефектов кожи.</p>"
    document += f"<p class='muted'>Набор: {escape(str(report.get('dataset', {}).get('id', 'unknown')))}.</p>"
    document += "\n".join(cases)
    document += '''<p><a href="review.json">Полный отчёт JSON</a></p></main><script>
document.querySelectorAll('.case').forEach(function(section){
  section.querySelector('select').addEventListener('change',function(event){
    const overlay=section.querySelector('.overlay'), value=event.target.value;
    overlay.style.display=value==='original'?'none':'block';
    if(['errors','prediction','labels'].includes(value)) overlay.src=overlay.dataset.folder+'/'+value+'.png';
  });
  section.querySelector('.native').addEventListener('change',function(event){
    section.querySelector('.viewport').classList.toggle('at-native',event.target.checked);
  });
});</script></html>'''
    path.write_text(document, encoding="utf-8")


def review(args):
    if args.max_images < 0 or args.max_images > 100:
        raise ValueError("--max-images must be between 0 and 100; metrics still cover the whole split.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Review output must be a new or empty directory.")
    candidate = Candidate(args.model_dir)
    data, audit = candidate.dataset(args.manifest)
    threshold, policy = args.threshold, None
    if args.policy:
        threshold, policy = load_policy(args.policy, candidate, audit)
    if threshold is None or not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Choose --threshold between 0 and 1 or a valid --policy.")
    args.output.mkdir(parents=True, exist_ok=True)
    total, rows = PixelMetrics(), []
    for source in data["samples"]:
        if source["split"] != args.split:
            continue
        image, target, protected = read_sample(args.manifest.resolve().parent, source)
        metric = PixelMetrics()
        visualized = len(rows) < args.max_images
        probability_image = np.empty(target.shape, dtype=np.float32) if visualized else None
        for area, probability in prediction_tiles(image, candidate.predict, candidate.tile):
            for accumulator in (metric, total):
                accumulator.add(probability, target[area], protected[area], threshold)
            if visualized:
                probability_image[area] = probability
        row = {"id": source["id"], "width": image.shape[1], "height": image.shape[0], **metric.result()}
        if visualized:
            folder = f"case-{len(rows):05d}"
            destination = args.output / folder
            destination.mkdir()
            prediction = probability_image >= threshold
            Image.fromarray(image).save(destination / "original.png")
            Image.fromarray(np.round(probability_image * 65535).astype(np.uint16)).save(destination / "probability.png")
            Image.fromarray(prediction.astype(np.uint8) * 255).save(destination / "mask.png")
            for name, array in zip(("prediction", "labels", "errors"), overlays(prediction, target, protected)):
                Image.fromarray(array).save(destination / f"{name}.png")
            row["assets"] = folder
        rows.append(row)
    report = {"format_version": 1, "split": args.split, "threshold": threshold,
              "threshold_source": "validation-policy" if policy else "explicit-manual-threshold",
              "policy": policy, "model_sha256": candidate.card["sha256"],
              "dataset_fingerprint": audit["fingerprint"], "dataset": audit["dataset"],
              "annotation_kinds": audit["annotation_kinds"], "tile_size": candidate.tile,
              "data_limitations": audit["limitations"],
              "pixel_aggregate": total.result(), "per_image": rows,
              "visualized_images": sum("assets" in row for row in rows),
              "quality_status": "visual-review-only-not-production-approval", "production_enabled": False}
    (args.output / "review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_html(args.output / "index.html", report)
    print(json.dumps({"report": str(args.output / "index.html"), "images_evaluated": len(rows),
                      "images_visualized": report["visualized_images"], "metrics": total.result()}))
    return report
