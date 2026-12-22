"""Offline before/result/reference viewer for per-effect research evaluations."""
import html

import numpy as np
from PIL import Image


def write_review(directory, report):
    cases = []
    for row in report["per_image"]:
        if "assets" not in row:
            continue
        folder = directory / row["assets"]
        if not folder.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Invalid report asset folder.")
        width, height = Image.open(folder / "source.png").size
        for name, color in (("editable", (255, 190, 40, 100)), ("protected", (70, 155, 255, 180))):
            mask = np.array(Image.open(folder / f"{name}.png")) > 0
            overlay = np.zeros((height, width, 4), dtype=np.uint8)
            overlay[mask] = color
            Image.fromarray(overlay).save(folder / f"{name}-overlay.png")
        asset = html.escape(row["assets"], quote=True)
        cases.append(f'''<section class="case" data-folder="{asset}" data-width="{width}">
<h2>{html.escape(row['id'])} · {html.escape(row['pair_kind'])}</h2>
<p>Ошибка относительно эталона: {row['target_error_before']:.5f} → {row['target_error_after']:.5f}.
Изменение защищённых пикселей: {row['protected_max_rgb_error']} RGB.</p>
<div class="controls"><label>Справа <select class="right"><option value="result">Результат модели</option>
<option value="target">Эталон</option></select></label>
<label>Маска <select class="mask"><option value="none">Скрыть</option><option value="editable">Область коррекции</option>
<option value="protected">Защита</option></select></label>
<label>Масштаб <select class="zoom"><option value="fit">Вписать</option><option value="1">100%</option>
<option value="2">200%</option><option value="4">400%</option></select></label></div>
<label class="slider">Исходник слева <input class="split" type="range" min="0" max="100" value="50"> сравнение справа</label>
<div class="viewport"><div class="stage" style="width:{width}px">
<img class="base" src="{asset}/source.png" alt="Исходник" loading="lazy">
<img class="comparison" src="{asset}/result.png" alt="Результат или эталон" loading="lazy">
<img class="overlay" src="{asset}/protected-overlay.png" alt="Маска" style="display:none" loading="lazy">
<div class="line"></div></div></div>
<p><a href="{asset}/source.png">Исходник</a> · <a href="{asset}/result.png">Результат</a> ·
<a href="{asset}/target.png">Эталон</a> · <a href="{asset}/fields.npz">Карты поправок NPZ</a></p></section>''')
    label = {"skin_tone": "Skin Tone", "dodge_burn": "Dodge & Burn", "mattifier": "Mattifier"}[report["task"]]
    synthetic = set(report["data_audit"]["annotation_kinds"]) == {"synthetic"}
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>BEAUTY STUDIO AI · Проверка парной коррекции</title>
<style>body{background:#15171c;color:#eef0f6;font:15px/1.5 system-ui;margin:0;padding:24px}
main{max-width:1200px;margin:auto}h1{font-size:25px}h2{font-size:18px}.notice{border-left:3px solid #edba58;padding:10px 16px;background:#28241e}
.case{border:1px solid #454c5a;border-radius:8px;margin:20px 0;padding:12px}.controls{display:flex;flex-wrap:wrap;gap:18px;margin:12px 0}
select{padding:5px}a{color:#b1ccff}.viewport{max-height:760px;overflow:auto;background:#080a0e}.slider{display:flex;gap:12px;align-items:center;margin-bottom:12px}
.split{flex:1;max-width:400px}.stage{position:relative;max-width:100%}.stage img{display:block;width:100%;height:auto}
.stage .comparison,.stage .overlay{position:absolute;inset:0}.comparison{clip-path:inset(0 0 0 50%)}
.line{position:absolute;top:0;bottom:0;left:50%;border-left:1px solid #edba58;pointer-events:none}.muted{color:#b4bdce}
</style><main>'''
    document += f"<h1>BEAUTY STUDIO AI · {label}</h1>"
    document += "<p class='notice'>Исследовательская модель. Кнопка этого модуля в Photoshop пока недоступна: профессиональное качество не подтверждено.</p>"
    if synthetic:
        document += "<p class='notice'>Синтетические пары: известные искусственные поправки и неизменённые контрольные изображения. Эталон не является профессиональной ретушью.</p>"
    info = report.get("data_audit", {}).get("dataset", {})
    if info.get("authors"):
        document += f"<p>Источник фотографий: {html.escape(info['authors'])}. Изменения: {html.escape(info.get('changes', ''))}</p>"
    for asset in info.get("license_files", []):
        name = html.escape(asset["path"], quote=True)
        document += f"<p><a href='{name}'>Условия использования · {name}</a></p>"
    document += (f"<p>Часть: {html.escape(report['split'])}. Оценено снимков: {len(report['per_image'])}. "
                 f"Ошибка: {report['target_error_before']:.5f} → {report['target_error_after']:.5f}. "
                 f"Максимальное изменение вне маски: {report['outside_max_rgb_error']} RGB.</p>"
                 "<p class='muted'>Ошибка измеряет расхождение логарифмической яркости или отношений цветовых каналов. "
                 "Она не является оценкой Beauty-качества. Маски и численные ограничения не доказывают сохранение пор.</p>")
    document += "\n".join(cases)
    document += '''<p><a href="report.json">Полный отчёт JSON</a></p></main><script>
document.querySelectorAll('.case').forEach(function(section){
  const stage=section.querySelector('.stage'), comparison=section.querySelector('.comparison'), overlay=section.querySelector('.overlay');
  section.querySelector('.split').addEventListener('input',function(event){
    const split=Number(event.target.value); comparison.style.clipPath='inset(0 0 0 '+split+'%)';
    section.querySelector('.line').style.left=split+'%';
  });
  section.querySelector('.right').addEventListener('change',function(event){
    const value=event.target.value;
    if(['result','target'].includes(value)) comparison.src=section.dataset.folder+'/'+value+'.png';
  });
  section.querySelector('.mask').addEventListener('change',function(event){
    const value=event.target.value; overlay.style.display=value==='none'?'none':'block';
    if(['editable','protected'].includes(value)) overlay.src=section.dataset.folder+'/'+value+'-overlay.png';
  });
  section.querySelector('.zoom').addEventListener('change',function(event){
    const value=event.target.value, factor=value==='fit'?1:Number(value);
    stage.style.maxWidth=value==='fit'?'100%':'none'; stage.style.width=(Number(section.dataset.width)*factor)+'px';
  });
});</script></html>'''
    (directory / "index.html").write_text(document, encoding="utf-8")
