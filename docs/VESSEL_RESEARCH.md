# Eyes: обучение детектора сосудов, 0.21.0

Подготовлен воспроизводимый опыт обучения собственной CNN на открытых фотографиях глаз. Это отдельная исследовательская программа: **AI Eyes в Photoshop не включён, удаления сосудов и изменения RGB нет**. Первый опыт показал непригодное качество: сеть часто выделяет склеру целиком вместо отдельных сосудов.

## Данные и права

Пять фотографий Wikimedia Commons скачаны в исходном разрешении, проверены по размеру и SHA256. Каталог с точными ссылками, авторами, лицензиями и контрольными суммами: [eye-vessel-sources-v1.json](../data/examples/eye-vessel-sources-v1.json). Проверка источников — 22 декабря 2026 года.

Каталог фиксирует состояние при получении данных (`training_performed: false`) и сохраняется неизменным для проверки происхождения. Последующее обучение отражено отдельно в отчёте эксперимента (`training_performed: true`).

| Источник и автор | Условия публикации | Роль |
|---|---|---|
| [Brown human eye — Rnbc](https://commons.wikimedia.org/wiki/File:Brown_human_eye.jpg) | CC BY-SA 3.0 | train |
| [Human eye with blood vessels — ROTFLOLEB](https://commons.wikimedia.org/wiki/File:Human_eye_with_blood_vessels.jpg) | CC BY-SA 3.0 | train |
| [Eye closeup — Dzenanz](https://commons.wikimedia.org/wiki/File:Eye_closeup.jpg) | Public domain, PD-self | train |
| [Eye close — Ard0 / Ardo191](https://commons.wikimedia.org/wiki/File:Eye_close.jpg) | Public domain, PD-self | validation |
| [Human eye close up — Qirille](https://commons.wikimedia.org/wiki/File:Human_eye_close_up.jpg) | CC BY-SA 4.0 | резерв |

Полные условия: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Производные кропы/разметка сохраняют указание автора, ссылку на источник, лицензию и сведения об изменениях; ShareAlike применяется к соответствующим производным материалам. Условия исходных фото не заменяются лицензией кода. Разрешение на коммерческую поставку обученных весов этим опытом не устанавливается; они не включены в установщик. [Сведения об использовании](../licenses/Commons-eye-vessel-attribution.txt).

Всего скачано 8 149 435 байт JPEG. Рабочие PNG получают EXIF-ориентацию и преобразование встроенного ICC в sRGB, если профиль присутствует; иначе предполагается sRGB. EXIF/GPS и остальные метаданные в рабочие PNG не переносятся. Резервный снимок декодирован только при подготовке PNG и проверке целостности; он не просматривался, не размечался, не подавался модели и не использовался для выбора checkpoint. Разные группы источников/авторов **не доказывают разные личности** изображённых людей.

## Частичная разметка

[eye-vessel-annotations-v1.json](../data/examples/eye-vessel-annotations-v1.json) содержит 12 кропов в исходном масштабе: девять из трёх train-фото и три из одного validation-фото. Это черновая визуальная разметка ассистента, без экспертной проверки и без медицинской интерпретации. Она подготовлена и скорректирована до первого optimizer-шага; резервный источник исключён загрузчиком.

Отмечены 10 449 пикселей видимых сосудистых линий и 223 070 явно сохраняемых пикселей, включая радужку. Остальные 462 100 пикселей имеют код 255: **неизвестно**, а не отрицательный класс. В loss они не участвуют и дают строго нулевой градиент. Противоречащие друг другу метки, неверные координаты, изменённые фотографии, пересечение групп/одинаковых файлов между train и validation отклоняются.

Это не плотный эталон сосудов, не профессиональные пары «до/после» и не независимый тестовый корпус. Точность на размеченных пикселях не равна точности на всей фотографии.

## Что действительно обучено

Собственная CNN из 10 897 параметров: свёртка RGB, четыре остаточных блока с dilation 1/2/4/8, головка одного логита. Потерь изображения или обычного размытия в качестве ретуши здесь нет — сеть обучается предсказывать пространственную вероятность по явным меткам.

Выполнены 1000 шагов AdamW на RTX 5070, batch 8, learning rate 0.001, seed 42. Native-кропы 128×128 поворачиваются на кратные 90° углы, отражаются и получают небольшие изменения яркости/цвета только как обучающую аугментацию. Loss усредняет положительный и отрицательный наблюдаемые классы. Validation выполняется без аугментации на кропах до 256×256 с отражающим дополнением до фиксированного размера. Время цикла без запуска среды — около 13,7 с.

Зафиксированы начальные веса, `best.pt`, `last.pt`, история проверок, optimizer/RNG в последнем checkpoint и снимки исходников. Команда возобновления для этого небольшого опыта пока не реализована.

**Минимальный средний validation loss остался у необученного шага 0:** 0.46784 против 0.52031 на шаге 1000. Поэтому `best.pt` не является обученным кандидатом для применения. Для исследования ошибок явно экспортирован `last.pt`; это не прохождение допуска по качеству.

| Порог последней модели | Precision на метках | Recall на метках | Ложные выделения сохраняемых пикселей |
|---|---:|---:|---:|
| 0.50 | 50.13% | 100.00% | 1505 |
| 0.90 | 55.95% | 75.15% | 895 |
| 0.95 | 27.82% | 11.57% | 454 |

Таблица рассчитана реальным ONNX CPU на validation. При пороге 0.5 дополнительно выбраны 69 719 неразмеченных пикселей из 93 172 — для них нельзя установить правильность по этим меткам. На визуальном сравнении большая часть склеры покрыта предложением. Даже увеличение порога не обеспечивает избирательность тонких сосудов.

Исходный CUDA-прогон даёт 453, а CPU-проверка 454 ложных пикселя при пороге 0.95: один пиксель расположен у границы жёсткого порога. Эти результаты сохранены раздельно, без объявления точной идентичности CUDA/CPU.

## Проверки исполнения

ONNX: 47 767 байт, SHA256 `a0f84145cf549f04fe058c2c1e842c22206d15138b582096a7a567231250a6a8`. Контракт — RGB float32 NCHW 1×3×256×256 в [-1,1], выход sigmoid 1×1×256×256. Фото не масштабируется: малые native-кропы дополняются справа/снизу, дополнение удаляется из результата.

На 12 реальных кропах максимальная разница PyTorch CPU / ONNX CPU — 4.18×10⁻⁷; ONNX CPU / DirectML — 4.77×10⁻⁷. Бинарные маски для порогов 0.5/0.9/0.95 совпали в этих двух сравнениях. Профиль подтвердил выполнение DirectML; имитация ошибки GPU восстановила точный CPU-результат. Это проверки вычислений, а не доказательство качества сегментации.

Числа, контрольные суммы и неудачный результат: [vessel-partial-pilot-v1.json](results/vessel-partial-pilot-v1.json). Исходные фото, веса и локальные HTML с изображениями исключены из ZIP исходников. Новых действий в Photoshop этот опыт не выполнял; Photoshop 2021 остаётся непроверенным, установленная версия — 2025.

## Повторение на Windows

Сначала установите основной прототип по [README](../README.md). Команды выполняются из папки проекта в PowerShell. Данные и обучение необязательны для работающих кнопок плагина.

```powershell
# Устанавливает отдельные зависимости обучения; CUDA — для совместимой NVIDIA.
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Setup-Training.ps1 -Device cuda
# На компьютере без подходящей NVIDIA: -Device cpu и --device cpu ниже.

.\.runtime\python\python.exe -m training.acquire_eye_vessels
.\.runtime\python\python.exe -m scripts.review_vessel_annotations --manifest data/local/eye-vessel-pilot-v1/manifest.json --annotations data/examples/eye-vessel-annotations-v1.json --output runs/vessel-label-review
Start-Process runs/vessel-label-review/index.html

.\.runtime\python\python.exe -m training.train_vessels --manifest data/local/eye-vessel-pilot-v1/manifest.json --annotations data/examples/eye-vessel-annotations-v1.json --output runs/my-vessel-pilot --partial-research --device cuda --steps 1000 --batch 8 --evaluate-every 100

# Последний обученный checkpoint экспортируется только для анализа ошибок.
.\.runtime\python\python.exe -m training.vessel_export --checkpoint runs/my-vessel-pilot/last.pt --output runs/my-vessel-pilot/onnx-last
.\.runtime\python\python.exe -m scripts.review_vessels --manifest data/local/eye-vessel-pilot-v1/manifest.json --annotations data/examples/eye-vessel-annotations-v1.json --checkpoint runs/my-vessel-pilot/last.pt --model-dir runs/my-vessel-pilot/onnx-last --output runs/my-vessel-review
Start-Process runs/my-vessel-review/index.html
.\.runtime\python\python.exe -m scripts.verify_eye_candidate --model-type partial-vessel --model-dir runs/my-vessel-pilot/onnx-last --output runs/my-vessel-runtime
.\.runtime\python\python.exe -m scripts.summarize_vessel_pilot --run runs/my-vessel-pilot --review runs/my-vessel-review --runtime runs/my-vessel-runtime --output runs/my-vessel-summary.json
```

Используйте новые выходные папки; старые эксперименты не перезаписываются. Загрузка повторно использует проверенные локальные JPEG; `--verify-existing` проверяет уже полученные файлы без сети. При HTTP 429 соблюдается Retry-After; после исчерпания попыток запуск можно повторить позже. Побитовая воспроизводимость обучения на другом GPU/версии библиотек не обещается; источники и PNG закреплены контрольными суммами.

Следующий обоснованный шаг — расширение и экспертная проверка разметки: плотные сохраняемые области белка, блики, края радужки и разные условия съёмки. Затем отдельно проверять перенос на других источниках, точность сосудов внутри надёжной маски склеры и восстановление текстуры. Текущий результат не обосновывает нейросетевое удаление сосудов или включение Eyes.
