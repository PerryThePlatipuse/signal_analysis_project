# Распознавание по ЭКГ

Это курсовой по AIE 3005 Signal Analysis and Representation. Проверяем, можно ли узнать человека по одному каналу ЭКГ, если эталон и запрос записаны в разные дни или сессии. В основном тесте люди из train, validation и test не пересекаются.

На трёх разбиениях CNN с additive angular margin (AAM) набрала **77,6% top-1 на Heartprint** и **56,3% на PTB-XL**. На Heartprint предобученная ECGFounder с AAM-проекцией снизила EER с 9,9% до 8,9%. При пороге с целевым FAR 1% на валидации у CNN было меньше ложных отказов. [Таблицы и условия сравнения](STUDY.md#ecg-foundation-models)

- [Отчёт по шаблону курса](ECG_Final_Project_Report.ipynb) и [короткая версия](REPORT.md)
- [Постер PowerPoint](poster/ECG_Research_Poster_Template.pptx) и [материалы демо](DEFENSE.md)
- [Ноутбук с базовыми экспериментами](ECG_Biometrics.ipynb) и [протокол разбиения](PROTOCOL.md)

## Установка

Использовали Python 3.11–3.12. `--device auto` перебирает CUDA, MPS и CPU в этом порядке. Для компьютера с NVIDIA нужна сборка PyTorch под его драйвер. [Сборки PyTorch](https://pytorch.org/get-started/locally/)

```sh
conda activate marketing
python -m pip install -e '.[neural,test]'
python -m pytest -q
```

## Данные

| Набор | Записи после подготовки | Участники с повторными записями | Участники с разными сессиями или днями |
| --- | ---: | ---: | ---: |
| [ECG-ID 1.0.0](https://physionet.org/content/ecgiddb/1.0.0/) | 309 | 89 | 20 |
| [Heartprint v3](https://doi.org/10.6084/m9.figshare.20105354.v3) | 1400 | 199 | 197 |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | 5041 | 2111 | 2042 |

Используем Lead I для ECG-ID и PTB-XL. Для PTB-XL берём файлы 100 Гц участников с несколькими `ecg_id`. В Heartprint сессия берётся из имени папки. В двух остальных наборах сессия определяется календарным днём. Команды запускаются из корня репозитория.

```sh
python -m ecg download ecg-id
python -m ecg import-archive heartprint /path/to/Heartprint.rar
python -m ecg import-archive ptb-xl /path/to/ptb-xl-1.0.3.zip

for dataset in ecg-id heartprint ptb-xl; do
  python -m ecg prepare "$dataset"
  python -m ecg split "data/prepared/$dataset" --seed 42
done
```

Для импорта RAR нужен `bsdtar`. При ручной распаковке положите папки сессий в `data/raw/heartprint/`, а метаданные и `records100/` — в `data/raw/ptb-xl/`. В `data/prepared/<dataset>/` сохраняются сигналы, список записей, исключения и оба разбиения. Данные и логи запусков лежат в локальных `data/` и `runs/`.

## Первый запуск

У ECG-ID четыре человека в тестовой галерее `unseen`. На нём удобно проверить команды перед полным прогоном.

```sh
prepared=data/prepared/ecg-id
run=runs/ecg-id-cnn-unseen
python -m ecg baseline "$prepared" --protocol unseen --out runs/ecg-id-pca-unseen
python -m ecg train "$prepared" --protocol unseen --device cpu --epochs 1 --out "$run"
python -m ecg evaluate "$prepared" --protocol unseen --method cnn \
  --model-run "$run" --out "$run/evaluation"
```

Для PCA передайте `--method pca` и путь к его папке. Корреляция и DTW работают без весов. Для прямого сравнения с DTW задайте всем методам одинаковый `--max-participants`. `evaluate` пишет метрики в `metrics.json` и сохраняет решения по запросам в CSV. Порог берётся с валидации. Полный эксперимент на Heartprint и PTB-XL описан в [STUDY.md](STUDY.md#reproduce-the-final-study).

### Проверка шума

`train --augment` добавляет помехи при обучении CNN. При оценке меняются только тестовые запросы. Эталоны и порог берутся с чистых данных.

```sh
prepared=data/prepared/heartprint
run=runs/robustness/heartprint/cnn-aug
python -m ecg train "$prepared" --protocol unseen --device auto --epochs 20 --augment --out "$run"
python -m ecg evaluate "$prepared" --protocol unseen --method cnn --model-run "$run" \
  --out "$run/clean/clean"
python -m ecg evaluate "$prepared" --protocol unseen --method cnn --model-run "$run" \
  --query-noise band-noise --noise-rms 0.50 --out "$run/band-noise/0.50"
```

Сравнение с той же CNN, обученной на чистых данных, есть в [ROBUSTNESS.md](ROBUSTNESS.md). Первые результаты PCA, CNN, корреляции и DTW собраны в [RESULTS.md](RESULTS.md).

### Ноутбук

Откройте [ECG_Biometrics.ipynb](ECG_Biometrics.ipynb) из корня проекта в Jupyter или VS Code. В ячейке настроек укажите локальные архивы в `ARCHIVES` или сначала импортируйте данные.

- `auto` открывает полный сохранённый прогон, если совпадают код, настройки и данные. Иначе пересчитывает.
- `smoke` проверяет Heartprint на CPU с одной эпохой и маленькой галереей.
- `full` запускает полный пересчёт. `reference` открывает ранние результаты из `runs/benchmark/` и `runs/robustness/`.

## Демо

Проверили офлайн-повтор на записях и приём сигнала через эмулятор последовательного порта. На физическом AD8232 + ESP32-C3 предстоит проверить сбор данных и подобрать порог. [Команды запуска](DEFENSE.md)
