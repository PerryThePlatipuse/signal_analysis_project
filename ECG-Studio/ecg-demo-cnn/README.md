# ECG live demo checkpoint

This is the project's 1D CNN trained with additive angular margin on Heartprint split 42 for 40 epochs. It produces a 64-dimensional embedding with four-second window pooling. Both files in this folder are needed by `ecg.demo`. The class names in `training.json` set the checkpoint's classifier dimensions. The demo builds its gallery from your enrollment files.

Run inference with PyTorch on the computer connected to the ESP32. The ESP32 sends one numeric sample per serial line. The default capture settings are 250 Hz, 115200 baud and 15 seconds. Set `--rate` to the actual sampling rate and match `--baud` to the firmware. [Serial capture instructions](https://github.com/PerryThePlatipuse/signal_analysis_project/blob/main/DEFENSE.md#serial-acquisition-rehearsal)

From the repository root, extract this archive under `runs/` so the model files sit in `runs/ecg-demo-cnn/`. Install the project's neural dependencies with `python -m pip install -e '.[neural]'`.

Use one folder per enrolled alias under `data/demo/gallery/`. Put separate calibration recordings in folders with the same aliases under `data/demo/calibration/`. Each recording is a one-column text file. Use at least two aliases.

```sh
python -m ecg.demo calibrate data/demo/gallery data/demo/calibration \
  --model-run runs/ecg-demo-cnn --rate 250 --target-far 0.01
```

Copy the returned `threshold` into `THRESHOLD` and score a fresh recording.

```sh
python -m ecg.demo score data/demo/gallery data/demo/trial.txt \
  --model-run runs/ecg-demo-cnn --rate 250 --claim person-a --threshold "$THRESHOLD"
```

Calibrate with recordings from the actual device. A few demo trials show the capture-to-score workflow, while the error-rate figures in the report come from held-out benchmark recordings.
