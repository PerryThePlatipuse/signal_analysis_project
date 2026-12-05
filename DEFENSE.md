# ECG Biometrics defense

## Ten-minute plan

| Time | Part | What to show |
| --- | --- | --- |
| 0:00–0:45 | Research question | Can a single-lead recording identify a person across sessions and verify a claimed identity? |
| 0:45–2:15 | Protocol | Original recording as the unit, separate sessions, and unseen people kept out of training. |
| 2:15–4:20 | Representations | PCA and 1D-CNN on the same queries. Explain the three-way angular-margin comparison from lectures 21–22. |
| 4:20–6:10 | Results and errors | Compare noise conditions and explain why the same verification threshold rejects many genuine records. |
| 6:10–8:40 | Demonstration | Show a genuine claim, a different claimed identity, and a poor signal that asks for another recording. |
| 8:40–9:30 | Conclusion | Show what transfers across people and what gets worse across acquisition settings. |
| 9:30–10:00 | Buffer | Reserve time for capture startup and transitions. |

Assign each part to a team member and write down who contributed data, model, evaluation, and demo work. The individual reflections should use each member’s own account and one concrete decision they changed based on evidence.

## Offline playback

```bash
python -m ecg.demo replay data/prepared/heartprint \
  --model-run runs/robustness/heartprint/cnn-aug --target-far 0.01
```

The playback uses separate Heartprint validation and test cohorts. It selects two illustrative cases and adds a simulated flat capture for the quality check. Read out the full-cohort error rates before or after showing the selected cases.

Keep the deck and poster open locally before presenting. The checked-in notebook includes plots from the reference run. To regenerate from those artifacts, set the notebook mode to reference. Smoke mode recomputes a small Heartprint experiment.

## Serial acquisition rehearsal

The demo expects a device to send one finite, ASCII numeric sample followed by a newline at a fixed sample rate. The default serial settings are 115200 baud and 250 Hz. Set both flags to match the firmware. The macOS example path below is illustrative. The real port may be listed under /dev/cu.usbmodem* or /dev/cu.usbserial*. Close the serial monitor before opening it from Python.

```bash
python -m ecg.demo capture data/demo/gallery/person-a/session-1.txt \
  --port /dev/cu.usbmodem1234 --baud 115200 --rate 250 --seconds 15
```

Capture one or more enrollments for each consenting participant under separate alias folders. Take fresh recordings for calibration and test in separate sessions, with the same device, lead and sample rate. Collect calibration and demo cohorts separately when available.

```bash
encoder=runs/robustness/heartprint/cnn-aug
python -m ecg.demo calibrate data/demo/calibration/gallery data/demo/calibration/queries \
  --model-run "$encoder" --rate 250 --target-far 0.01
python -m ecg.demo score data/demo/gallery data/demo/queries/trial.txt \
  --model-run "$encoder" --rate 250 --claim person-a --threshold "$calibrated_threshold" \
  --plot runs/demo/trial.png
```

Set the calibrated_threshold shell variable to the threshold returned by calibration. Score a second identity claiming person-a, then try a disconnected or noisy capture. A poor recording should prompt a repeat. The plot is local and can contain participant data. The few examples shown on stage cannot establish a test FAR.

Until the board is connected, use the verified serial emulation and offline playback. With the board present, check the sample rate against timestamps or a fixed clock, successful capture after reconnect, signal quality, and both outcomes. The CPU runner and POSIX serial emulator have been verified. On Windows, provide one-column text files to scoring and calibration.

## Questions to prepare for

- **How did you avoid leakage?** We split original recordings before feature extraction, kept test enrollment and test queries in different sessions, and separated people across train, validation and test for unseen.
- **Why distinguish top-1 from FAR and FRR?** Top-1 ranks the gallery. Verification checks the claimed identity against a threshold. EER describes the score distributions, while FAR and FRR at a chosen threshold describe how the verifier behaves.
- **Will the same threshold work on another device?** Transfer experiments show that the threshold can move substantially. The device needs its own enrollment and calibration check.
- **Did AAM improve every metric?** Its top-1 improved in all three training runs on one Heartprint split. Its per-seed EER advantage over cosine CE varied.
- **Why not trust a few good examples on stage?** They show the capture-to-score workflow. The held-out cohorts quantify how often it fails.

## NVIDIA smoke test

Use an environment with PyTorch built for the installed CUDA driver. This check trains on the GPU and then invokes the CPU checkpoint path through the noisy-query evaluation.

```bash
python -m ecg train data/prepared/ecg-id --protocol unseen --epochs 1 --device cuda \
  --out runs/final/accelerators/cuda
python -m ecg evaluate data/prepared/ecg-id --protocol unseen --method cnn \
  --model-run runs/final/accelerators/cuda --query-noise band-noise --noise-rms 0.25 \
  --out runs/final/accelerators/cuda-cpu-evaluation
```
