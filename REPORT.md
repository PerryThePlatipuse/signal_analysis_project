# ECG as a Biometric Signature

Course project for AIE 3005. We score an ECG against templates from an earlier session. Identification ranks the gallery. Verification checks a single claimed identity.

## Main results

Means over participant splits 42–44. We selected the verification threshold on clean validation at a 1% FAR target. The last column uses band-limited noise at 50% RMS.

| Dataset | Method | Clean top-1 | Clean EER | Test FRR / FAR | Noisy top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Heartprint | CNN + AAM, 40 epochs | 77.6% | 9.9% | 31.6% / 0.71% | 60.3% |
| Heartprint | ECGFounder + AAM, clean training | 74.0% | 8.9% | 35.8% / 0.65% | 11.3% |
| Heartprint | ECGFounder + AAM, noisy training | 74.6% | 9.9% | 36.8% / 0.70% | 54.9% |
| Heartprint | HuBERT-ECG + AAM, noisy training | 72.1% | 10.7% | 38.4% / 0.72% | 45.4% |
| PTB-XL | CNN + AAM, 40 epochs | 56.3% | 7.9% | 24.6% / 1.01% | 35.6% |
| PTB-XL | ECGFounder + AAM, noisy training | 40.7% | 12.7% | 39.2% / 0.98% | 20.4% |

ECGFounder gave the lowest EER on clean Heartprint. At the operating threshold, the CNN rejected fewer genuine users. Training the ECGFounder projection on noisy recordings brought its Heartprint noisy top-1 from 11.3% to 54.9%.

## How we ran it

We used one channel from [Heartprint v3](https://doi.org/10.6084/m9.figshare.20105354.v3) (1,400 prepared recordings), the repeated-record subset of [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (5,041) and [ECG-ID v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/) (309). ECG-ID served as a pipeline check with four test identities. We removed 139 exact duplicates from Heartprint before splitting. We resampled to 250 Hz, filtered at 0.5–40 Hz, centered each recording and normalized by RMS.

Training, validation and test use different people in the main experiment. We enroll each held-out person with their first session and query with later sessions. Windows stay with the original recording. Validation selects the window or scoring method and the verification threshold.

We started with Welch features, RR intervals, PCA, cross-correlation and DTW. Then we trained a small 1D CNN and tested window pooling, AAM and self-supervised pretraining. In the one-label-per-person control on Heartprint, contrastive pretraining raised top-1 from 22.7% to 35.2%. [Baselines](RESULTS.md) · [Feature and training comparisons](STUDY.md#representations-and-course-methods)

For ECGFounder and HuBERT-ECG we froze the encoders and learned only a 64-dimensional AAM projection. HuBERT-ECG was evaluated on Heartprint because PTB-XL appears in its pretraining data. The PTB-XL CNN uses adaptive S-norm with a cohort from the training split. [Foundation model comparison](STUDY.md#ecg-foundation-models)

## Demo

Offline replay and serial emulation passed. The AD8232 + ESP32-C3 prototype still needs recordings from separate sessions and a threshold calibrated on its own data. [Demo steps](DEFENSE.md#serial-acquisition-rehearsal)

The [full report](ECG_Final_Project_Report.ipynb) has the figures, references and individual contributions. OpenAI Codex assisted with the code, analysis, writing and layout.
