# ECG Biometrics Across Recording Sessions

*Signal Analysis and Representations — course project report*

Can a single ECG channel identify a person or verify a claimed identity when the enrollment and query recordings come from different sessions? We compared hand-crafted signal features with a small 1D convolutional neural network (CNN) and tested how both representations respond to degraded recordings. On two larger held-out cohorts, CNN embeddings outperformed PCA for people the model had never seen. Noise augmentation improved robustness, but verification errors remained too high for reliable authentication.

## Data and methods

We used [ECG-ID v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/) (309 prepared recordings), [Heartprint v3](https://doi.org/10.6084/m9.figshare.20105354.v3) (1,400), and the repeated-record subset of [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (5,041). Each example was a whole original recording. We removed 139 exact waveform duplicates from Heartprint before splitting. The preprocessing pipeline resampled each single-channel recording to 250 Hz, applied a 0.5–40 Hz band-pass filter, centered the signal, and normalized its RMS amplitude.

The classical model used power spectra, autocorrelation, amplitude statistics, and estimated RR intervals, standardized and reduced to 16 PCA components. The 1D-CNN was trained on participant IDs for 20 epochs and produced a 64-dimensional embedding per recording. Both approaches compared queries to participant templates with cosine similarity. We also tested normalized cross-correlation and dynamic time warping (DTW) as waveform baselines.

In the **known-participant** protocol, the first session supplied training and enrollment examples; later sessions supplied test queries. In the **unseen-participant** protocol, the training, validation, and test participants were disjoint. The first session of each held-out participant supplied enrollment templates without updating the model; later sessions supplied queries. Identification ranked the full gallery. Verification scored one genuine claim and up to ten randomly sampled impostor claims per query. We report equal error rate (EER) and, separately, false acceptance and rejection at an operating threshold set on validation.

## Results

The table reports test performance before augmentation. Top-1 is the proportion of queries assigned to the correct participant. Lower EER is better.

| Dataset and protocol | Gallery / queries | PCA top-1 | CNN top-1 | PCA EER | CNN EER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heartprint, known | 197 / 924 | **16.2%** | 6.6% | **22.3%** | 29.5% |
| Heartprint, unseen | 39 / 176 | 40.3% | **58.5%** | 22.2% | **13.4%** |
| PTB-XL, known | 2,042 / 2,824 | **15.0%** | 5.7% | **20.0%** | 24.8% |
| PTB-XL, unseen | 408 / 577 | 23.7% | **32.2%** | 19.4% | **13.2%** |

On the same ten-person unseen Heartprint subset, CNN reached 84.2% top-1, PCA 44.7%, DTW 28.9%, and cross-correlation 13.2%. These figures apply only to that smaller gallery. The unseen ECG-ID test contained four participants and was treated as a pipeline check. The known and unseen scores cannot isolate the effect of training on the same person: gallery size and the number of available training examples per person also change.

## Robustness and limitations

We added synthetic 0.25 Hz drift or band-limited Gaussian noise to held-out queries **after** preprocessing. Enrollment signals and validation thresholds stayed fixed across test conditions for each model. The augmented CNN saw a mixture of original and perturbed training recordings. With band-limited noise at 50% of the original signal RMS (about 6 dB SNR), augmentation raised top-1 from **36.4% to 50.6%** on Heartprint and from **9.9% to 20.6%** on PTB-XL. On the latter, at each model's validation threshold, false rejection fell from 31.2% to 15.3%, while false acceptance rose from 13.0% to 13.9%.

## Reproducibility and transfer

Across three participant splits, the plain CNN averaged 52.5% top-1 on Heartprint and 31.5% on PTB-XL, compared with 40.6% and 23.1% for PCA. Under strong band-limited noise, paired top-1 gains from augmentation averaged 13.2 and 13.1 percentage points. The separate initialization experiment also favored augmentation under strong noise. Clean PTB-XL results varied with initialization.

On the fixed 39-person Heartprint split, training the same CNN with an additive angular margin increased mean top-1 from 60.2% with linear cross-entropy to 73.7% across three initialization seeds. All-pair EER moved from 14.6% to 11.3%. Under scarce labels, contrastive pretraining raised top-1 from 22.7% to 35.2% in the one-record-per-person control. The waveform model with all the labels reached 61.9% in that experiment. These comparisons used the same held-out queries.

With the plain CNN, calibrating an operational threshold at 1% FAR on unseen validation led to **64.2% false rejection on Heartprint** and **47.8% on PTB-XL** in different participant cohorts. Cross-dataset and Lead I to Lead II tests show that both recognition and the operating point are sensitive to acquisition. The live device needs its own evaluation.

## AAM and cross-session follow-up

On the three held-out participant splits, AAM with noise augmentation and window pooling increased mean clean top-1 from **56.1% to 73.4%** on Heartprint and from **37.2% to 50.2%** on PTB-XL, compared with the augmented CNN. Mean all-pair EER dropped from 14.1% to 10.0% and from 12.4% to 9.6%, respectively. The Heartprint model also used supervised contrastive pairs from different sessions.

At the threshold set on clean validation for a target FAR of 1%, the whole-record Heartprint AAM model with cross-session training returned **39.0% FRR at 0.66% FAR**. Windowed AAM on PTB-XL returned **32.8% FRR at 1.02% FAR**. In the matched Heartprint enrollment trial, replacing one of two S1 reference recordings with a recording from S2 lowered windowed AAM EER from 12.3% to 10.5% on S3. [Full results and reproduction commands](STUDY.md#aam-and-cross-session-follow-up)

## Encoder and score search

The 40-epoch CNN on Apple MPS improved mean clean top-1 to **77.6%** on Heartprint with validation-selected window pooling and **56.3%** on PTB-XL with four-second windows and adaptive S-norm. The respective mean EERs were **9.9%** and **7.9%**. Selecting by validation FRR at a target FAR of 1% yielded test FRRs of **31.6%** on Heartprint and **24.6%** on PTB-XL, at observed FARs of 0.71% and 1.01%. The compact ResNet variants ranked below the CNN on the first validation split of each dataset. [Results and experiment settings](STUDY.md#encoder-and-score-search)

Heartprint's [dataset paper](https://doi.org/10.3390/data7100141) motivates comparisons across widely separated sessions. [Pinto and Cardoso](https://github.com/jtrpinto/xECG) investigate how the importance of ECG regions changes with acquisition setting and gallery size. Our experiments use whole-record decisions, including the windowed comparisons.

See the [reproduction instructions](README.md), [experimental protocol](PROTOCOL.md), [full baseline results](RESULTS.md), [robustness results](ROBUSTNESS.md), and [final controlled experiments](STUDY.md). The repository contains code and aggregate results. The original datasets are available from their publishers.
