# ECG experiments

The [first benchmark](RESULTS.md) used one split and sampled impostor claims. Here we repeat the tests across splits, score all claims in the low-FAR runs and compare changes to the encoder. Each decision uses one original recording, including when we pool several windows.

## Reproducibility

For Heartprint and PTB-XL, vary the participant split seed (42, 43, 44) with training seed 42. For the initialization study, fix split 42 and vary the training seed (42, 43, 44). The seed-42 run is shared. CNNs trained on CPU for 20 epochs with batches of 32. In each repeat, all models use the same test queries and impostor claims. A clean validation threshold stays fixed for the strong synthetic disturbances.

| Dataset | Varied | Method | Query | Top-1 | EER | FAR | FRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| heartprint | split | pca | clean | 40.6% [40.2%, 41.2%] | 21.9% [21.2%, 22.5%] | 24.5% [21.4%, 26.3%] | 19.0% [16.4%, 22.7%] |
| heartprint | split | cnn | clean | 52.5% [43.6%, 61.9%] | 14.4% [13.1%, 15.7%] | 14.7% [12.8%, 16.3%] | 14.7% [11.4%, 19.4%] |
| heartprint | split | cnn-aug | clean | 56.1% [48.8%, 65.9%] | 14.1% [11.9%, 15.6%] | 14.9% [14.1%, 15.4%] | 14.5% [10.8%, 18.5%] |
| heartprint | split | pca | drift-50 | 12.5% [8.5%, 16.4%] | 28.2% [26.9%, 30.3%] | 17.3% [11.9%, 21.6%] | 50.0% [40.2%, 59.7%] |
| heartprint | split | cnn | drift-50 | 39.4% [32.3%, 47.2%] | 16.3% [15.3%, 17.2%] | 13.2% [12.0%, 14.2%] | 21.7% [15.9%, 25.4%] |
| heartprint | split | cnn-aug | drift-50 | 49.5% [41.3%, 60.2%] | 14.8% [11.8%, 16.6%] | 14.3% [14.2%, 14.6%] | 15.6% [10.8%, 18.0%] |
| heartprint | split | pca | noise-50 | 6.0% [2.8%, 11.6%] | 36.3% [33.9%, 39.2%] | 18.4% [16.0%, 22.5%] | 61.5% [59.8%, 63.1%] |
| heartprint | split | cnn | noise-50 | 27.5% [20.4%, 35.2%] | 19.8% [17.9%, 22.6%] | 11.2% [9.6%, 12.1%] | 33.2% [26.7%, 45.5%] |
| heartprint | split | cnn-aug | noise-50 | 40.7% [34.6%, 49.4%] | 16.1% [14.2%, 17.5%] | 13.9% [13.5%, 14.2%] | 20.5% [14.2%, 25.6%] |
| heartprint | initialization | cnn | clean | 60.2% [56.2%, 62.5%] | 14.2% [13.1%, 15.1%] | 15.9% [15.0%, 16.4%] | 12.5% [11.4%, 13.6%] |
| heartprint | initialization | cnn-aug | clean | 62.9% [59.1%, 65.9%] | 13.8% [11.9%, 14.8%] | 14.9% [14.1%, 15.5%] | 13.4% [10.8%, 14.8%] |
| heartprint | initialization | cnn | drift-50 | 45.5% [41.5%, 47.7%] | 15.5% [15.3%, 15.9%] | 14.1% [13.9%, 14.3%] | 17.4% [15.9%, 19.9%] |
| heartprint | initialization | cnn-aug | drift-50 | 55.7% [50.0%, 60.2%] | 13.6% [11.8%, 14.8%] | 14.3% [13.7%, 14.6%] | 14.0% [10.8%, 15.9%] |
| heartprint | initialization | cnn | noise-50 | 33.5% [31.8%, 35.2%] | 18.4% [17.9%, 19.1%] | 12.6% [11.8%, 13.9%] | 27.5% [26.1%, 29.5%] |
| heartprint | initialization | cnn-aug | noise-50 | 46.6% [43.8%, 49.4%] | 15.9% [14.2%, 17.2%] | 13.4% [12.8%, 14.2%] | 20.1% [14.2%, 23.3%] |
| ptb-xl | split | pca | clean | 23.1% [21.8%, 23.7%] | 19.5% [19.4%, 19.8%] | 19.7% [19.3%, 20.3%] | 19.3% [19.2%, 19.4%] |
| ptb-xl | split | cnn | clean | 31.5% [28.5%, 33.0%] | 12.9% [12.4%, 13.9%] | 14.1% [12.8%, 15.8%] | 12.2% [10.1%, 14.2%] |
| ptb-xl | split | cnn-aug | clean | 37.2% [34.3%, 38.8%] | 12.3% [11.9%, 12.6%] | 13.3% [12.5%, 14.5%] | 11.6% [11.1%, 12.6%] |
| ptb-xl | split | pca | drift-50 | 1.9% [1.7%, 2.3%] | 31.5% [30.3%, 32.5%] | 17.0% [15.1%, 18.6%] | 50.9% [49.6%, 53.3%] |
| ptb-xl | split | cnn | drift-50 | 16.6% [12.6%, 18.8%] | 15.1% [14.6%, 15.7%] | 13.0% [11.8%, 15.1%] | 17.8% [14.6%, 21.8%] |
| ptb-xl | split | cnn-aug | drift-50 | 32.1% [31.5%, 32.5%] | 12.2% [12.1%, 12.4%] | 13.2% [12.2%, 14.4%] | 11.7% [11.1%, 12.6%] |
| ptb-xl | split | pca | noise-50 | 3.0% [2.0%, 4.2%] | 28.8% [27.6%, 29.5%] | 15.2% [14.6%, 15.6%] | 48.9% [44.9%, 51.0%] |
| ptb-xl | split | cnn | noise-50 | 9.4% [7.2%, 12.7%] | 20.1% [18.8%, 21.4%] | 11.2% [10.6%, 12.0%] | 33.5% [29.1%, 37.6%] |
| ptb-xl | split | cnn-aug | noise-50 | 22.5% [22.2%, 23.1%] | 14.5% [14.0%, 15.1%] | 11.6% [10.9%, 12.5%] | 18.2% [14.4%, 21.4%] |
| ptb-xl | initialization | cnn | clean | 34.5% [32.2%, 38.3%] | 11.8% [11.5%, 12.4%] | 14.1% [12.1%, 15.8%] | 10.1% [9.2%, 11.1%] |
| ptb-xl | initialization | cnn-aug | clean | 34.7% [33.1%, 36.6%] | 12.6% [12.4%, 12.7%] | 14.2% [13.8%, 14.5%] | 10.9% [9.7%, 11.8%] |
| ptb-xl | initialization | cnn | drift-50 | 19.4% [18.5%, 19.9%] | 13.8% [13.2%, 14.6%] | 13.5% [12.6%, 15.1%] | 14.7% [14.2%, 15.3%] |
| ptb-xl | initialization | cnn-aug | drift-50 | 30.2% [27.7%, 31.5%] | 12.5% [12.1%, 13.0%] | 14.2% [13.3%, 15.0%] | 11.1% [10.7%, 11.6%] |
| ptb-xl | initialization | cnn | noise-50 | 12.5% [11.3%, 13.5%] | 19.4% [17.5%, 20.6%] | 11.0% [9.7%, 12.0%] | 29.8% [24.3%, 35.9%] |
| ptb-xl | initialization | cnn-aug | noise-50 | 22.6% [21.8%, 23.1%] | 14.5% [14.0%, 15.5%] | 12.4% [12.0%, 12.7%] | 16.5% [14.4%, 18.4%] |

Rates are mean [minimum, maximum] across three runs. Paired top-1 change is in percentage points.

| Dataset | Varied | Query | Mean change | Range |
| --- | --- | --- | --- | --- |
| heartprint | split | clean | +3.6 | +1.6 to +5.2 |
| heartprint | split | drift-50 | +10.0 | +8.1 to +13.1 |
| heartprint | split | noise-50 | +13.2 | +11.1 to +14.2 |
| heartprint | initialization | clean | +2.7 | +1.1 to +4.0 |
| heartprint | initialization | drift-50 | +10.2 | +8.5 to +13.1 |
| heartprint | initialization | noise-50 | +13.1 | +11.9 to +14.2 |
| ptb-xl | split | clean | +5.8 | +1.4 to +10.4 |
| ptb-xl | split | drift-50 | +15.4 | +13.0 to +20.0 |
| ptb-xl | split | noise-50 | +13.1 | +10.4 to +15.1 |
| ptb-xl | initialization | clean | +0.2 | -5.2 to +4.3 |
| ptb-xl | initialization | drift-50 | +10.9 | +7.8 to +13.0 |
| ptb-xl | initialization | noise-50 | +10.2 | +9.5 to +10.6 |

Every paired strong-noise comparison improved top-1 after augmentation. On clean PTB-XL, changing the initialization gave effects between −5.2 and +4.3 percentage points. The ranges above describe the observed runs.

## Operating point and session errors

Set the 1:1 threshold using all genuine and impostor scores on clean validation at a target FAR of 1%. The test results use the same rule with the frozen threshold. EER summarizes the score ranking across thresholds.

| Dataset | Method | Gallery | Queries | Test impostor pairs | EER | Test FAR | Test FRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heartprint | PCA | 39 | 176 | 6,688 | 22.2% | 0.24% | 79.5% |
| Heartprint | CNN | 39 | 176 | 6,688 | 13.6% | 0.67% | 64.2% |
| PTB-XL | PCA | 408 | 577 | 234,839 | 19.9% | 1.23% | 58.9% |
| PTB-XL | CNN | 408 | 577 | 234,839 | 13.2% | 1.17% | 47.8% |

In Heartprint known, 109 people have S1 enrollment, a spare S1 recording, and S2 and S3. Compare thresholds calibrated on 109 spare S1 records versus 284 S2 records. Test on the same 464 S3 records and the same gallery. Calibrating on S2 changed CNN FAR from 23.1% to 27.2% and FRR from 36.0% to 31.5%. For PCA the changes were 10.4% to 19.9% FAR and 40.1% to 27.8% FRR. Both thresholds use the validation point nearest equal errors. The analogous PTB-XL cohort had four people and nine test records, too few for an operational conclusion.

| Query group, unseen | People | Queries | PCA top-1 | CNN top-1 |
| --- | ---: | ---: | ---: | ---: |
| Heartprint S2 | 39 | 87 | 47.1% | 64.4% |
| Heartprint S3 | 22 | 89 | 33.7% | 52.8% |
| Heartprint S2, matched | 22 | 53 | 49.1% | 69.8% |
| Heartprint S3, matched | 22 | 89 | 33.7% | 52.8% |
| PTB-XL 1-30 days | 245 | 347 | 22.5% | 29.7% |
| PTB-XL 31-365 days | 147 | 170 | 27.1% | 39.4% |
| PTB-XL >365 days | 55 | 60 | 21.7% | 26.7% |

S3 combines both release folders after removing exact duplicates. The matched S2/S3 comparison keeps the same gallery and only the 22 people with both kinds of query. For PTB-XL, bins refer to days since first enrollment. A participant can appear in more than one bin. Recording context and cohort composition vary with elapsed time.

To match known and unseen, keep the same Heartprint gallery and 176 queries. Train both variants on 119 people with one record per person. Keep 80 training people fixed and replace 39 training identities with the enrolled identities for the known arm. Enrollment uses the same one record per identity in both arms. PCA reached 34.1% top-1 in both arms. CNN reached 13.1% unseen and 11.9% known in this scarce-data comparison.

### Waveform distance on matched ten-person galleries

| Heartprint gallery seed | Queries | PCA top-1 | CNN top-1 | Correlation top-1 | DTW top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 38 | 44.7% | 84.2% | 13.2% | 28.9% |
| 43 | 47 | 53.2% | 83.0% | 8.5% | 38.3% |
| 44 | 52 | 76.9% | 84.6% | 38.5% | 53.8% |

Within each seed, all methods score the same test records and claims. DTW keeps the original band and recurrence. Its vectorized row calculation took 19–39 s per evaluation including validation on this host.

## Representations and course methods

All comparisons below use the Heartprint unseen gallery with 39 people and 176 queries. Feature scaling and PCA use training records. The windowed CNN keeps the weights fixed and aggregates normalized window vectors up to one vector per recording. Local manifests retain the parent ID, role and sample bounds.

| Representation | Top-1 | All-pair EER |
| --- | --- | --- |
| Original PCA | 40.3% | 22.2% |
| PCA without explicit RR | 43.2% | 22.1% |
| RR only | 7.4% | 40.3% |
| Welch band energies | 47.2% | 19.9% |
| Welch + DCT | 38.6% | 22.9% |
| Haar wavelet energies | 13.1% | 31.2% |
| Whole waveform, frozen CNN | 58.5% | 13.6% |
| Fixed 2 s windows, 1 s hop | 64.2% | 13.1% |
| R-centered windows, frozen CNN | 58.5% | 18.2% |
| Raw 1D CNN retrained on CPU | 61.9% | 13.3% |
| Morlet scalogram + 2D CNN | 46.6% | 16.5% |

The RR control uses median and standard deviation of valid RR intervals plus a missingness flag. Other features can still encode rhythm. On 12 ECG-ID recordings, 103 of 120 supplied R locations matched within 50 ms, with 2 ms median absolute error among matches. The public annotations cover a subset of beats and come from an unaudited detector, so this check cannot estimate precision. The 2D and raw 1D CNNs use the same training split, seed, batch size and epoch count. Their capacity and input representation differ.

### Angular margin and contrastive pretraining

We compared linear cross-entropy, cosine cross-entropy and AAM with the same waveform CNN and split. AAM uses scale 30 and angular margin 0.2 rad. The table gives means across training seeds 42–44 and scores all impostor pairs.

| Objective | Top-1 | EER | FAR | FRR |
| --- | --- | --- | --- | --- |
| Linear CE | 60.2% | 14.6% | 16.4% | 12.5% |
| Cosine CE | 66.3% | 12.0% | 12.5% | 11.7% |
| AAM | 73.7% | 11.3% | 11.3% | 11.2% |

Contrastive pretraining uses two independently perturbed views of a training recording and negatives from the rest of the batch. We use identity labels at fine-tuning. The supervised baseline uses all 842 labels for 20 epochs. The low-label comparison uses 119 records, one per identity, for five epochs.

| Encoder | Top-1 | EER |
| --- | --- | --- |
| ce | 61.9% | 13.3% |
| ssl frozen | 42.6% | 20.5% |
| ssl tune | 35.2% | 18.2% |
| ce one label | 22.7% | 31.4% |
| ssl one label | 35.2% | 23.3% |

## Synthetic and recorded interference

At 50% RMS, compare perturbing the median-centered raw signal before filtering with perturbing the standardized signal after filtering. Inputs use the same realization per record. The reference amplitude is the RMS at the injection point, so noise placement and effective strength at the model input both vary. Clean enrollments and thresholds are fixed.

| Heartprint CNN query | Top-1, before filtering | Top-1, after filtering |
| --- | ---: | ---: |
| Drift | 59.1% | 42.6% |
| Band-limited noise | 28.4% | 36.4% |

The Heartprint study also stratifies by the fraction of raw signal RMS removed by the band-pass. PTB-XL supplies acquisition flags for baseline drift, static noise, burst noise, and electrode problems. An absent flag indicates missing evidence of those artifacts. The natural groups differ in cohort and recording conditions, so the comparison is descriptive.

| PTB-XL query group | People | Queries | CNN top-1 | EER |
| --- | --- | --- | --- | --- |
| has noise annotation | 134 | 156 | 36.5% | 14.1% |
| no noise annotation | 324 | 421 | 30.6% | 12.9% |

Add shift, gain or dropout individually to the original CNN augmentation. Apply gain after normalization and hold test perturbations fixed across models. Response varies across arms in this single-seed pilot.

| Training augmentation | Clean top-1 | Shift test | Gain test | Dropout test | Clean EER |
| --- | --- | --- | --- | --- | --- |
| original augmentation | 65.9% | 69.3% | 65.9% | 63.6% | 11.9% |
| plus shift | 68.2% | 68.2% | 67.6% | 67.6% | 12.5% |
| plus gain | 67.0% | 65.9% | 67.6% | 64.8% | 12.4% |
| plus dropout | 64.8% | 65.9% | 64.2% | 63.1% | 13.1% |

## Transfer across acquisition settings

Freeze the source representation. In each target, build templates from the target enrollment recordings and score later sessions. Choose thresholds from source validation and target validation independently at a target FAR of 1% and compare both on the same target test queries. In the lead comparison, enrollment uses Lead I and validation and test queries use Lead II.

| Transfer | Model | Top-1 | EER | Source FAR | Source FRR | Target FAR | Target FRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heartprint to PTB-XL | pca | 26.7% | 20.7% | 2.1% | 55.8% | 1.4% | 60.7% |
| Heartprint to PTB-XL | cnn | 25.0% | 18.7% | 2.1% | 57.9% | 0.8% | 70.2% |
| PTB-XL to Heartprint | pca | 39.8% | 28.6% | 6.8% | 48.9% | 0.3% | 82.4% |
| PTB-XL to Heartprint | cnn | 61.4% | 14.5% | 3.8% | 35.8% | 0.5% | 61.4% |
| PTB-XL Lead I to II | pca | 3.3% | 35.0% | 0.9% | 91.7% | 1.1% | 91.0% |
| PTB-XL Lead I to II | cnn | 2.3% | 37.4% | 1.0% | 94.1% | 1.1% | 94.1% |

## AAM and cross-session follow-up

The follow-up uses the existing Heartprint and PTB-XL unseen participant splits 42–44, with training seed 42, 20 epochs, batch size 32 and the same 1D-CNN. It first compares AAM with and without the original noise augmentation. It then uses the augmented encoder to test fixed 2 s windows with a 1 s hop. Each window retains its record ID, split role and sample bounds. Enrollment and query each use one normalized mean embedding per original recording.

The cross-session arm adds a symmetric contrastive loss to the angular classification loss, with weight 0.25 and temperature 0.1. Each anchor is paired with another recording of the same training participant from a different session. Other identities in the batch supply negatives. The two regimes use the same training records, anchor order and anchor noise. The paired recording receives its own augmentation draw.

Use all genuine and impostor scores. Set a separate threshold per method on clean validation at a target FAR of 1% and freeze it for clean, drift and band-limited noise tests. Noise is added to the test query at 50% RMS after preprocessing. It is fixed by recording ID for all methods.

For matched Heartprint enrollment, keep participants with two S1 records and at least one record in each later session. Compare two S1 records with one S1 and one S2 record from the same participant. The gallery and the S3 queries are identical across arms. The validation and test cohorts apply the same enrollment policy with disjoint participants.

### Follow-up results

Each cell is the mean over the three participant splits. FAR and FRR are observed on test with the clean validation threshold. The noise condition uses band-limited noise at 50% RMS.

For comparison with the poster, re-scoring the existing PCA embeddings over all test pairs gives 40.6% top-1 and 22.3% EER on Heartprint, and 23.1% top-1 and 19.6% EER on PTB-XL.

| Dataset | Method | Clean top-1 | Clean EER | Clean FAR | Clean FRR | Noise top-1 | Noise EER | Noise FAR | Noise FRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heartprint | CNN | 52.5% | 14.6% | 1.0% | 59.7% | 27.5% | 19.6% | 0.4% | 87.6% |
| Heartprint | CNN + aug. | 56.1% | 14.1% | 1.0% | 58.6% | 40.7% | 16.0% | 0.6% | 79.9% |
| Heartprint | AAM | 68.6% | 11.5% | 0.7% | 45.2% | 23.7% | 26.1% | 0.1% | 93.1% |
| Heartprint | AAM + aug. | 65.2% | 12.5% | 0.7% | 45.3% | 45.3% | 16.5% | 0.2% | 84.1% |
| Heartprint | AAM + aug. + windows | 72.5% | 11.0% | 1.1% | 51.7% | 50.5% | 16.5% | 0.7% | 82.3% |
| Heartprint | AAM + aug. + cross-session | 68.1% | 11.7% | 0.7% | 39.0% | 49.4% | 14.7% | 0.2% | 84.1% |
| Heartprint | AAM + aug. + cross-session + windows | 73.4% | 10.0% | 1.0% | 48.8% | 52.5% | 16.2% | 0.6% | 79.7% |
| PTB-XL | CNN | 31.5% | 12.9% | 1.0% | 51.1% | 9.4% | 20.3% | 0.4% | 85.4% |
| PTB-XL | CNN + aug. | 37.2% | 12.4% | 1.0% | 45.6% | 22.5% | 14.5% | 0.5% | 69.3% |
| PTB-XL | AAM | 35.1% | 12.9% | 0.9% | 47.2% | 8.2% | 25.2% | 0.2% | 90.0% |
| PTB-XL | AAM + aug. | 39.5% | 12.5% | 1.1% | 41.5% | 21.6% | 15.1% | 0.4% | 72.1% |
| PTB-XL | AAM + aug. + windows | 50.2% | 9.6% | 1.0% | 32.8% | 27.8% | 12.7% | 0.6% | 60.6% |
| PTB-XL | AAM + aug. + cross-session | 43.3% | 10.9% | 1.0% | 38.7% | 23.2% | 13.7% | 0.4% | 70.4% |
| PTB-XL | AAM + aug. + cross-session + windows | 49.1% | 9.6% | 1.0% | 33.1% | 29.3% | 11.8% | 0.7% | 55.1% |

The matched Heartprint test galleries contained 22, 25 and 21 participants in splits 42–44. The validation galleries contained 21, 20 and 18 participants.

| Method | S1 top-1 | S1 EER | S1 FAR | S1 FRR | S1 + S2 top-1 | S1 + S2 EER | S1 + S2 FAR | S1 + S2 FRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AAM | 67.3% | 15.0% | 0.6% | 53.0% | 69.2% | 12.6% | 0.5% | 51.7% |
| AAM + aug. | 66.4% | 14.7% | 0.6% | 54.0% | 66.7% | 12.2% | 0.6% | 56.5% |
| AAM + aug. + windows | 72.4% | 13.7% | 1.3% | 54.0% | 74.0% | 12.1% | 1.9% | 45.9% |
| AAM + aug. + cross-session | 64.0% | 14.1% | 0.7% | 47.6% | 67.7% | 12.9% | 0.6% | 52.0% |
| AAM + aug. + cross-session + windows | 71.2% | 12.3% | 1.2% | 50.4% | 74.1% | 10.5% | 1.6% | 43.7% |

The second enrollment session lowered EER across the five encoders. Its effect on false rejects varied with the encoder and the realized test FAR. The study used prepared recordings with CPU inference and training. A device-specific threshold still needs calibration on recorded device data.

### Reproduce the follow-up

Use the prepared directories from the repeat study, or generate the same participant splits in separate prepared directories. Choose a new output directory for each run.

```bash
for dataset in heartprint ptb-xl; do
  for seed in 42 43 44; do
    prepared="runs/final/repeats/$dataset/split-$seed/prepared"
    python -m ecg.study_session_quality "$prepared" \
      --out "runs/session-quality/$dataset/split-$seed" --epochs 20 --seed 42 --device cpu
  done
done
```

Each run saves `metrics.json`, a window manifest and checkpoint directories for the five variants. Pass any of these directories to `ecg.demo replay` with the same prepared split. Calibration and scoring use the representation saved with each checkpoint.

## Encoder and score search

The search uses unseen participant splits 42–44 and the same recording-level decisions. With frozen checkpoints, vary the window length from 1 to 4 seconds and the weight of the window score in the whole-record cosine blend from 0.25 to 0.75. Use a half-window hop and include the final complete window. Average unit window embeddings and normalize once per recording.

The architecture screen on split 42 compares the original CNN and a 24-channel 1D ResNet with three residual blocks and dilations 2, 4 and 8. The two crop arms restrict each training example to a random 1.5–3 second fragment after applying the existing noise augmentation. The same record and participant labels remain attached. Use AAM for both architectures, with the established cross-session term on Heartprint. The experiments also repeat the original CNN for 20 and 40 epochs on all three splits on Apple MPS.

Adaptive S-norm uses background templates from the first session of each training participant. For each query and enrollment, standardize its cosine score using the 10, 30 or 60 nearest training templates and average the two standardized scores. Blend only scores computed with the same normalization. The validation and test identities are disjoint from the background cohort. [Adaptive S-norm](https://www.isca-archive.org/interspeech_2017/matejka17_interspeech.html)

Select the scoring configuration using validation top-1 or FRR at a target FAR of 1% on clean validation, with EER as the tie-breaker. Freeze the resulting threshold for clean and noise tests. The noise test applies the same band-limited noise at 50% RMS after filtering in each arm. The comparisons reuse the project’s existing splits.

### Encoder and scoring results

Each test result is the mean over the three participant splits. The display includes the fixed two-second baseline and configurations chosen by validation top-1 or FRR. FAR is measured on test at the threshold fitted on clean validation.

| Dataset | Model | Validation selection | Clean top-1 | Clean EER | Test FAR | Test FRR | Noise top-1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Heartprint | Fixed 2 s reference | fixed | 73.4% | 10.0% | 1.0% | 48.8% | 52.5% |
| Heartprint | Frozen CNN with window search | Top-1 | 71.3% | 9.8% | 0.9% | 34.0% | 56.9% |
| Heartprint | Frozen CNN with window search | FRR | 72.5% | 9.8% | 0.8% | 35.6% | 55.8% |
| Heartprint | CNN, 20 epochs | Top-1 | 72.8% | 10.7% | 1.0% | 38.7% | 55.7% |
| Heartprint | CNN, 20 epochs | FRR | 73.0% | 10.6% | 0.9% | 36.7% | 57.0% |
| Heartprint | CNN, 40 epochs | Top-1 | 77.6% | 9.9% | 0.8% | 34.0% | 60.3% |
| Heartprint | CNN, 40 epochs | FRR | 76.9% | 10.3% | 0.7% | 31.6% | 61.5% |
| Heartprint | Frozen CNN with adaptive S-norm | Top-1 | 70.6% | 9.7% | 0.5% | 37.3% | 55.6% |
| Heartprint | Frozen CNN with adaptive S-norm | FRR | 70.9% | 9.7% | 0.7% | 36.1% | 54.6% |
| Heartprint | CNN, 40 epochs with adaptive S-norm | Top-1 | 76.6% | 9.9% | 0.6% | 30.7% | 60.9% |
| Heartprint | CNN, 40 epochs with adaptive S-norm | FRR | 75.4% | 10.0% | 0.7% | 31.3% | 59.8% |
| PTB-XL | Fixed 2 s reference | fixed | 50.2% | 9.6% | 1.0% | 32.8% | 27.8% |
| PTB-XL | Frozen CNN with window search | Top-1 | 51.1% | 9.5% | 1.0% | 29.5% | 32.3% |
| PTB-XL | Frozen CNN with window search | FRR | 51.3% | 9.6% | 1.0% | 29.6% | 32.2% |
| PTB-XL | CNN, 20 epochs | Top-1 | 51.3% | 9.3% | 1.0% | 31.7% | 32.0% |
| PTB-XL | CNN, 20 epochs | FRR | 51.3% | 9.3% | 1.0% | 31.7% | 32.0% |
| PTB-XL | CNN, 40 epochs | Top-1 | 55.6% | 8.5% | 1.0% | 27.2% | 35.8% |
| PTB-XL | CNN, 40 epochs | FRR | 55.6% | 8.5% | 1.0% | 27.2% | 35.8% |
| PTB-XL | Frozen CNN with adaptive S-norm | Top-1 | 52.5% | 9.2% | 1.0% | 26.0% | 31.1% |
| PTB-XL | Frozen CNN with adaptive S-norm | FRR | 51.5% | 9.1% | 1.0% | 27.4% | 31.3% |
| PTB-XL | CNN, 40 epochs with adaptive S-norm | Top-1 | 55.7% | 8.1% | 1.0% | 24.5% | 35.5% |
| PTB-XL | CNN, 40 epochs with adaptive S-norm | FRR | 56.3% | 7.9% | 1.0% | 24.6% | 35.6% |

The architecture screen used the same MPS device and 20 epochs on split 42. The top-1 and FRR columns are from separately selected validation configurations.

| Dataset | Encoder | Best validation top-1 | Lowest validation FRR |
| --- | --- | ---: | ---: |
| Heartprint | CNN | 72.0% | 30.1% |
| Heartprint | CNN with training crops | 66.3% | 37.8% |
| Heartprint | 1D ResNet | 60.1% | 56.5% |
| Heartprint | 1D ResNet with training crops | 52.3% | 52.8% |
| PTB-XL | CNN | 47.0% | 34.8% |
| PTB-XL | CNN with training crops | 48.3% | 37.0% |
| PTB-XL | 1D ResNet | 40.3% | 38.8% |
| PTB-XL | 1D ResNet with training crops | 38.4% | 42.1% |

The 40-epoch CNN improved the clean top-1 result on both datasets. On PTB-XL, adaptive S-norm further reduced test FRR. The ResNet and crop arms were evaluated on the validation screen.

### Reproduce the encoder and score search

Use the prepared directory and whole-record checkpoint for the same split. For Heartprint use `aam_aug_cross_session`. For PTB-XL use `aam_aug`. The output path must be new for each run.

```bash
prepared=runs/final/repeats/heartprint/split-42/prepared
base=runs/session-quality/heartprint/split-42/aam_aug_cross_session
out=runs/encoder-search/heartprint/split-42

python -m ecg.study_encoder_search "$prepared" "$base" --out "$out/frozen.json" --device cpu
python -m ecg.study_encoder_search "$prepared" "$base" --out "$out/cnn-40.json" --train cnn --epochs 40 --device mps
python -m ecg.study_score_norm "$prepared" "$out/cnn-40" --out "$out/adaptive-s-norm-40.json" --device mps
```

For the matched 20-epoch comparison, pass `--train cnn --epochs 20`. For the screen, pass `--train cnn-crops`, `--train resnet` or `--train resnet-crops` with 20 epochs. Trained checkpoints are saved beside their metrics. The window manifests record each source record, split role and sample range. The crop arms also save the actual crops used in each epoch.

The offline demo also passed on both datasets with the split-42, 40-epoch CNN configured for four-second window pooling. The score normalization results use the experimental scorer and its training cohort.

## ECG foundation models

We tested ECGFounder 1-lead (10 s at 500 Hz, 1–30 Hz band-pass and a z-score per window) and HuBERT-ECG Small (5 s at 100 Hz, one channel scaled to [−1, 1]). Each encoder reads windows with a half-window hop and pools them to one vector per recording. HuBERT-ECG was tested on Heartprint because PTB-XL is listed among its pretraining sources. [ECGFounder checkpoint](https://huggingface.co/PKUDigitalHealth/ECGFounder/blob/6edba00d47b9600b04413d0cda4823309fe17002/1_lead_ECGFounder.pth) · [HuBERT-ECG checkpoint](https://huggingface.co/Edoardo-Coppola/hubert-ecg-small/blob/eca1c5a/model.safetensors) · [HuBERT-ECG paper](https://www.medrxiv.org/content/10.1101/2024.11.14.24317328v1.full)

The three splits match the CNN study (42–44). We tested cosine similarity with optional centering on train and adaptive S-norm with 10, 30 or 60 training identities. For HuBERT we tried the last layer and layer 4. We then trained a linear 64-D AAM projection for 40 epochs on Apple MPS. On Heartprint we also paired recordings from different sessions during training. The noisy-training arm added one view per training recording with 20–50% RMS band-limited noise. The original weights stayed frozen.

Top-1 and EER use the configuration selected by validation top-1. Test FRR and FAR use the configuration selected by validation FRR at a target FAR of 1% on clean validation. Noise top-1 uses the same queries and 50% RMS noise as the CNN comparison.

| Dataset | Encoder | Adaptation | Clean top-1 | EER | Test FRR / FAR | Noisy top-1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Heartprint | ECGFounder | Frozen | 57.2% | 14.8% | 61.3% / 0.85% | 12.3% |
| Heartprint | ECGFounder | AAM, clean training | 74.0% | 8.9% | 35.8% / 0.65% | 11.3% |
| Heartprint | ECGFounder | AAM, noisy training | 74.6% | 9.9% | 36.8% / 0.70% | 54.9% |
| Heartprint | HuBERT-ECG | Frozen | 55.4% | 17.0% | 56.0% / 0.91% | 3.2% |
| Heartprint | HuBERT-ECG | AAM, clean training | 70.6% | 10.8% | 41.8% / 0.99% | 4.4% |
| Heartprint | HuBERT-ECG | AAM, noisy training | 72.1% | 10.7% | 38.4% / 0.72% | 45.4% |
| PTB-XL | ECGFounder | Frozen | 33.3% | 16.7% | 49.7% / 1.02% | 3.5% |
| PTB-XL | ECGFounder | AAM, clean training | 32.9% | 16.7% | 47.7% / 1.01% | 5.3% |
| PTB-XL | ECGFounder | AAM, noisy training | 40.7% | 12.7% | 39.2% / 0.98% | 20.4% |

On clean Heartprint, ECGFounder with a projection trained on clean recordings lowered EER from the CNN's 9.9% to 8.9%. At the low-FAR threshold its false rejection rate was higher (35.8% vs. 31.6%). The adapted models still ranked fewer noisy queries correctly than the task-trained CNN.

## Reproduce the final study

Prepare data and seed-42 splits using [README.md](README.md). Run baseline known and unseen fits for Heartprint and PTB-XL and augmented unseen fits for both, placing them in the reference directories documented in [RESULTS.md](RESULTS.md) and [ROBUSTNESS.md](ROBUSTNESS.md).

```bash
study=runs/final
mkdir -p "$study"/{features,learning,transfer,dtw}
for ds in heartprint ptb-xl; do
  for seed in 42 43 44; do
    train_seeds=(42)
    if [ "$seed" = 42 ]; then train_seeds=(42 43 44); fi
    python -m ecg.study_repeats "data/prepared/$ds" --out "$study/repeats/$ds" \
      --split-seed "$seed" --train-seeds "${train_seeds[@]}" --device cpu --epochs 20
  done
  python -m ecg.study_metrics "data/prepared/$ds" "runs/benchmark/$ds" > "$study/$ds-audit.json"
done
for seed in 42 43 44; do
  python -m ecg.study_learning data/prepared/heartprint loss --seed "$seed" --out "$study/learning/loss-$seed.json"
done
python -m ecg.study_summary "$study"
```

In each repeat directory, the split seed, training IDs and training seed are in the manifests and model metadata. Counts and per-run metrics are in the study summary. Its provenance file records SHA-256 fingerprints of the code, prepared inputs and repeat metadata as well as Python and library versions.

```bash
hp=data/prepared/heartprint
ptb=data/prepared/ptb-xl
hp_ref=runs/benchmark/heartprint/unseen
ptb_ref=runs/benchmark/ptb-xl/unseen
python -m ecg.study_features "$hp" --cnn-run "$hp_ref/cnn" --out "$study/features"
python -m ecg.study_matched "$hp" > "$study/heartprint-matched.json"
python -m ecg.study_noise "$hp" data/raw/heartprint "$hp_ref" runs/robustness/heartprint/cnn-aug \
  > "$study/heartprint-noise-placement.json"
python -m ecg.study_noise "$ptb" data/raw/ptb-xl "$ptb_ref" runs/robustness/ptb-xl/cnn-aug \
  > "$study/ptb-xl-annotated-noise.json"
for mode in ssl augment; do
  python -m ecg.study_learning "$hp" "$mode" --out "$study/learning/$mode.json"
done
python -m ecg.study_scalogram "$hp" "$study/repeats/heartprint/split-42/train-42/cnn" \
  --out "$study/learning/cwt.json"
python -m ecg.study_transfer "$hp" "$hp_ref" "$ptb" > "$study/transfer/heartprint-to-ptb-xl.json"
python -m ecg.study_transfer "$ptb" "$ptb_ref" "$hp" > "$study/transfer/ptb-xl-to-heartprint.json"
python -m ecg.study_transfer "$ptb" "$ptb_ref" "$ptb" --ptb-xl-raw data/raw/ptb-xl \
  > "$study/transfer/ptb-xl-to-ptb-xl.json"
for seed in 42 43 44; do
  for method in pca cnn correlation dtw; do
    model=()
    if [[ "$method" == pca || "$method" == cnn ]]; then model=(--model-run "$hp_ref/$method"); fi
    time python -m ecg evaluate "$hp" --protocol unseen --method "$method" "${model[@]}" \
      --out "$study/dtw/$seed/$method" --seed "$seed" --max-participants 10
  done
done
```

For the R-peak check, select one ECG-ID recording per person by input order. Sample 12 from the sorted paths using Python’s random.Random(42).sample. Place matching PhysioNet annotation files in a local directory with the source folder structure. Run the study_peaks module with the prepared directory and that annotation root.
