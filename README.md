# ECG as a Biometric Signature

AIE 3005 Signal Analysis and Representation project by Aleksei Shcherbakov, Elizaveta Kostromina and Artem Sokolov. We test whether a one-lead ECG can identify or verify a person across recording sessions. In the main tests, training, validation and test contain different people. The first session enrolls each person and later sessions supply the queries.

- [Final report](ECG_Final_Project_Report.ipynb)
- [Experiment notebook](ECG_Biometrics.ipynb)
- [Course poster](poster/Poster.pptx)
- [Live demo source](live%20demo/)

## Main results

The 40-epoch CNN with additive angular margin (AAM) had the highest identification accuracy on both datasets. These are averages over participant splits 42–44.

| Dataset | Clean top-1 | Clean EER | Test FRR | Test FAR | Noisy top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heartprint | **77.6%** | 9.9% | 31.6% | 0.71% | **60.3%** |
| PTB-XL | **56.3%** | 7.9% | 24.6% | 1.01% | **35.6%** |

Top-1 ranks the gallery. EER summarizes verification across thresholds. FAR and FRR use a threshold selected at 1% FAR on validation. The noisy queries have added band-limited noise at 50% RMS. ECGFounder with a projection trained on clean recordings reached **8.9% EER** on Heartprint with **35.8% FRR** at **0.65% FAR**. HuBERT-ECG was tested on Heartprint only because its pretraining included PTB-XL.

![Poster results table comparing spectral features, CNN and ECG foundation models](assets/results.png)

![Poster excerpt showing an enrollment ECG and two comparison recordings](assets/poster-introduction.png)

## Run the notebook

Install the package in the Python environment used by Jupyter. We used Python 3.12.

```sh
python -m pip install -e '.[neural,notebook,test]'
```

| Dataset | Prepared recordings | People with multiple sessions or days |
| --- | ---: | ---: |
| [Heartprint v3](https://doi.org/10.6084/m9.figshare.20105354.v3) | 1,400 | 197 |
| [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | 5,041 | 2,042 |
| [ECG-ID v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/) | 309 | 20 |

The notebook reads `data/prepared/<dataset>/records.csv` and `signals.npz`. To prepare locally extracted datasets, run this in Jupyter from the project root. For PTB-XL, keep `ptbxl_database.csv` and the `records100/` files. Supplementary acquisition and lead tests use the original files in `data/raw/`.

```python
from pathlib import Path
from ecg.preprocess import prepare

for dataset in ("heartprint", "ptb-xl", "ecg-id"):
    prepare(dataset, Path("data/raw") / dataset, Path("data/prepared") / dataset)
```

Open the experiment notebook and select **Run All** for training and the full comparison. The first cell sets epochs, device and any local foundation-model paths. The optional HuBERT-ECG comparison also needs `transformers` and `safetensors`. Each full run writes to a new directory in `runs/notebook/`.

**Submitted weights.** The course archive contains all six 40-epoch CNN + AAM checkpoints under `weights/`. With the prepared Heartprint and PTB-XL datasets in place, run only **Evaluate the submitted CNN + AAM checkpoints** in the experiment notebook. It uses the original splits and validation scoring choices, and prints test results by split and on average. The datasets are distributed by their original sources.

## Live demo

The AD8232 and ESP prototype streams ECG samples to a browser. The demo can save raw CSVs, enroll recordings locally and compare a new ECG with the gallery. Hardware and software setup is in Appendix C of the [report](ECG_Final_Project_Report.ipynb).

![AD8232 and ESP prototype used for the live demo](assets/prototype.jpg)
