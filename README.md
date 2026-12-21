# HeartSense

[![Tests](https://github.com/HasiniPamoda/HeartSense/actions/workflows/tests.yml/badge.svg)](https://github.com/HasiniPamoda/HeartSense/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![MONAI](https://img.shields.io/badge/MONAI-1.4%2B-1F3350)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)

Explore heartbeats and heart scans with machine learning.

HeartSense is a web app backed by two trained deep learning models:

- **ECG analysis.** A 1D convolutional network sorts every heartbeat in a recording into five groups and shows them on a monitor-style strip you can play, zoom and click.
- **Heart MRI.** A 3D U-Net outlines the left atrium in MRI scans, measures its volume, and accepts your own scans as uploads.

The two parts are two views of the same heart. The ECG shows how its electrical signal behaves beat by beat, and the MRI shows its structure. Doctors often weigh both: irregular rhythms such as atrial fibrillation tend to go together with an enlarged left atrium.

![The ECG monitor](docs/images/monitor.png)

## Highlights

- Trained on nearly 194,000 heartbeats labelled by experts, from two public databases
- Compares each beat with the same person's own usual beat, so it adapts to how different healthy hearts look
- Tested on recordings kept out of training, including a separate database from another country
- Finds heartbeats by itself in uploaded CSV files
- Explains every result in plain language, with the model's confidence
- Shows why each beat got its answer: where the model looked, and whether the beat's timing mattered
- Measures the left atrium's volume from a 3D MRI in under a minute, on uploaded scans too, and warns when a scan looks unlike the ones it learned from
- Benchmarked against simpler models and published studies, with confidence intervals per patient
- Runs on an ordinary laptop, with no GPU needed for the app

## Results

All figures come from recordings or scans the models never saw in training.

| ECG test data | Abnormal beats flagged | Flags that are right | Accuracy |
|---|---|---|---|
| INCART, 75 recordings, 175,735 beats | 94.3% | 89.0% | 96.7% |
| MIT-BIH, 23 recordings, 51,879 beats | 82.9% | 87.7% | 93.9% |

| Heart MRI test | Result |
|---|---|
| All 20 labelled scans, 5-fold cross-validation | 0.91 average Dice score |

ECG figures are averages of five training runs. "Abnormal beats flagged" is sensitivity, and "Flags that are right" is precision. The method and full evaluation are in the [project report](docs/REPORT.md), and a summary of each model in the [model card](docs/MODEL_CARD.md).

![Left atrium segmentation](docs/images/mri.png)

## Built with

Python, PyTorch, MONAI, FastAPI, NumPy, SciPy, pandas, scikit-learn, and plain HTML, CSS and JavaScript.

## Start the app

You need Python 3.11 or newer. In a terminal, inside this folder:

```
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-mri.txt     # only for the heart MRI page
python -m heartsense.web
```

Your browser opens at http://127.0.0.1:8000. Trained models, sample recordings and sample scans are included, so no dataset is needed. Press Ctrl+C in the terminal to stop. If port 8000 is busy, add `--port 8010`.

No GPU is needed for Part 1.

## Train it yourself

1. Download the [MIT-BIH recordings](https://physionet.org/content/mitdb/get-zip/1.0.0/) (73.5 MB) and put the zip in `data/raw`, still zipped.
2. Run:

```
python -m heartsense.ecg.data                                  # cut 48 recordings into labelled beats
python -m heartsense.ecg.eda                                   # exploratory figures
python -m heartsense.ecg.train    --split patientwise --rhythm # first model, with beat timing
python -m heartsense.ecg.evaluate --model patientwise_rhythm
python -m heartsense.ecg.train    --split patientwise          # beat shape only
python -m heartsense.ecg.evaluate --model patientwise
python -m heartsense.ecg.train    --split beatwise             # random split, as Kaggle does it
python -m heartsense.ecg.evaluate --model beatwise
python -m heartsense.ecg.samples                               # sample recordings for the app
```

**The model in the app** is trained on two databases and tested on a third:

1. Download the [supraventricular database](https://physionet.org/content/svdb/get-zip/1.0.0/) (52 MB) and unzip its `.dat`, `.hea` and `.atr` files into `data/raw/svdb`.
2. Download [INCART](https://physionet.org/content/incartdb/get-zip/1.0.0/) (564 MB) and unzip the same kinds of files into `data/raw/incartdb`.
3. Run:

```
python -m heartsense.ecg.wide compare      # choose settings on validation patients
python -m heartsense.ecg.seeds             # five runs of the first model, for comparison
python -m heartsense.ecg.wide final        # five runs, both tests, and the model for the app
python -m heartsense.ecg.pipeline_test     # the app's whole chain, including its beat finder
python -m heartsense.ecg.baselines         # simpler models on the same tests
python -m heartsense.ecg.patients          # per-patient results and confidence intervals
python -m heartsense.ecg.explain           # check that the explanations point at what matters
```

`python -m heartsense.ecg.compare` repeats the comparison of settings on the validation patients.

**Using the Kaggle CSV files.** Put `mitbih_train.csv` and `mitbih_test.csv` from the [Kaggle heartbeat dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) in `data/raw`, then use `--split kaggle` and `--model kaggle`.

**Heart MRI.** Put `Task02_Heart.tar` ([435 MB](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar)) in `data/raw`, then:

```
python -m heartsense.mri.data          # check sizes, spacing and labels first
python -m heartsense.mri.train         # about 30 minutes without a GPU; --resume continues a stopped run
python -m heartsense.mri.evaluate
python -m heartsense.mri.crossval      # every scan tested once by a model that never saw it
```

## ECG files you can upload

| Layout | What it looks like |
|---|---|
| Continuous recording | One row per moment, a voltage column and ideally a time column in seconds. 5 seconds to 30 minutes. Without a time column, type in the samples per second. |
| Separate beats | One heartbeat per row, 187 values, optionally the class number as a 188th. This is the Kaggle layout. |

The upload panel offers an example of each. Files stay in memory on your computer and are gone when the app stops.

## What is where

```
configs/            settings for both parts, including which patients are in which split
heartsense/ecg/     data, preprocess, rpeaks (beat finder), eda, model, train, evaluate,
                    compare, seeds, wide (the app's model), pipeline_test, predict,
                    upload (reading people's files), samples
heartsense/mri/     data, pipeline (transforms and U-Net), train, metrics, evaluate, render, api
heartsense/web/     server and the pages in static/ (wording is all in static/text.js)
models/             trained weights with the preprocessing settings they need
reports/            test results as JSON, and figures
samples/            recordings and scans shown in the app
tests/              python -m pytest
                    (python -m heartsense.web.check lists any library that will not load)
```

## Data and credits

- MIT-BIH Arrhythmia Database: Moody GB, Mark RG. *IEEE Eng Med Biol* 20(3):45-50, 2001. [PhysioNet](https://physionet.org/content/mitdb/1.0.0/), Open Data Commons Attribution License v1.0. Files in `samples/ecg` are excerpts, resampled to 125 Hz.
- MIT-BIH Supraventricular Arrhythmia Database and St Petersburg INCART Database, via PhysioNet, Open Data Commons Attribution License v1.0.
- Medical Segmentation Decathlon, Task02_Heart: [Simpson et al., 2019](https://arxiv.org/abs/1902.09063), data from King's College London, CC BY-SA 4.0. The scans in `samples/mri` are unchanged copies and keep that licence.
- The MRI pipeline started from the [MONAI spleen tutorial](https://github.com/Project-MONAI/tutorials/blob/main/3d_segmentation/spleen_segmentation_3d.ipynb) (Apache 2.0).
- Typeface: Atkinson Hyperlegible Next, Braille Institute, SIL Open Font License.

## Disclaimer

HeartSense is an educational and research application. Its predictions are not medical diagnoses and should not be used to make healthcare decisions.
