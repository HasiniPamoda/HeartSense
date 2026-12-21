# HeartSense model card

A summary of the two models in HeartSense: what they are for, what they learned from, and how well they work. Method and full results are in the [project report](REPORT.md).

> HeartSense is an educational and research application. Its predictions are not medical diagnoses and should not be used to make healthcare decisions.

## ECG heartbeat classifier

| | |
|---|---|
| Model | 1D convolutional network with a beat-timing branch, 58,781 weights (`models/ecg_wide`) |
| Input | One heartbeat at 125 Hz: 0.5 s before to 1 s after its R peak, next to the median of about 100 neighbouring beats from the same recording, plus four timing numbers |
| Output | Probabilities for five AAMI groups: N normal, S supraventricular ectopic, V ventricular ectopic, F fusion, Q unknown or paced |
| Training data | MIT-BIH Arrhythmia Database (20 recordings) and MIT-BIH Supraventricular Arrhythmia Database (62 recordings), PhysioNet |
| Test data | 23 other MIT-BIH recordings, and all 75 recordings of the St Petersburg INCART database, used only for testing |
| Framework | PyTorch |

### Intended use

- Learning how ECG beats differ and how machine learning classifies them
- Research and teaching demonstrations, including how to test on unseen patients
- Portfolio and education

### Not intended for

- Diagnosis, screening or any decision about a person's care
- Detecting rhythm problems that need a longer view, such as atrial fibrillation or a heart attack
- ECGs from leads, devices or sampling setups far from the training data, without new testing

### Results on people the model never saw

Averages of five training runs (range in brackets).

| | MIT-BIH test patients | INCART |
|---|---|---|
| Abnormal beats flagged | 82.9% (80.3 to 86.6) | 94.3% (93.9 to 94.5) |
| Flags that are right | 87.7% (83.3 to 91.1) | 89.0% (85.7 to 91.2) |
| Normal beats left alone | 97.3% | 98.3% |
| Accuracy | 93.9% | 96.7% |

Per-group results, patient-level confidence intervals and a comparison with published studies are in report sections 6.3 to 6.7.

### Known weaknesses

- **Fusion (F) beats are rarely recognised.** There were few to learn from.
- **Early (S) beats:** about two in three S answers are wrong. People whose beats are mostly S beats may be misread, because the model compares each beat with the person's usual beat.
- **Confidence is not certainty.** The probability says how closely a beat matches the training data, not how likely a heart condition is.
- **Narrow data.** Recordings come from a small number of people, mostly lead II, and mostly decades old.

## Left atrium segmentation

| | |
|---|---|
| Model | Residual 3D U-Net, four levels, 1.2 million weights (`models/mri_unet`) |
| Input | A 3D heart MRI, resampled to 2 mm voxels |
| Output | Probability of left atrium for every voxel, and its volume |
| Data | Medical Segmentation Decathlon, Task02_Heart: 20 expert-labelled MRI scans from one hospital |
| Framework | PyTorch and MONAI |

### Intended use

- Showing how 3D medical image segmentation works
- Measuring the left atrium in scans similar to the training data, for learning and research

### Not intended for

- Clinical measurement or treatment planning
- Other MRI types, other organs, CT scans or single 2D images

### Results

Five-fold cross-validation, with every scan tested once by a model that never saw it: average Dice score **0.91** (range 0.84 to 0.94), volume within 7% of the expert's on average.

### Known weaknesses

- All scans come from one hospital and one type of MRI. The app warns when an uploaded scan looks unsuitable, but this check is not proof of a correct outline.
- Working at 2 mm loses fine detail that the original 1.25 mm scans contain.
- An uploaded scan has no expert outline, so its result cannot be scored.

## Data licences

MIT-BIH, MIT-BIH Supraventricular and INCART: Open Data Commons Attribution License v1.0, via PhysioNet. Task02_Heart: CC BY-SA 4.0, King's College London, via the Medical Segmentation Decathlon.
