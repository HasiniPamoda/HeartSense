# HeartSense: project report

> HeartSense is an educational and research application. Its predictions are not medical diagnoses and should not be used to make healthcare decisions.

Every number below comes from the scripts in this project and is saved in `reports/`.

## 1. Summary

A small 1D convolutional network sorts single heartbeats from an ECG into five groups. Tested on random beats from the same people it was trained on, it is right 97.9% of the time. Tested on people it has never seen, that falls to 77.5%. Adding beat timing brings it to 81.3% and raises recall for early beats from the upper heart from 5% to 37%. The gap between the first figure and the others is the main finding: random-beat scores say little about new patients.

The optional second part outlines the left atrium in MRI scans with a small 3D U-Net. It reaches an average Dice score of 0.89 on four test scans.

## 2. Background and problem

An ECG records the heart's electrical activity. Long recordings contain tens of thousands of beats, and the unusual ones can be rare, so software that points to beats worth a second look could save time.

Kachuee, Fazeli and Sarrafzadeh (2018) trained a deep network on single beats from the MIT-BIH Arrhythmia Database and reported 93.4% average accuracy over five classes. Their prepared beats are the Kaggle heartbeat dataset. In that dataset, beats from one person appear in both the training and the test file.

**Task.** Given one beat, predict its group: N (normal), S (supraventricular ectopic), V (ventricular ectopic), F (fusion) or Q (unknown or paced). Missing an abnormal beat is treated as worse than a false alarm, so recall on S, V and F matters more than overall accuracy.

## 3. Data

The MIT-BIH Arrhythmia Database holds 48 half-hour recordings from 47 people, with about 110,000 beats labelled by cardiologists (Moody and Mark, 2001). All 704 downloaded files matched PhysioNet's published checksums.

**The beats were cut from these recordings, not read from the Kaggle CSV files.** The Kaggle files need an account and carry no patient numbers, which rules out a patient-wise test. The same steps were followed instead, and the class counts come out within 6 beats of Kaggle's in every group:

| Group | Beats | Share |
|---|---:|---:|
| N | 90,583 | 82.8% |
| S | 2,780 | 2.5% |
| V | 7,236 | 6.6% |
| F | 803 | 0.7% |
| Q | 8,039 | 7.3% |
| All | 109,441 | |

`--split kaggle` runs the same code on the original CSV files. That path is covered by a test of the file format but has not been run on the real files.

"Normal" is a broad label here. It follows the AAMI grouping and includes left and right bundle branch block beats, so it does not mean a healthy heart.

![Class distribution](../reports/figures/class_distribution.png)

### What the beats look like

![Typical beat per class](../reports/figures/class_comparison.png)

Ventricular beats stay tall for longer: the main wave takes a median 46 ms to fall by half, against 13 ms for normal beats. Supraventricular beats fall as fast as normal ones (11 ms). Their shape alone gives little away, which foreshadows the results.

![Waveform measurements](../reports/figures/waveform_characteristics.png)

![20 normal beats](../reports/figures/twenty_N_beats.png)
![20 ventricular beats](../reports/figures/twenty_V_beats.png)

## 4. Method

### 4.1 Preprocessing

1. Use lead MLII, or the first lead where MLII is missing (recordings 102 and 104).
2. Fill missing values by interpolation and resample from 360 to 125 Hz.
3. Start each beat at the R peak and keep 1.2 times the local median beat spacing.
4. Scale to 0-1 and pad with zeros to 187 samples.

Training and the app call the same function for steps 3 and 4. In the app the R peaks come from a detector in the style of Pan and Tompkins (1985). Against the cardiologists' positions (within 150 ms) it found 99.6% of beats, and 99.5% of its detections were real.

### 4.2 Splits

| Split | How | Purpose |
|---|---|---|
| Beat-wise | Random 80/20 over all beats | Same weakness as the Kaggle files |
| Patient-wise | No person in more than one part | Estimates performance on new people |

The patient-wise split starts from the widely used division by de Chazal et al. (2004), with two changes:

- Recordings 201 and 202 come from the same person, and the original division puts one on each side. Both are in training here.
- The four paced recordings are normally left out. They hold nearly all Q beats, so two are in training and two in testing.

Because of these changes, the scores should not be compared digit for digit with papers using the original division. Five training patients are held back for validation. They have no Q beats and only 29 F beats, so validation says little about those two groups.

### 4.3 Network

| Layer | Output |
|---|---|
| 3 x [Conv1D 32 filters, kernel 5; batch norm; ReLU; max-pool 2; dropout 0.15] | 32 x 23 |
| Dense 64, ReLU, dropout 0.3 | 64 |
| Timing branch, optional: 4 inputs, two dense layers of 16 | 16 |
| Output, softmax | 5 |

The network has 58,181 weights (58,621 with timing) and trains on a laptop processor.

**Why a 1D CNN?** An ECG is a one-dimensional signal whose meaning sits in short local shapes: how steep, wide or tall a wave is. A convolution applies the same small filter along the whole beat, so it finds a shape wherever it occurs and needs few weights. Stacked layers with pooling widen the view from single slopes to whole waves.

### 4.4 Beat timing

An S beat is defined mostly by arriving early. A beat cut out in the Kaggle format has lost the gap before it. The timing model gets four numbers back: the gaps before and after the beat relative to the local rhythm, the change from the previous gap, and the gap relative to the rhythm over several minutes.

A first version fed timing straight in among the 736 shape features. It barely helped (validation S recall 6%), although a simple classifier given timing alone reached 46%. The network was ignoring it. A separate branch fixed this.

### 4.5 Training

AdamW, one-cycle learning rate peaking at 0.003, batch size 256, 15 epochs, seed 42. The epoch with the best validation macro-F1 is kept. Training beats are shifted by up to 3 samples and lightly scaled and noised. Class weights are (1/frequency)^p.

Settings were chosen on validation patients only, two seeds each:

| Timing | Drift filter | Shape dropout | p | Macro-F1 | Recall N / S / V / F |
|---|---|---|---:|---:|---|
| no | no | 0 | 0 | 0.462 | 0.99 / 0.00 / 0.82 / 0.00 |
| no | no | 0 | 0.5 | 0.480 | 0.92 / 0.07 / 0.80 / 0.31 |
| no | no | 0 | 1 | 0.463 | 0.87 / 0.20 / 0.78 / 0.36 |
| no | yes | 0 | 0.5 | 0.488 | 0.95 / 0.10 / 0.82 / 0.12 |
| yes | no | 0 | 0 | 0.488 | 0.99 / 0.07 / 0.84 / 0.00 |
| yes | no | 0 | 0.5 | 0.502 | 0.96 / 0.13 / 0.79 / 0.02 |
| yes | no | 0 | 1 | 0.532 | 0.93 / 0.27 / 0.80 / 0.24 |
| yes | yes | 0 | 0.5 | 0.573 | 0.92 / 0.34 / 0.82 / 0.10 |
| **yes** | **yes** | **0** | **1** | **0.565** | **0.89 / 0.56 / 0.77 / 0.24** |
| yes | yes | 0.3 | 0.5 | 0.547 | 0.89 / 0.36 / 0.72 / 0.17 |
| yes | yes | 0.3 | 1 | 0.555 | 0.94 / 0.33 / 0.82 / 0.09 |

Without class weights the network never finds S or F beats. The two best rows score about the same overall; the bold one was chosen for its better recall on rare groups. The shape-only models use p = 0.5 without the filter, to stay close to the Kaggle format.

![Training curves](../reports/figures/training_patientwise_rhythm.png)

Training loss keeps falling while validation loss does not. The network learns its 20 training recordings quickly, and more epochs would not help. More patients would.

## 5. Results

| Test | Beats | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Beat-wise (same people) | 21,889 | 0.979 | 0.871 | 0.931 | 0.898 |
| Patient-wise, shape only | 51,894 | 0.775 | 0.454 | 0.527 | 0.477 |
| **Patient-wise, with timing (used in the app)** | 51,894 | **0.813** | 0.509 | 0.643 | **0.548** |

Always answering "normal" would score 81.7% accuracy on the patient-wise test beats while finding no abnormal beat at all. That is why accuracy alone is not a useful measure here.

Per group, for the model in the app:

| Group | Precision | Recall | F1 | Test beats |
|---|---:|---:|---:|---:|
| N | 0.962 | 0.820 | 0.886 | 42,417 |
| S | 0.295 | 0.367 | 0.327 | 1,782 |
| V | 0.689 | 0.833 | 0.754 | 3,423 |
| F | 0.031 | 0.220 | 0.054 | 387 |
| Q | 0.569 | 0.974 | 0.718 | 3,885 |

![Confusion matrix](../reports/figures/confusion_patientwise_rhythm.png)

### False negatives and false positives

Counting anything other than N as "flagged":

- **False negatives:** 1,356 of 9,477 abnormal beats were called normal, so sensitivity is 85.7%. Most are S beats (913) that look normal and, in long runs, stop standing out by timing too. In practice these are the costly errors, because nothing prompts a second look.
- **False positives:** 7,620 of 42,417 normal beats were flagged, so specificity is 82.0%. About half of all flags (48%) are false. These cost time and may cause worry.

False alarms are not spread evenly. Three of the 23 test recordings (214, 233 and 219) cause 60% of them. In 214, 1,740 of 2,002 normal beats are called paced; that patient has left bundle branch block, whose wide shape resembles paced beats. So an average score hides that the model works for some people and fails badly for others.

### Confidence is not certainty

![Calibration](../reports/figures/calibration_patientwise_rhythm.png)

When the model says it is at least 90% confident, its average stated confidence is 98%, but it is right 87% of the time. On the beat-wise test the same band is right 99.5% of the time, so overconfidence also stays hidden in a random split. Softmax confidence says how closely a beat matches the training data. It is not the probability that a person has a heart condition, and the app says so next to every result.

## 6. The app

A FastAPI server loads the trained weights and analyses each recording when asked. Nothing on screen is precomputed. Continuous recordings use the timing model. Single beats in the Kaggle layout have no timing, so they use the shape-only patient-wise model.

The five samples are one-minute strips from test patients, picked by the cardiologists' labels and never by model performance. The app compares its answers with those labels openly. Agreement ranges from 73 of 73 beats (steady rhythm) to 13 of 72 (early beats from the upper heart).

Design choices: warm off-white pages with one dark element, the monitor; a typeface made for readability; coral used only for flagged beats, always with a letter or text beside it; no alarming wording; keyboard control of the strip.

## 7. Limitations

- **Few people.** 47 patients, recorded in Boston between 1975 and 1979, with one main lead. The patient-wise test covers 23 recordings, so a single person can move the scores noticeably.
- **Rare groups are unreliable.** F has 387 test beats, nearly all from one patient. Its precision of 3% means an F answer should be ignored.
- **S detection is weak**, and weaker on short uploads, where there is no long baseline to show that the whole strip is fast.
- **One beat at a time.** The model cannot recognise atrial fibrillation, heart attack or any pattern longer than a few beats.
- **One final seed.** The test scores come from a single training run. Validation runs with different seeds varied by up to 0.08 in macro-F1.
- **No clinical validation** of any kind.

## 8. Part 2: heart MRI segmentation

**Data.** Task02_Heart has 20 labelled MRI scans and 10 without labels. All 20 label files were inspected: 320 x 320 pixels and 90 to 130 slices, voxels of 1.25 x 1.25 x 1.37 mm, with two label values, background and left atrium (69 to 146 ml). The file headers describe the slices as axial, but the pictures show sagittal (side) views. This does not affect training, as every scan is stored the same way.

**Why U-Net?** Segmentation must say what something is and exactly where. The contracting half of a U-Net gathers context to recognise the atrium. The expanding half restores detail, and skip connections carry fine edges across. It also learns from few labelled scans (Ronneberger et al., 2015).

**What changed from the MONAI spleen tutorial:**

| Spleen tutorial | Here | Reason |
|---|---|---|
| Fixed CT intensity window | Percentile scaling per scan | MRI has no fixed units |
| Crop to foreground | Removed | MRI background is not a clean zero |
| 1.5 x 1.5 x 2 mm voxels | 2 mm (CPU) or native (GPU) | Different scan spacing and hardware |
| Batch norm | Instance norm | Batches hold only a few patches |
| Dice loss | Dice + cross-entropy | The atrium fills about 0.4% of a scan |
| No augmentation | Small rotation, zoom, contrast, noise | Only 13 training scans |
| Raw output | Largest connected region only | There is one left atrium |

**Network and training.** A residual 3D U-Net with four levels (16 to 128 channels) and 1.2 million weights. Each step sees two 80 x 80 x 80 patches from one scan. Training ran for 200 epochs with AdamW on a two-core processor and took about half an hour. 13 scans were used for training, 3 to choose the best epoch (165, validation Dice 0.889) and 4 for testing. The test scans were scored once.

![MRI training](../reports/figures/mri_training.png)

**Results**, measured on the original scan grid:

| Test scan | Dice | IoU | Precision | Recall | 95% Hausdorff | Mean surface distance | Model volume | Expert volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| la_003 | 0.940 | 0.886 | 0.927 | 0.953 | 2.2 mm | 0.8 mm | 99 ml | 96 ml |
| la_010 | 0.893 | 0.807 | 0.827 | 0.972 | 3.7 mm | 1.5 mm | 95 ml | 81 ml |
| la_019 | 0.828 | 0.707 | 0.942 | 0.739 | 9.3 mm | 2.7 mm | 91 ml | 116 ml |
| la_029 | 0.900 | 0.818 | 0.845 | 0.963 | 3.1 mm | 1.2 mm | 80 ml | 70 ml |
| **Mean** | **0.890** | **0.805** | **0.885** | **0.907** | **4.6 mm** | **1.6 mm** | | |

![Test scans](../reports/figures/mri_test_scans.png)

The errors go both ways. In la_010 and la_029 the model draws the atrium 14 to 18% too large; in la_019 it misses a quarter of it. The average volumes nearly match (91 ml against 91 ml), but only because these errors cancel out. The volume for a single scan can be off by about a fifth.

**Limits.** Four test scans from one hospital are too few for a firm estimate, and one scan moves the mean by several points. Working at 2 mm loses fine detail that the 1.25 mm scans contain. The app shows la_003, la_010 and la_029, which were picked before training; the weakest test scan, la_019, is not among them.

## 9. Future improvements

1. Train on more patients, for example the St Petersburg INCART and MIT-BIH Supraventricular databases, then test on one of them left out entirely.
2. Give the network several beats in a row instead of four summary numbers.
3. Recalibrate confidence on held-out patients.
4. Report averages per patient, with ranges over several seeds.
5. Train the MRI model at full resolution on a GPU with cross-validation.

## References

- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 51(7):1196-1206, 2004.
- Kachuee M, Fazeli S, Sarrafzadeh M. ECG Heartbeat Classification: A Deep Transferable Representation. 2018. https://arxiv.org/abs/1805.00794
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol* 20(3):45-50, 2001. https://physionet.org/content/mitdb/1.0.0/
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Trans Biomed Eng* 32(3):230-236, 1985.
- Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. 2015. https://arxiv.org/abs/1505.04597
- Simpson AL et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. 2019. https://arxiv.org/abs/1902.09063
