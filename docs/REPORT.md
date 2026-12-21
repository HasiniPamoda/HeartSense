# HeartSense: project report

> HeartSense is an educational and research application. Its predictions are not medical diagnoses and should not be used to make healthcare decisions.

Every number below comes from the scripts in this project and is saved in `reports/`.

## 1. Summary

HeartSense sorts single heartbeats from an ECG into five groups. The work went through two rounds.

| Model | Tested on | Accuracy | Right when it flags a beat |
|---|---|---:|---:|
| First model | Random beats, same people as in training | 97.9% | 93% |
| First model | 23 recordings of people it never saw | 77.2% | about half |
| **Second model (in the app)** | The same 23 recordings | **93.9%** | **88%** |
| **Second model (in the app)** | INCART: 75 recordings, another country and equipment | **96.7%** | **89%** |

The last three rows are averages over five training runs. Always answering "normal" would score 81.7% and 87.4% on those two test sets.

Two lessons stand out. Testing on random beats hides failure on new patients almost completely. And what fixed the failure was not a bigger network, but more patients and showing the model each beat beside the same person's usual beat.

The optional second part outlines the left atrium in MRI scans with a small 3D U-Net. It reaches an average Dice score of 0.89 on four test scans, and 0.91 when every labelled scan is tested in five-fold cross-validation.

## 2. Background and problem

An ECG records the heart's electrical activity. Long recordings contain tens of thousands of beats, and the unusual ones can be rare, so software that points to beats worth a second look could save time.

Kachuee, Fazeli and Sarrafzadeh (2018) trained a deep network on single beats from the MIT-BIH Arrhythmia Database and reported 93.4% average accuracy over five classes. Their prepared beats are the Kaggle heartbeat dataset. In that dataset, beats from one person appear in both the training and the test file.

**Task.** Given one beat, predict its group: N (normal), S (supraventricular ectopic), V (ventricular ectopic), F (fusion) or Q (unknown or paced). Missing an abnormal beat is treated as worse than a false alarm, so recall on S, V and F matters more than overall accuracy.

## 3. Data

Three public ECG databases are used, all from PhysioNet. Every downloaded file used here matched its published checksum.

| Database | Recordings | Beats used | Role |
|---|---:|---:|---|
| MIT-BIH Arrhythmia | 48 | 109,405 | Training, validation, testing |
| MIT-BIH Supraventricular Arrhythmia | 78 | 184,433 | Training (62) and validation (16), second model only |
| St Petersburg INCART, lead II | 75 | 175,735 | Testing only, second model only |

The rest of this section describes the main database.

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

## 5. Results of the first model

| Test | Beats | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Beat-wise (same people) | 21,889 | 0.979 | 0.871 | 0.931 | 0.898 |
| Patient-wise, shape only | 51,894 | 0.775 | 0.454 | 0.527 | 0.477 |
| Patient-wise, with timing | 51,894 | 0.813 | 0.509 | 0.643 | 0.548 |

Always answering "normal" would score 81.7% accuracy on the patient-wise test beats while finding no abnormal beat at all. That is why accuracy alone is not a useful measure here.

Per group, for the model with timing:

| Group | Precision | Recall | F1 | Test beats |
|---|---:|---:|---:|---:|
| N | 0.962 | 0.820 | 0.886 | 42,417 |
| S | 0.295 | 0.367 | 0.327 | 1,782 |
| V | 0.689 | 0.833 | 0.754 | 3,423 |
| F | 0.031 | 0.220 | 0.054 | 387 |
| Q | 0.569 | 0.974 | 0.718 | 3,885 |

![Confusion matrix](../reports/figures/confusion_patientwise_rhythm.png)

**This run was lucky.** These scores are for one training run with the seed fixed in advance (42). Four more runs showed it to be the best of five:

| Patient-wise, with timing | Average of 5 | Lowest | Highest |
|---|---:|---:|---:|
| Accuracy | 0.772 | 0.735 | 0.813 |
| Macro-F1 | 0.539 | 0.523 | 0.548 |
| Recall for S | 0.331 | 0.256 | 0.375 |

The averages are the fair figures to quote. The second model is reported over five runs from the start.

### False negatives and false positives

Counting anything other than N as "flagged":

- **False negatives:** 1,356 of 9,477 abnormal beats were called normal, so sensitivity is 85.7%. Most are S beats (913) that look normal and, in long runs, stop standing out by timing too. In practice these are the costly errors, because nothing prompts a second look.
- **False positives:** 7,620 of 42,417 normal beats were flagged, so specificity is 82.0%. About half of all flags (48%) are false. These cost time and may cause worry.

False alarms are not spread evenly. Three of the 23 test recordings (214, 233 and 219) cause 60% of them. In 214, 1,740 of 2,002 normal beats are called paced; that patient has left bundle branch block, whose wide shape resembles paced beats. So an average score hides that the model works for some people and fails badly for others.

### Confidence is not certainty

![Calibration](../reports/figures/calibration_patientwise_rhythm.png)

When the model says it is at least 90% confident, its average stated confidence is 98%, but it is right 87% of the time. On the beat-wise test the same band is right 99.5% of the time, so overconfidence also stays hidden in a random split. Softmax confidence says how closely a beat matches the training data. It is not the probability that a person has a heart condition, and the app says so next to every result.

Temperature scaling fitted on the validation patients was tried as a remedy. It barely helped: the average calibration error went from 0.123 to 0.117, and for seed 42 it got worse. It was not adopted.

## 6. The second model

### 6.1 What changed

The errors above pointed at two causes: too few patients, and people whose normal beats look unusual.

1. **A second training database.** It adds 62 recordings and roughly ten thousand S beats, the group the first model missed most.
2. **The person's own usual beat as a reference.** The network gets two channels of 187 samples: the beat, from 0.5 s before to 1 s after the R peak, and the median of about 100 neighbouring beats from the same person. A wide beat is normal for someone whose beats are all wide.

The architecture is otherwise the one in section 4.3, timing branch included, with 58,781 weights. The single-beat input of the first model is kept for uploads in the Kaggle layout, which carry no neighbours.

### 6.2 Choosing the setting

Five settings, two seeds each, scored on validation patients from both databases:

| Input | Databases | Weight power | Macro-F1, two seeds | Recall N / S / V |
|---|---|---:|---|---|
| Single beat + timing | one | 1 | 0.404, 0.390 | 0.87 / 0.40 / 0.82 |
| Single beat + timing | two | 1 | 0.477, 0.486 | 0.91 / 0.76 / 0.81 |
| With usual beat | one | 1 | 0.438, 0.419 | 0.94 / 0.40 / 0.86 |
| With usual beat | two | 1 | 0.524, 0.513 | 0.97 / 0.61 / 0.93 |
| **With usual beat** | **two** | **0.5** | **0.535, 0.533** | **0.98 / 0.59 / 0.91** |

These scores are lower than those in section 4.5 because the validation patients are different and include a handful of Q beats that no model finds. Each change helps alone, and they add up.

### 6.3 Results

INCART was opened once, after the setting was frozen. Averages of five runs, range in brackets:

| | MIT-BIH test patients | INCART |
|---|---|---|
| Beats | 51,879 | 175,735 |
| Accuracy | 0.939 (0.936-0.943) | 0.967 (0.962-0.972) |
| Macro-F1 | 0.637 (0.627-0.652) | 0.512 (0.497-0.519) |
| Abnormal beats flagged (sensitivity) | 0.829 (0.803-0.866) | 0.943 (0.939-0.945) |
| Normal beats left alone (specificity) | 0.973 (0.961-0.982) | 0.983 (0.977-0.987) |
| Flags that are right | 0.877 (0.833-0.911) | 0.890 (0.857-0.912) |
| Recall N | 0.973 | 0.983 |
| Recall S | 0.296 (0.195-0.451) | 0.935 (0.907-0.968) |
| Recall V | 0.941 (0.917-0.955) | 0.853 (0.830-0.903) |
| Recall F | 0.019 (0.000-0.049) | 0.227 (0.146-0.283) |
| Recall Q | 0.951 (0.923-0.966) | 0 (only 6 beats) |
| Calibration error | 0.029 | 0.007 |

Macro-F1 on INCART counts the six-beat Q group as a full fifth of the score, which pulls it down.

![Five runs](../reports/figures/five_runs.png)
![MIT-BIH test](../reports/figures/confusion_wide_mitbih.png)
![INCART](../reports/figures/confusion_wide_incart.png)

**What improved.** False alarms on the MIT-BIH test fell from 7,620 to 940 for seed 42. The stated confidence is now close to the truth.

**What did not.**

- **S beats on the MIT-BIH test: about 30%, no better than before.** Recording 232 explains most of it. It holds 1,382 of the 1,782 S beats, and 78% of that person's beats are S. With the usual beat as reference, an early beat looks ordinary for them, and only 200 were found. Among the other patients the app's model finds 292 of 400 (73%). This is a real weakness of comparing people with themselves.
- **Precision for S is about 37%.** Roughly two of three S answers are wrong.
- **Fusion beats are almost never found.** The second database has only 23 of them.
- **Slightly fewer abnormal beats are flagged on the MIT-BIH test** (83% against 86%), in exchange for far fewer false alarms.

### 6.4 The whole chain

All scores so far start from beat positions marked by cardiologists. The app must find beats itself. Scored end to end on the MIT-BIH test patients, with missed beats counted as errors:

| Recording length | Accuracy | Macro-F1 | Sensitivity |
|---|---:|---:|---:|
| Marked positions, for comparison | 0.940 | 0.630 | 0.819 |
| Half-hour recordings | 0.937 | 0.627 | 0.814 |
| Five-minute pieces | 0.937 | 0.628 | 0.814 |
| One-minute pieces | 0.936 | 0.623 | 0.810 |

The beat finder missed 137 of 51,879 beats and invented 70, so it costs little. Short uploads cost little too.

### 6.5 What each part adds

Simpler models were trained on the same recordings (seed 42) and tested once on the same beats. Se is sensitivity (share found) and +P is positive predictivity (share of answers that were right), in percent, as ECG studies usually report them.

| Model | MIT-BIH macro-F1 | S Se / +P | V Se / +P | INCART macro-F1 | S Se / +P | V Se / +P |
|---|---:|---:|---:|---:|---:|---:|
| Always normal | 0.18 | 0 / 0 | 0 / 0 | 0.19 | 0 / 0 | 0 / 0 |
| Timing only | 0.38 | 10 / 9 | 66 / 62 | 0.41 | 58 / 18 | 74 / 86 |
| Shape only | 0.56 | 24 / 23 | 82 / 85 | 0.42 | 58 / 17 | 76 / 95 |
| Shape + timing | 0.58 | 20 / 26 | 88 / 92 | 0.47 | 89 / 34 | 79 / 97 |
| Final model | 0.63 | 28 / 36 | 92 / 92 | 0.50 | 93 / 34 | 83 / 94 |

"Always normal" shows what accuracy alone is worth here. Timing alone already finds many V beats; the beat's shape adds most; timing and the person's usual beat each add more on top. The final model is the best or close to it on every measure except S sensitivity on MIT-BIH, which section 6.3 explains.

### 6.6 How this compares with published work

Studies that also test on patients kept out of training, using the de Chazal division of MIT-BIH, report the following (percent, as collected by Garcia et al., 2017):

| Study | S Se | S +P | V Se | V +P |
|---|---:|---:|---:|---:|
| de Chazal et al., 2004 | 76 | 38 | 77 | 82 |
| Llamedo and Martínez, 2011 | 77 | 39 | 81 | 87 |
| Mar et al., 2011 | 83 | 33 | 86 | 75 |
| Ye et al., 2012 | 60 | 53 | 81 | 63 |
| Lin and Yang, 2014 | 81 | 31 | 86 | 73 |
| Huang et al., 2014 | 91 | 42 | 94 | 91 |
| Garcia et al., 2017 | 62 | 53 | 87 | 59 |
| **HeartSense, MIT-BIH test patients** | **28** | **36** | **92** | **92** |
| **HeartSense, INCART** | **93** | **34** | **83** | **94** |

The comparison is approximate. HeartSense's test set differs slightly (recording 202 is in training, and two paced recordings are in testing), and its model also learned from a second database. With that said, ventricular beats are found about as well as by the best of these methods, with similar or fewer false alarms. S beats on MIT-BIH are found far less often, almost entirely because of recording 232 (section 6.3); on INCART, from other people and equipment, S sensitivity is high.

### 6.7 Uncertainty: patients, not beats

Beats from one person are not independent, so 95% confidence intervals were made by resampling whole patients 2,000 times (23 people in the MIT-BIH test set, 32 in INCART; recordings of the same person were kept together). App model, seed 42:

| | MIT-BIH test patients | INCART |
|---|---|---|
| Accuracy | 0.940 (0.885 to 0.979) | 0.964 (0.947 to 0.978) |
| Macro-F1 | 0.630 (0.446 to 0.687) | 0.497 (0.412 to 0.559) |
| Abnormal beats flagged | 0.819 (0.574 to 0.981) | 0.943 (0.869 to 0.984) |
| Normal beats left alone | 0.978 (0.952 to 0.996) | 0.983 (0.973 to 0.990) |
| Flags that are right | 0.892 (0.709 to 0.979) | 0.888 (0.835 to 0.930) |
| S found (Se) | 0.276 (0.167 to 0.833) | 0.928 (0.781 to 0.982) |
| S answers right (+P) | 0.359 (0.099 to 0.725) | 0.335 (0.057 to 0.611) |
| V found (Se) | 0.917 (0.780 to 0.978) | 0.831 (0.734 to 0.902) |
| V answers right (+P) | 0.924 (0.801 to 0.972) | 0.943 (0.905 to 0.975) |

The intervals are wide, above all for S beats, because a few people hold most of them. With 23 to 32 people per test set, differences of a few points between models should not be over-read. The per-person results are in `reports/ecg_patients.json`.

### 6.8 Explaining an answer

For any beat, the Results page shows two things:

1. **Where the model looked.** Grad-CAM (Selvaraju et al., 2017) on the last convolutional block, stretched over the 1.5 s window, shades the parts of the beat that pushed the model towards its answer.
2. **Whether timing mattered.** The same beat is scored again as if it had arrived exactly on time. For early (S) beats this often drops the confidence from over 70% to almost nothing.

Grad-CAM can highlight things that don't matter, so it was checked with a deletion test on 2,000 flagged test beats. Replacing the most highlighted fifth of each beat with the person's usual beat lowered the model's confidence by 8.5 points on average, against 3.8 points for a random fifth. The highlighting points at parts that matter, though not overwhelmingly. Timing changed the answer's confidence by more than 15 points for 39% of flagged beats.

## 7. The app

A FastAPI server loads the trained weights and analyses each recording when asked. Nothing on screen is precomputed. Continuous recordings use the second model (seed 42, fixed in advance, not the best of the five). Separate beats in the Kaggle layout use the shape-only model from section 5, which is much weaker.

The five samples are one-minute strips from test patients, picked by the cardiologists' labels and never by model performance. The app compares its answers with those labels openly. Agreement is 73 of 73 beats (steady rhythm), 101 of 102 (extra beats), 69 of 70 (pacemaker), 70 of 109 (mixed shapes, mostly fusion beats) and 11 of 72 (early beats, from recording 232).

Design choices: warm off-white pages with one dark element, the monitor; a typeface made for readability; coral used only for flagged beats, always with a letter or text beside it; no alarming wording; keyboard control of the strip. The monitor replays a recording that has already been analysed. It does not process a live signal.

The Heart MRI page also accepts uploads: a single 3D scan as a .nii or .nii.gz file. The app checks the file and explains what is wrong with pictures, DICOM slices, time series and flat or damaged files. An upload has no expert outline, so the page shows the measured volume but no accuracy score, and says plainly that the volume is not a medical result. On la_001, one of the ten scans in the dataset that were never labelled or used in training, it took about five seconds and measured 100 ml.

Two safeguards protect uploads. A scan stored with a different axis order is turned to match the training scans first; in a test, the same scan saved two ways gave the same volume. And the app warns when the model looks unsure. On all 21 suitable scans checked, at most 27% of the outline fell in the doubtful 0.2 to 0.8 probability band, the outline formed one connected region, and volumes were 69 to 139 ml. Rotated, scrambled or noise-only volumes went far outside this (60% to over 1,000% doubtful, scattered regions, or nothing found). The warning appears above 40% doubtful, below 90% connected, or outside 30 to 250 ml. A heavily noised but otherwise normal scan passed, and its outline was still sensible.

## 8. Limitations

- **The MIT-BIH test patients were not fully untouched.** Early in development an unfinished model was scored on them to check the code, and the first model's errors on them motivated the second. All settings were still chosen on validation patients. INCART had no such exposure, which makes it the cleaner test.
- **Fusion answers should be ignored**, and S answers treated as prompts to look rather than findings.
- **People with mostly abnormal beats** may be misread, because abnormal becomes their reference.
- **One beat and its neighbours.** The model cannot recognise atrial fibrillation, heart attack or other patterns that need a longer view.
- **One lead at a time**, mostly similar to lead II. Other sensor positions are untested.
- **Independence of people.** PhysioNet does not say whether anyone appears in both MIT-BIH databases. INCART is separate.
- **No clinical validation** of any kind.

## 9. Part 2: heart MRI segmentation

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

**Network and training.** A residual 3D U-Net with four levels (16 to 128 channels) and 1.2 million weights. Each step sees two 80 x 80 x 80 patches from one scan. Training ran for 200 epochs with AdamW on a two-core processor and took about half an hour. 13 scans were used for training, 3 to choose the best epoch (165, validation Dice 0.889) and 4 for testing. The final model was scored once on the test scans. One of them, la_003, had earlier been used to check the code with a throwaway model.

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

**Cross-validation.** To get a firmer estimate than four scans allow, the 20 labelled scans were split into five groups of four. Five models were trained from scratch, each on 16 scans for 200 epochs, and each tested on the four it never saw. No epoch or setting was chosen using the held-out scans: every fold used its final weights. This took about six hours on a two-core processor.

| Scan | Fold | Dice | 95% Hausdorff | Model volume | Expert volume |
|---|---:|---:|---:|---:|---:|
| la_003 | 5 | 0.944 | 2.2 mm | 96 ml | 96 ml |
| la_004 | 3 | 0.904 | 4.6 mm | 124 ml | 125 ml |
| la_005 | 5 | 0.915 | 3.8 mm | 121 ml | 125 ml |
| la_007 | 4 | 0.917 | 3.5 mm | 108 ml | 119 ml |
| la_009 | 1 | 0.837 | 6.0 mm | 103 ml | 101 ml |
| la_010 | 2 | 0.898 | 3.8 mm | 93 ml | 81 ml |
| la_011 | 2 | 0.905 | 4.6 mm | 130 ml | 125 ml |
| la_014 | 4 | 0.900 | 6.1 mm | 125 ml | 146 ml |
| la_016 | 5 | 0.926 | 3.9 mm | 100 ml | 103 ml |
| la_017 | 2 | 0.920 | 3.3 mm | 77 ml | 81 ml |
| la_018 | 1 | 0.909 | 3.5 mm | 89 ml | 86 ml |
| la_019 | 3 | 0.856 | 7.5 mm | 95 ml | 116 ml |
| la_020 | 5 | 0.912 | 2.9 mm | 63 ml | 69 ml |
| la_021 | 4 | 0.915 | 3.1 mm | 89 ml | 84 ml |
| la_022 | 3 | 0.886 | 5.3 mm | 83 ml | 72 ml |
| la_023 | 1 | 0.910 | 5.3 mm | 87 ml | 92 ml |
| la_024 | 1 | 0.907 | 5.6 mm | 106 ml | 100 ml |
| la_026 | 2 | 0.908 | 4.5 mm | 128 ml | 115 ml |
| la_029 | 4 | 0.911 | 2.8 mm | 78 ml | 70 ml |
| la_030 | 3 | 0.930 | 2.8 mm | 97 ml | 96 ml |

Average Dice **0.906** (standard deviation 0.024, range 0.84 to 0.94). Median 95% Hausdorff distance 3.9 mm. Volume was off by 7% on average and by at most 18%.

This agrees with the four-scan result (0.89), so that result was not a lucky draw. The model in the app is still the one from the single split above.

**Limits.** All 20 scans come from one hospital, so other scanners may give lower scores. Working at 2 mm loses fine detail that the 1.25 mm scans contain. The app shows la_003, la_010 and la_029, which were picked before training; the weakest test scan, la_019, is not among them.

## 10. Future improvements

1. Use several reference beats per person, or a reference from people in general, to handle patients like recording 232.
2. Read longer stretches so that rhythm problems can be recognised.
3. Add a database with many more fusion beats.
4. Run the original Kaggle CSV files for a direct comparison with Kachuee et al.
5. Train the MRI model at full resolution on a GPU.

## References

- Garcia G, Moreira G, Menotti D, Luz E. Inter-patient ECG heartbeat classification with temporal VCG optimized by PSO. *Scientific Reports* 7:10543, 2017.
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215-e220, 2000. Supraventricular database: https://physionet.org/content/svdb/1.0.0/ and INCART: https://physionet.org/content/incartdb/1.0.0/
- Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. 2017. https://arxiv.org/abs/1706.04599
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 51(7):1196-1206, 2004.
- Kachuee M, Fazeli S, Sarrafzadeh M. ECG Heartbeat Classification: A Deep Transferable Representation. 2018. https://arxiv.org/abs/1805.00794
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol* 20(3):45-50, 2001. https://physionet.org/content/mitdb/1.0.0/
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Trans Biomed Eng* 32(3):230-236, 1985.
- Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. 2015. https://arxiv.org/abs/1505.04597
- Selvaraju RR et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017. https://arxiv.org/abs/1610.02391
- Simpson AL et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. 2019. https://arxiv.org/abs/1902.09063
