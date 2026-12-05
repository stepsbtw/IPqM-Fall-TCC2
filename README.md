# IPqM-Fall

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24654271.svg)](https://doi.org/10.5281/zenodo.24654271)

IPqM-Fall is a wearable inertial dataset and machine-learning framework for military fall detection and human activity recognition (HAR). It investigates the distinction between falls and intentional military movements, including rapid transitions to kneeling and prone positions, while recognizing human states relevant to military personnel monitoring.

The repository provides dataset preparation, temporal annotation, window generation, model training, experimental analysis, and a prototype real-time recognition service.

## Dataset

**IPqM-Fall: A Wearable Inertial Dataset for Military Fall Detection and Activity Recognition** is available on Zenodo.

- Dataset: https://zenodo.org/records/24654271
- DOI: [10.5281/zenodo.24654271](https://doi.org/10.5281/zenodo.24654271)


IPqM-Fall contains 1,547 recordings from 15 participants performing activities of daily living, military movements, and simulated falls. Measurements were collected using a chest-mounted smartphone and two wrist-mounted smartwatches, with a triaxial accelerometer and gyroscope on each device (18 inertial channels in total).

The Zenodo release provides two complementary representations of the dataset:

| File | Description |
| --- | --- |
| `raw.zip` | Original device-level acquisition data, before synchronization, resampling, temporal segmentation, and window generation. |
| `IPqM-Fall.zip` | Machine-learning-ready dataset with synchronized inertial signals at 50 Hz, recording metadata, temporal activity labels, and labeled sliding-window indices. |
| `participants_description.csv` | Participant information. |
| `activity_description.csv` | Acquisition activity descriptions. |
| `labels_description.csv` | Recognition label descriptions. |

The machine-learning-ready representation is obtained by aligning the accelerometer and gyroscope streams over their common temporal interval, resampling through linear interpolation, concatenating recordings into participant-level Parquet files, applying temporal annotations, and generating sliding-window indices. The preparation script also supports resampling at 100 Hz.

The dataset can be used independently of the supplied recognition pipeline, including for alternative segmentation, labeling, feature extraction, learning methods, and evaluation protocols.

### Dataset organization

| File | Description |
| --- | --- |
| `dataset/activity_description.csv` | Acquisition activity descriptions. |
| `dataset/labels_description.csv` | Recognition label descriptions. |
| `dataset/participants_description.csv` | Participant metadata. |
| `dataset/windows_2_1.csv` | Window indices and recognition targets. |
| `dataset/50hz/ID*.parquet` | Synchronized inertial measurements, one file per participant. |
| `dataset/50hz/recordings.csv` | Recording identifiers and sample boundaries. |
| `dataset/50hz/recordings_annotated.csv` | Temporally labeled recording segments. |
| `dataset/50hz/windows_2s_1s.csv` | Window metadata for 2-second windows with a 1-second stride. |

Each participant Parquet contains the following signal columns:

| Device | Accelerometer | Gyroscope |
| --- | --- | --- |
| Chest | `chest_ax`, `chest_ay`, `chest_az` | `chest_wx`, `chest_wy`, `chest_wz` |
| Left wrist | `left_ax`, `left_ay`, `left_az` | `left_wx`, `left_wy`, `left_wz` |
| Right wrist | `right_ax`, `right_ay`, `right_az` | `right_wx`, `right_wy`, `right_wz` |

Recordings are concatenated within each participant file. The metadata identifies them by participant, acquisition activity, rifle condition, and repetition. Sample indices are zero-based, with an inclusive start and exclusive end (`start_index:end_index`). At 50 Hz, a 2-second window contains 100 samples. Windows do not cross recording boundaries.

## Repository structure

```text
IPqM-Fall/
├── 0_prepare.py          # Synchronization and resampling
├── 1_annotate_trials.py  # Temporal annotation review
├── 2_segment_trials.py   # Temporal segmentation
├── 3_windows.py         # Sliding-window generation and labeling
├── 4_train.py           # Model training and LOSO evaluation
├── 5_analyze.py         # Experimental analysis
├── 6_deploy.py          # Final model training and export
├── models.py            # Model definitions
├── dataset/
│   └── 50hz/
└── service/
    ├── client/          # Smartphone and smartwatch Java code
    └── server/          # Recognition server and web interface
```

## Installation

Clone the repository and install the Python dependencies in a virtual environment.

```bash
git clone https://github.com/stepsbtw/IPqM-Fall.git
cd IPqM-Fall
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows Command Prompt), then install the dependencies:

```bash
python -m pip install numpy pandas pyarrow scikit-learn matplotlib joblib
```

For optional LightGBM and convolutional neural network experiments:

```bash
python -m pip install lightgbm torch
```

For the recognition service:

```bash
python -m pip install -r service/server/requirements.txt
```

## Training and evaluation

The processed data can be used directly without rerunning preparation or annotation. The following examples assume that the window metadata and participant Parquets belong to the same dataset version.

Train a Random Forest for dedicated fall detection, detailed activity recognition, and grouped activity recognition:

```bash
python 4_train.py --model rf --windows dataset/50hz/windows_2s_1s.csv --parquet-dir dataset/50hz --tasks fall,flat,new_flat --output results
```

The evaluation uses leave-one-subject-out (LOSO) cross-validation, with each participant held out for testing in turn. The standard final evaluation trains on the remaining 14 participants. Classical models use extracted time-domain features; the CNN uses windowed inertial signals.

Supported model identifiers are `rf`, `linearsvc`, `knn`, `lightgbm`, and `cnn1conv`. Recognition targets include:

| Target | Description |
| --- | --- |
| `fall` | Fall versus non-fall. |
| `flat` | Detailed activity and event recognition. |
| `new_flat` | Grouped activity and event recognition. |
| `posture` | Upright versus down. |
| `movement` | Moving versus stationary. |
| `upright_moving` | Walking, running, or jumping. |
| `shooting` | Shooting versus non-shooting. |
| `transition` | Intentional transition recognition. |

Combined recognition targets are also supported, such as `posture_movement` and `posture_movement_shooting`.

### Sensing ablations

The training script supports different device subsets, sensor modalities, and signal representations. To evaluate all three ablation dimensions:

```bash
python 4_train.py --model rf --windows dataset/50hz/windows_2s_1s.csv --parquet-dir dataset/50hz --tasks fall,flat,new_flat --ablate-devices --ablate-sensors --ablate-magnitude --output results
```

### Analysis

```bash
python 5_analyze.py --windows dataset/50hz/windows_2s_1s.csv --results results --output results/analysis
```

The analysis script processes saved predictions and produces CSV results for recognition metrics, confusion counts, recording-level fall detection, independent prediction aggregation, sensing fusion, and projections between detailed and grouped recognition targets, where the required predictions are available.

## Dataset preparation

The preparation pipeline is provided for users who wish to regenerate or adapt the processed dataset from raw device CSVs.

1. `0_prepare.py` — aligns the accelerometer and gyroscope streams over their common time interval using linear interpolation and exports participant Parquets and recording indices.
2. `1_annotate_trials.py` — reviews existing fall and intentional-transition annotations interactively, including temporal contexts and event anchors.
3. `2_segment_trials.py` — converts recording-level descriptions and temporal annotations into labeled sample intervals.
4. `3_windows.py` — generates sliding windows, label fractions, and recognition targets.

For example, prepare raw recordings in a new output directory:

```bash
python 0_prepare.py --root raw --output dataset/rebuilt_50hz --trials dataset/rebuilt_50hz/recordings.csv --hz 50
```

Annotation review and segmentation require the corresponding fall and transition annotation CSVs, which are separate inputs to those scripts. The raw recordings and separate annotation inputs are not shown in the repository structure above.

To regenerate windows from the supplied segmented recording metadata:

```bash
python 3_windows.py --trials dataset/50hz/recordings_annotated.csv --output dataset/windows_custom.csv --hz 50 --window 2 --step 1
```

Each script provides its available arguments through `--help`.

## Real-time recognition service

The `service/` directory contains a prototype wearable recognition system, including smartphone and smartwatch client code, a Python inference server, feature extraction, and a web interface.

Train and export final Random Forest models using all eligible windows from all 15 participants:

```bash
python 6_deploy.py --windows dataset/50hz/windows_2s_1s.csv --trials dataset/50hz/recordings.csv --parquet-dir dataset/50hz
```

Models are exported to `service/server/models/` by default. Deployment training is separate from LOSO evaluation and does not produce held-out test metrics. The deployment script uses the service feature extractor and supports 2- and 5-second windows at 50 Hz.

The Java files in `service/client/` provide client-side implementation code; they are not a standalone Android build project.

## Citation

If you use IPqM-Fall in your research, please cite the dataset:

Torkst, C., Soares, L., Bezerra, E., Rangel, P., Brandão, D., Venturini, G., & Oliveira, J. (2026). *IPqM-Fall: A Wearable Inertial Dataset for Military Fall Detection and Activity Recognition* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24654271

```bibtex
@misc{torkst2026ipqmfall,
  author    = {Torkst, C. and Soares, L. and Bezerra, E. and Rangel, P. and Brandão, D. and Venturini, G. and Oliveira, J.},
  title     = {{IPqM-Fall}: A Wearable Inertial Dataset for Military Fall Detection and Activity Recognition},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24654271},
  url       = {https://doi.org/10.5281/zenodo.24654271},
  note      = {Dataset}
}
```
