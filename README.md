# Z-24 Bridge — Unsupervised Vibration-Based Anomaly Detection

**An experimental structural-health-monitoring study comparing PCA, Isolation Forest and an Autoencoder on processed Z-24 Bridge vibration measurements.**

The project explores frequency-domain feature engineering, unsupervised anomaly scoring, threshold calibration and model-behaviour analysis. A Streamlit dashboard is included for inspecting the saved experimental outputs.

> **Interpretation boundary:** An anomaly score indicates unusual measurement behaviour. It does not, by itself, establish structural damage, identify a damaged component, or validate a bridge-safety decision.

## Project at a glance

| Item | Details |
|---|---|
| Dataset | [Processed Z-24 dataset on Hugging Face](https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed) |
| Input array | `(1530, 27, 6000)` |
| Samples | 1,530 |
| Accelerometer channels | 27 |
| Time-series length per channel | 6,000 |
| Scenario labels | 17 |
| Engineered features | 216 per sample |
| Learning setup | Unsupervised anomaly detection |
| Dashboard | Streamlit, five sections |

## Methods

Three approaches are implemented and compared:

- **Principal Component Analysis (PCA):** reconstruction-based anomaly scoring.
- **Isolation Forest:** tree-based isolation of unusual observations.
- **Feedforward Autoencoder:** reconstruction-error-based anomaly scoring.

The Autoencoder architecture used in the experiment is:

```text
216 → 32 → 8 → 32 → 216
```

## Pipeline

```text
Processed vibration time series
             │
             ▼
    Dataset audit and inspection
             │
             ▼
  Welch Power Spectral Density (PSD)
             │
             ▼
     Feature extraction per sensor
             │
             ▼
       216 features per sample
             │
             ▼
  Log transform selected power features
             │
             ▼
  StandardScaler (fit on training subset)
             │
             ▼
    PCA / Isolation Forest / Autoencoder
             │
             ▼
  Calibration thresholds and anomaly scores
             │
             ▼
     Comparative analysis + dashboard
```

### Feature engineering

Welch PSD is used to derive eight frequency-domain features for each accelerometer channel:

1. Dominant frequency
2. Spectral centroid
3. Spectral bandwidth
4. Spectral entropy
5. Power in the 0–2 Hz band
6. Power in the 2–5 Hz band
7. Power in the 5–10 Hz band
8. Power in the 10–20 Hz band

With 27 channels, this produces 216 features per sample. The 108 spectral-power features are log-transformed; the remaining features are retained without that transformation.

**Sampling-frequency note:** 100 Hz is used as a working assumption in the current analysis. Verify it against the original dataset metadata before interpreting frequency values as physically calibrated quantities.

## Reference data and evaluation design

Labels **0 and 7** are used as working reference labels for the experiments. Their physical healthy-condition status has not been independently established by this analysis.

For each reference label, the available samples are divided by their existing order:

| Subset | Samples per label |
|---|---:|
| Training | First 30 |
| Calibration | Next 30 |
| Testing | Last 30 |

This results in 60 training, 60 calibration and 60 reference-test samples in total.

The split follows the dataset's sample ordering. Temporal or block-related variation may therefore be confounded with the subsets; these subsets should not be treated as independent experimental replications.

Thresholds are calibrated at the 95th percentile of anomaly scores on the reference calibration subset.

## Experimental results

### Model comparison

| Model | Calibration FPR | Reference-test FPR | Label 4 block detections |
|---|---:|---:|---:|
| PCA (Log) | 5.00% | 21.67% | 10/10 |
| Isolation Forest (Log) | 5.00% | 1.67% | 0/10 |
| Autoencoder (Log) | 5.00% | 13.33% | 8/10 |

### What the comparison suggests

- PCA flagged all 10 samples in the selected Label 4 block, but also had the highest reference-test false-positive rate.
- Isolation Forest had the lowest reference-test false-positive rate in this experiment, but did not flag the selected block.
- The Autoencoder showed an intermediate result.
- Reference-test false-positive rates differed between labels 0 and 7, suggesting reference heterogeneity or possible temporal/block variation.
- No model can be called universally best from this experiment alone.

These values describe the behaviour of this experimental pipeline. They are **not** physical damage-detection accuracy, precision, recall, or validated structural-condition classifications.

## Spectral observation

A pronounced narrowband spectral concentration around **50 Hz** was observed in the selected Label 4 block across many accelerometer channels.

The current analysis identifies this as unusual measurement behaviour that may influence anomaly scores. It does **not** establish the physical cause. It should not be described as confirmed electrical interference, sensor failure, or structural damage without independent evidence.

The mapping between scenario labels, measurement setups and physical acquisition conditions also requires independent verification.

## Interactive dashboard

The Streamlit dashboard contains five sections:

1. Overview
2. Model Comparison
3. Scenario Analysis
4. Sample Explorer
5. Validation & Limitations

It visualizes saved experimental results. It is not a live structural-health-monitoring system or a real-time prediction service.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/himanshusingh99357249-spec/Z24-Bridge-Anomaly-Detection.git
cd Z24-Bridge-Anomaly-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the processed dataset

Download `inputs.npy` and `labels.npy` from the [Z-24 processed dataset](https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed) and place them in the repository's `data/` directory.

The raw arrays are not bundled in this repository because of their size. Check the notebook data paths and adjust them to the local `data/` directory if needed.

### 4. Launch the dashboard

From the repository root:

```bash
python -m streamlit run Z24_final_Artifacts/app.py
```

Open the local URL printed by Streamlit.

## Repository structure

```text
Z24-Bridge-Anomaly-Detection/
├── README.md
├── requirements.txt
├── Z24_Dataset_Diagnostic_Summary.csv
├── data/
│   └── README.md
├── notebooks/
│   ├── 00_Initial_Data_Visualization.ipynb
│   ├── 01_Dataset_audit.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Evaluation_and_Comparison.ipynb
└── Z24_final_Artifacts/
    ├── app.py
    ├── PCA_Log_Pipeline.pkl
    ├── IF_Log_Pipeline.pkl
    ├── Autoencoder_Log.pth
    ├── Autoencoder_Scaler.pkl
    ├── Final_All_Sample_Scores.csv
    ├── Final_Model_Comparison.csv
    ├── Healthy_Reference_Distribution.csv
    ├── Healthy_Reference_Labelwise.csv
    ├── Dataset_Audit/
    └── Feature_Engineering/
```

## Limitations and next steps

- Verify the sampling frequency and scenario/setup metadata against the original dataset documentation.
- Validate reference labels using independently confirmed condition information.
- Investigate environmental compensation if aligned environmental measurements are available.
- Evaluate robustness across measurement blocks and acquisition setups.
- Compare additional signal representations and anomaly-detection approaches.
- Validate anomaly findings against independent structural-condition evidence before making engineering interpretations.

## Technology

Python · NumPy · Pandas · SciPy · Scikit-learn · PyTorch · Matplotlib · Seaborn · Streamlit · Jupyter Notebook

## Project focus

Structural Health Monitoring · Vibration Signal Processing · Welch PSD · Frequency-Domain Feature Engineering · Unsupervised Learning · Anomaly Detection · Model Validation

**Repository:** [Z-24 Bridge Anomaly Detection](https://github.com/himanshusingh99357249-spec/Z24-Bridge-Anomaly-Detection)
