# Unsupervised Vibration-Based Anomaly Detection for the Z-24 Bridge

A comparative study of unsupervised machine learning and deep learning methods for vibration-based anomaly detection, with an investigation of measurement-setup-related spectral effects.

## Project Overview

This project explores anomaly detection in vibration measurements from the Z-24 Bridge benchmark dataset.

Three unsupervised approaches are implemented and compared:

- Principal Component Analysis (PCA)
- Isolation Forest (IF)
- Feedforward Autoencoder (AE)

The study focuses on:

- Frequency-domain feature extraction from accelerometer signals.
- Unsupervised anomaly scoring and threshold calibration.
- Comparison of model detection behaviour and false-positive rates.
- Investigation of a pronounced narrowband spectral pattern in a selected measurement block.
- Validation of saved results and analysis limitations.

Important: An anomaly score indicates unusual measurement behaviour. It does not independently establish structural damage.

## Dataset

The project uses the processed Z-24 dataset.

Dataset source: "Z-24 Processed Dataset – Hugging Face" (https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed)

| Property | Value |
|---|---:|
| Samples | 1,530 |
| Accelerometer channels | 27 |
| Time-series length per channel | 6,000 |
| Scenario labels | 17 |
| Extracted features per sample | 216 |
| Input array shape | (1530, 27, 6000) |

The processed dataset files are "inputs.npy" and "labels.npy".

The original data files are not included in this repository because of their size. Download them from the dataset source and place them in the project's "data/" directory before reproducing the notebook workflow. The notebooks may require their data-path configuration to point to that directory.

## Methodology

### 1. Signal Processing and Feature Engineering

Frequency-domain features are extracted from each accelerometer signal using Welch's Power Spectral Density (PSD) estimation.

The analysis uses a working sampling-frequency assumption of 100 Hz. This value should be verified against the original dataset metadata before interpreting frequencies as physically calibrated quantities.

Eight features are extracted per sensor:

1. Dominant frequency
2. Spectral centroid
3. Spectral bandwidth
4. Spectral entropy
5. Power in the 0–2 Hz band
6. Power in the 2–5 Hz band
7. Power in the 5–10 Hz band
8. Power in the 10–20 Hz band

With 27 sensors, this produces 216 features per sample.

### 2. Preprocessing

- Log10 transformation is applied to the 108 spectral power features.
- Non-power features are retained without this transformation.
- StandardScaler is fitted using training data only.
- The transformed features are used for model training and evaluation.

### 3. Reference Data and Evaluation Split

Labels 0 and 7 are used as working healthy-reference labels for the experiments. Their physical health status is not independently established by this analysis.

For each reference label, the samples are divided into:

| Subset | Samples per label |
|---|---:|
| Training (first 30) | 30 |
| Calibration (next 30) | 30 |
| Testing (last 30) | 30 |

This gives 60 training, 60 calibration and 60 test samples in total.

The split follows the available sample ordering. Consequently, temporal or block-related variation may be confounded with the split; the subsets should not be treated as independent experimental replications.

### 4. Anomaly Detection Models

| Model | Approach |
|---|---|
| PCA | Reconstruction-based anomaly scoring |
| Isolation Forest | Tree-based isolation of unusual observations |
| Autoencoder | Neural-network-based reconstruction error |

The Autoencoder architecture is:

`216 → 32 → 8 → 32 → 216`

### 5. Threshold Calibration

Anomaly thresholds are calibrated using the 95th percentile of scores from the reference calibration subset.

The models are evaluated using:

- False-positive rate on the reference test subset.
- Detection behaviour on selected scenario blocks.
- Scenario-wise anomaly counts.
- Agreement and disagreement between models.

## Experimental Results

### Model Comparison

| Model | Calibration FPR | Reference Test FPR | Label 4 Block Detection |
|---|---:|---:|---:|
| PCA (Log) | 5.00% | 21.67% | 10/10 |
| Isolation Forest (Log) | 5.00% | 1.67% | 0/10 |
| Autoencoder (Log) | 5.00% | 13.33% | 8/10 |

### Key Observations

- PCA detected all 10 samples in the selected Label 4 block, but also produced the highest reference-test false-positive rate.
- Isolation Forest had the lowest reference-test false-positive rate but did not detect the selected block.
- The Autoencoder showed an intermediate result in this comparison.
- Reference-test false-positive rates differed between labels 0 and 7, indicating reference heterogeneity or possible temporal/block variation.
- No model can be declared universally best based on these experiments alone.

These metrics describe the behaviour of the experimental anomaly-detection pipeline. They are not physical damage-detection accuracy, precision, recall or validated structural-condition classifications.

## Measurement-Setup-Related Spectral Analysis

A pronounced narrowband spectral concentration around 50 Hz was observed in the selected Label 4 block, across many accelerometer channels.

This pattern is associated with unusual measurement behaviour and may influence anomaly scores.

However, the available analysis does not establish its physical cause. It should not be interpreted as confirmed electrical interference, sensor failure, or structural damage.

The mapping between scenario labels, measurement setups and physical acquisition conditions requires independent verification.

## Interactive Dashboard

A Streamlit dashboard is included to explore the saved experimental results.

It contains five sections:

1. Overview
2. Model Comparison
3. Scenario Analysis
4. Sample Explorer
5. Validation & Limitations

The dashboard visualizes saved results; it is not a live structural-health-monitoring or real-time prediction system.

## Run Locally

1. Clone or download the repository
```bash
git clone https://github.com/himanshusingh99357249-spec/Z24-Bridge-Anomaly-Detection.git
cd Z24-Bridge-Anomaly-Detection
```
2. Download the dataset

Download "inputs.npy" and "labels.npy" from the "Hugging Face dataset" (https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed) and place them in the project's "data/" directory.

Ensure the notebook data paths point to this directory.

3. Install dependencies
```bash
pip install -r requirements.txt
```
4. Launch the dashboard

Run from the project root:
```bash
python -m streamlit run Z24_final_Artifacts/app.py
```
Open the local URL displayed in the terminal.

### Repository Structure
```text
Z24-Bridge-Anomaly-Detection/
│
├── README.md
├── requirements.txt
├── Z24_Dataset_Diagnostic_Summary.csv
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 00_Initial_Data_Visualization.ipynb
│   ├── 01_Dataset_audit.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Evaluation_and_Comparison.ipynb
│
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
Note: The raw dataset files are intentionally excluded from the repository because of their size. They must be downloaded separately.

### Limitations

- The sampling frequency of 100 Hz is a working assumption requiring verification against original metadata.
- Scenario and measurement-setup indexing have not been independently verified.
- Labels 0 and 7 are working reference labels, not independently confirmed healthy-condition labels.
- Environmental covariates are not explicitly incorporated into the supplied processed arrays.
- The observed 50 Hz pattern has not been assigned a confirmed physical cause.
- Consecutive anomalous samples within a block are not independent experimental replications.
- Anomaly detection does not establish physical damage without independent validation.
- Results depend on the selected features, reference data, preprocessing and threshold-calibration strategy.

### Future Work

- Verify sampling frequency and scenario/setup metadata against the original dataset documentation.
- Investigate environmental compensation using aligned environmental measurements, if available.
- Evaluate additional signal representations and anomaly-detection methods.
- Improve threshold robustness across measurement blocks and setups.
- Validate anomaly findings against independently confirmed structural conditions.

## Technologies Used

Python, NumPy, Pandas, SciPy, Scikit-learn, PyTorch, Matplotlib, Seaborn, Streamlit and Jupyter Notebook.

Project Focus: Structural Health Monitoring (SHM), vibration signal processing, frequency-domain feature engineering, unsupervised learning, anomaly detection and model validation.
