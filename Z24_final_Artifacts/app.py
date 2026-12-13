
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="Z-24 Bridge SHM",
    page_icon="🌉",
    layout="wide"
)

BASE = Path(__file__).parent

# Load saved experimental results
scores = pd.read_csv(BASE / "Final_All_Sample_Scores.csv")
comparison = pd.read_csv(BASE / "Final_Model_Comparison.csv")
distribution = pd.read_csv(BASE / "Healthy_Reference_Distribution.csv")
healthy = pd.read_csv(BASE / "Healthy_Reference_Labelwise.csv")

MODEL_CONFIG = {
    "PCA Log": {
        "score": "PCA_Log_score",
        "anomaly": "PCA_Log_anomaly",
        "name": "PCA_Log"
    },
    "Isolation Forest Log": {
        "score": "IF_Log_score",
        "anomaly": "IF_Log_anomaly",
        "name": "IF_Log"
    },
    "Autoencoder Log": {
        "score": "AE_Log_score",
        "anomaly": "AE_Log_anomaly",
        "name": "Autoencoder_Log"
    }
}

st.title("🌉 Z-24 Bridge Structural Health Monitoring")
st.caption(
    "Unsupervised vibration-based anomaly detection | "
    "Experimental analysis dashboard"
)

# Sidebar
st.sidebar.header("Dashboard Controls")

model_name = st.sidebar.selectbox(
    "Select Model",
    list(MODEL_CONFIG.keys())
)

config = MODEL_CONFIG[model_name]

score_col = config["score"]
anomaly_col = config["anomaly"]

model_row = comparison[
    comparison["Model"] == config["name"]
].iloc[0]

threshold = float(model_row["Threshold"])

# Convert anomaly column safely
scores[anomaly_col] = (
    scores[anomaly_col]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

# Overview metrics
total_samples = len(scores)
total_labels = scores["label"].nunique()
total_anomalies = int(scores[anomaly_col].sum())
anomaly_rate = 100 * total_anomalies / total_samples

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Samples", total_samples)
c2.metric("Sensors", 27)
c3.metric("Scenario Labels", total_labels)
c4.metric("Flagged Samples", total_anomalies)

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Model Comparison",
    "Scenario Analysis",
    "Sample Explorer",
    "Validation & Limitations"
])

# TAB 1: Overview
with tab1:

    st.subheader("Anomaly Score Distribution")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        scores["sample"],
        scores[score_col],
        linewidth=0.8
    )

    ax.axhline(
        threshold,
        linestyle="--",
        label="Calibration Threshold"
    )

    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Anomaly Score")
    ax.set_title(model_name)
    ax.legend()
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Scenario-wise Anomaly Count")

    scenario = (
        scores.groupby("label")[anomaly_col]
        .sum()
        .reset_index(name="Anomalies")
    )

    st.bar_chart(
        scenario.set_index("label")
    )

# TAB 2: Model Comparison
with tab2:

    st.subheader("Model Performance Comparison")

    display_cols = [
        "Model",
        "Threshold",
        "Calibration_FPR_%",
        "Healthy_Test_FPR_%",
        "Healthy_Test_Anomalies",
        "Label4_Block_Detection",
        "Label4_Total_Detected"
    ]

    st.dataframe(
        comparison[display_cols],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Healthy Test False Positive Rate")

    fpr_data = comparison[
        ["Model", "Healthy_Test_FPR_%"]
    ].set_index("Model")

    st.bar_chart(fpr_data)

    st.subheader("Label 4 Suspicious Block Detection")

    block_values = []

    for _, row in comparison.iterrows():
        detected = int(
            str(row["Label4_Block_Detection"]).split("/")[0]
        )

        block_values.append({
            "Model": row["Model"],
            "Detected": detected,
            "Missed": 10 - detected
        })

    block_df = pd.DataFrame(block_values)

    st.dataframe(
        block_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The Label 4 block is a setup-associated suspicious response, "
        "not confirmed structural damage."
    )

# TAB 3: Scenario Analysis
with tab3:

    st.subheader("Scenario-wise Detection Summary")

    summary = (
        scores.groupby("label")
        .agg(
            Total_Samples=("sample", "count"),
            Anomalies=(anomaly_col, "sum"),
            Median_Score=(score_col, "median"),
            Mean_Score=(score_col, "mean")
        )
        .reset_index()
    )

    summary["Detection_Percent"] = (
        100 * summary["Anomalies"] / summary["Total_Samples"]
    )

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Detection Percentage by Label")

    st.bar_chart(
        summary.set_index("label")[["Detection_Percent"]]
    )

# TAB 4: Sample Explorer
with tab4:

    st.subheader("Individual Sample Investigation")

    selected_label = st.selectbox(
        "Select Scenario Label",
        sorted(scores["label"].unique())
    )

    label_data = scores[
        scores["label"] == selected_label
    ]

    selected_sample = st.selectbox(
        "Select Sample Index",
        label_data["sample"].tolist()
    )

    sample_row = scores[
        scores["sample"] == selected_sample
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric("Sample Index", int(selected_sample))
    b.metric("Anomaly Score", round(float(sample_row[score_col]), 5))
    c.metric(
        "Detection",
        "Anomalous" if sample_row[anomaly_col] else "Not Flagged"
    )

    st.write("Selected model:", model_name)
    st.write("Calibration threshold:", threshold)

    st.subheader("All Model Scores")

    score_columns = [
        "PCA_Log_score",
        "IF_Log_score",
        "AE_Log_score"
    ]

    st.dataframe(
        scores[
            scores["sample"] == selected_sample
        ][["sample", "label"] + score_columns],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Samples in Selected Scenario")

    st.dataframe(
        label_data[
            ["sample", "label", score_col, anomaly_col]
        ],
        use_container_width=True,
        hide_index=True
    )

# TAB 5: Validation and Limitations
with tab5:

    st.subheader("Healthy Reference Validation")

    st.dataframe(
        healthy,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Healthy Reference Score Distribution")

    selected_distribution = distribution[
        distribution["Model"] == config["name"]
    ]

    st.dataframe(
        selected_distribution,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Important Experimental Limitations")

    st.markdown("""
    - The healthy reference contains scenarios represented by labels 0 and 7.
    - Their score distributions differ substantially.
    - Temporal distribution shift affects model performance.
    - Setup 2 shows a strong spectral concentration near 50 Hz.
    - This may represent measurement/setup-related interference.
    - Structural damage is not independently confirmed by this analysis.
    - Environmental covariates were not available in the supplied processed arrays.
    - The dashboard visualizes existing experimental results; it is not yet
      a validated live SHM deployment system.
    """)

st.divider()

st.caption(
    "Z-24 Bridge Project | Unsupervised Vibration-Based Anomaly Analysis"
)
