
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Cardiovascular Digital Twin",
    page_icon="❤️",
    layout="wide"
)

PROJECT_DIR = Path(r"C:\Projects\New_Hussle")
DAY1_DIR = PROJECT_DIR / "Day1_Results"
DAY2_DIR = PROJECT_DIR / "Day2_Results"

st.title("❤️ Cardiovascular Digital Twin")
st.caption(
    "AI-assisted cardiovascular modelling using public physiological data "
    "and synthetic hemodynamic simulations."
)

st.info(
    "DATA PROVENANCE: Auricle recordings are displayed separately from "
    "synthetic Windkessel simulations. Synthetic AI estimates are not "
    "clinical measurements or patient-specific diagnoses."
)

# ============================================================
# 2. COMMON FUNCTIONS
# ============================================================

def read_csv_safely(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    return None


def find_auricle_header():
    """Find the NCC_20_1 WFDB header within the project folder."""
    if not PROJECT_DIR.exists():
        return None

    for root, dirs, files in os.walk(PROJECT_DIR):
        if "NCC_20_1.hea" in files:
            return Path(root) / "NCC_20_1"

    return None


def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)


# ============================================================
# 3. SYNTHETIC WINDKESSEL MODEL
# ============================================================

def simulate_windkessel(
    R=1.0,
    C=1.5,
    HR=75,
    SV=70,
    duration=8,
    fs=100,
    Pv=5
):
    """
    Simplified two-element Windkessel model.

    C*dP/dt = Qin - (P-Pv)/R

    All outputs here are SIMULATED, not recorded patient data.
    R: mmHg*s/mL
    C: mL/mmHg
    HR: beats/min
    SV: mL/beat
    P: mmHg
    """

    dt = 1.0 / fs
    t = np.arange(0, duration, dt)

    cycle = 60.0 / HR
    systolic_duration = 0.30 * cycle

    P = np.zeros(len(t))
    Q = np.zeros(len(t))

    P[0] = Pv + 10.0

    for i in range(1, len(t)):
        phase = t[i] % cycle

        if phase < systolic_duration:
            Q[i] = SV / systolic_duration
        else:
            Q[i] = 0.0

        dPdt = (Q[i] - (P[i-1] - Pv) / R) / C
        P[i] = P[i-1] + dPdt * dt

    return t, P, Q


def extract_windkessel_features(
    P, HR, SV, fs=100, cycles_to_use=3
):
    """Extract features from the last simulated cardiac cycles."""

    duration_to_use = cycles_to_use * 60.0 / HR
    n = min(len(P), int(duration_to_use * fs))

    recent = P[-n:]

    return np.array([
        np.mean(recent),
        np.std(recent),
        np.percentile(recent, 95),
        np.percentile(recent, 5),
        np.percentile(recent, 95) - np.percentile(recent, 5),
        HR,
        SV
    ])


FEATURE_NAMES = [
    "Mean pressure",
    "Pressure standard deviation",
    "95th percentile pressure",
    "5th percentile pressure",
    "Pressure range",
    "Heart rate",
    "Stroke volume"
]


# ============================================================
# 4. TRAIN AI ON SYNTHETIC SIMULATIONS
# ============================================================

@st.cache_resource
def train_synthetic_ai():

    rng = np.random.default_rng(42)

    X = []
    Y = []

    for _ in range(500):

        true_R = rng.uniform(0.5, 1.5)
        true_C = rng.uniform(0.8, 3.0)
        HR = rng.uniform(55, 110)
        SV = rng.uniform(50, 100)

        _, pressure, _ = simulate_windkessel(
            R=true_R,
            C=true_C,
            HR=HR,
            SV=SV,
            duration=8,
            fs=100
        )

        features = extract_windkessel_features(
            pressure, HR, SV
        )

        X.append(features)
        Y.append([true_R, true_C])

    X = np.asarray(X)
    Y = np.asarray(Y)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=0.20,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, Y_train)

    predictions = model.predict(X_test)

    metrics = {
        "Resistance MAE": mean_absolute_error(
            Y_test[:, 0], predictions[:, 0]
        ),
        "Compliance MAE": mean_absolute_error(
            Y_test[:, 1], predictions[:, 1]
        ),
        "Resistance R2": r2_score(
            Y_test[:, 0], predictions[:, 0]
        ),
        "Compliance R2": r2_score(
            Y_test[:, 1], predictions[:, 1]
        )
    }

    training_data = pd.DataFrame(
        X, columns=FEATURE_NAMES
    )

    training_data["Target_Resistance"] = Y[:, 0]
    training_data["Target_Compliance"] = Y[:, 1]

    return model, metrics, training_data


# ============================================================
# 5. LOAD EXISTING PROJECT RESULTS
# ============================================================

hemodynamic_df = read_csv_safely(
    DAY1_DIR / "hemodynamic_results.csv"
)

volumes_df = read_csv_safely(
    DAY1_DIR / "model_volumes.csv"
)

pressures_df = read_csv_safely(
    DAY1_DIR / "model_pressures.csv"
)

flows_df = read_csv_safely(
    DAY1_DIR / "model_flows.csv"
)

ai_evaluation_df = read_csv_safely(
    DAY2_DIR / "ai_evaluation.csv"
)

# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose dashboard section",
    [
        "Overview",
        "Auricle Data Explorer",
        "AI Parameter Estimator",
        "What-if Simulator",
        "3D Cardiovascular Model",
        "Model Results and Downloads"
    ]
)


# ============================================================
# 7. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This prototype combines public physiological recordings, "
        "reduced-order cardiovascular modelling, synthetic-data-based "
        "AI parameter estimation and interactive visualization."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Primary dataset", "Auricle")
    col2.metric("Recording", "NCC_20_1")
    col3.metric("AI approach", "Random Forest")
    col4.metric("Model", "Windkessel")

    st.subheader("Data sources")

    st.markdown("""
    **Source A – Real physiological recording**

    - ECG
    - PPG
    - Systolic and diastolic blood pressure
    - Mean blood pressure
    - Heart rate
    - Available hemodynamic channels

    **Source B – Synthetic simulation**

    - Simulated arterial pressure
    - Simulated flow
    - Resistance and compliance parameter combinations
    - AI training and evaluation data
    """)

    st.subheader("Existing Day 1 hemodynamic results")

    if hemodynamic_df is not None:
        st.dataframe(
            hemodynamic_df,
            use_container_width=True
        )
    else:
        st.warning(
            "Day 1 hemodynamic_results.csv was not found. "
            "Check the Day1_Results folder."
        )

    st.subheader("Scientific scope")

    st.write("""
    The current application is a research prototype, not a clinically
    validated patient-specific digital twin. The 3D view is a schematic,
    and the Windkessel model represents simplified arterial dynamics.
    """)


# ============================================================
# 8. AURICLE DATA EXPLORER
# ============================================================

elif page == "Auricle Data Explorer":

    st.header("Auricle Physiological Data Explorer")

    st.success(
        "Data source: Public Auricle dataset, recording NCC_20_1. "
        "The following signals are loaded from the local WFDB record."
    )

    record_base = find_auricle_header()

    if record_base is None:

        st.error(
            "NCC_20_1.hea was not found. Check that the Auricle recording "
            "is stored somewhere inside C:\\Projects\\New_Hussle."
        )

    else:

        try:
            import wfdb

            header = wfdb.rdheader(str(record_base))

            st.write("Recording:", str(record_base))
            st.write("Sampling frequency:", header.fs, "Hz")
            st.write("Number of channels:", header.n_sig)
            st.write("Channel names:", header.sig_name)

            max_seconds = max(
                1, int(header.sig_len / header.fs)
            )

            duration = st.slider(
                "Recording duration to load (seconds)",
                min_value=5,
                max_value=min(120, max_seconds),
                value=min(30, max_seconds),
                step=5
            )

            if st.button("Load selected recording segment"):

                with st.spinner("Loading WFDB recording..."):

                    record = wfdb.rdrecord(
                        str(record_base),
                        sampfrom=0,
                        sampto=int(duration * header.fs)
                    )

                signals = record.p_signal
                names = record.sig_name
                fs = record.fs

                signal_df = pd.DataFrame(
                    signals,
                    columns=names
                )

                signal_df.insert(
                    0,
                    "Time_seconds",
                    np.arange(len(signal_df)) / fs
                )

                st.session_state["auricle_signals"] = signal_df
                st.session_state["auricle_fs"] = fs
                st.session_state["auricle_names"] = names

                st.success(
                    f"Loaded {duration} seconds of the recording."
                )

            if "auricle_signals" in st.session_state:

                signal_df = st.session_state["auricle_signals"]
                names = st.session_state["auricle_names"]

                available = [
                    n for n in names
                    if n in signal_df.columns
                ]

                default_signals = [
                    n for n in [
                        "ECG",
                        "PPG_Finger",
                        "Systolic_BP",
                        "Diastolic_BP",
                        "Mean_BP",
                        "Heart_Rate"
                    ]
                    if n in available
                ]

                selected = st.multiselect(
                    "Select physiological signals",
                    available,
                    default=default_signals
                )

                for channel in selected:

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=signal_df["Time_seconds"],
                            y=signal_df[channel],
                            mode="lines",
                            name=channel
                        )
                    )

                    fig.update_layout(
                        title=f"Recorded {channel}",
                        xaxis_title="Time (seconds)",
                        yaxis_title="Recorded channel value",
                        height=300
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.subheader("Recorded data preview")

                st.dataframe(
                    signal_df.head(20),
                    use_container_width=True
                )

                st.download_button(
                    "Download loaded Auricle segment",
                    data=signal_df.to_csv(index=False),
                    file_name="Auricle_NCC_20_1_segment.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Could not load Auricle data: {e}")

    st.divider()

    st.subheader("Previously exported hemodynamic results")

    if hemodynamic_df is not None:
        st.dataframe(
            hemodynamic_df,
            use_container_width=True
        )
    else:
        st.info(
            "No Day 1 hemodynamic summary CSV is available yet."
        )


# ============================================================
# 9. AI PARAMETER ESTIMATOR
# ============================================================

elif page == "AI Parameter Estimator":

    st.header("AI-Based Resistance and Compliance Estimator")

    st.warning(
        "The AI model is trained on synthetic Windkessel simulations. "
        "It is not trained on the Auricle participant's measured data."
    )

    with st.spinner("Preparing synthetic training data and AI model..."):

        model, metrics, training_data = train_synthetic_ai()

    st.subheader("Synthetic model performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Resistance MAE",
        f"{metrics['Resistance MAE']:.4f}"
    )

    c2.metric(
        "Compliance MAE",
        f"{metrics['Compliance MAE']:.4f}"
    )

    c3.metric(
        "Resistance R²",
        f"{metrics['Resistance R2']:.3f}"
    )

    c4.metric(
        "Compliance R²",
        f"{metrics['Compliance R2']:.3f}"
    )

    st.caption(
        "These are held-out synthetic test results, not clinical validation "
        "or evidence of generalization to real patients."
    )

    st.subheader("Synthetic simulation input")

    col1, col2 = st.columns(2)

    with col1:
        hr = st.slider(
            "Heart rate (BPM)",
            55, 110, 78
        )

        sv = st.slider(
            "Stroke volume (mL)",
            50, 100, 72
        )

    with col2:
        st.write("The AI estimates resistance and compliance from simulated pressure features.")

    _, pressure, _ = simulate_windkessel(
        R=1.0,
        C=1.5,
        HR=hr,
        SV=sv
    )

    features = extract_windkessel_features(
        pressure, hr, sv
    )

    prediction = model.predict(
        features.reshape(1, -1)
    )[0]

    st.subheader("AI prediction – synthetic demonstration")

    c1, c2 = st.columns(2)

    c1.metric(
        "Estimated systemic resistance",
        f"{prediction[0]:.3f} mmHg·s/mL"
    )

    c2.metric(
        "Estimated arterial compliance",
        f"{prediction[1]:.3f} mL/mmHg"
    )

    st.write("Input features used by the model")

    st.dataframe(
        pd.DataFrame({
            "Feature": FEATURE_NAMES,
            "Value": features
        }),
        use_container_width=True
    )

    importance_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=True
    )

    fig = go.Figure(
        go.Bar(
            x=importance_df["Importance"],
            y=importance_df["Feature"],
            orientation="h"
        )
    )

    fig.update_layout(
        title="Synthetic model feature importance",
        xaxis_title="Importance",
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.download_button(
        "Download synthetic training data",
        data=training_data.to_csv(index=False),
        file_name="synthetic_windkessel_training_data.csv",
        mime="text/csv"
    )


# ============================================================
# 10. INTERACTIVE WHAT-IF SIMULATOR
# ============================================================

elif page == "What-if Simulator":

    st.header("Interactive Cardiovascular What-if Simulator")

    st.write(
        "Change the model parameters and observe how the simplified "
        "arterial pressure and flow waveforms respond."
    )

    st.warning(
        "All outputs on this page are synthetic model simulations. "
        "They do not represent an actual intervention or patient outcome."
    )

    col1, col2 = st.columns(2)

    with col1:

        HR = st.slider(
            "Heart rate (BPM)",
            40, 140, 75
        )

        SV = st.slider(
            "Stroke volume (mL)",
            30, 120, 70
        )

    with col2:

        R = st.slider(
            "Systemic resistance R (mmHg·s/mL)",
            0.4, 2.0, 1.0, 0.05
        )

        C = st.slider(
            "Arterial compliance C (mL/mmHg)",
            0.5, 4.0, 1.5, 0.1
        )

    t, P, Q = simulate_windkessel(
        R=R,
        C=C,
        HR=HR,
        SV=SV,
        duration=10,
        fs=100
    )

    mean_pressure = np.mean(P[-300:])
    systolic_pressure = np.max(P[-300:])
    diastolic_pressure = np.min(P[-300:])

    cardiac_output = HR * SV / 1000.0

    st.subheader("Simulated hemodynamic outputs")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean simulated pressure",
        f"{mean_pressure:.1f} mmHg"
    )

    c2.metric(
        "Simulated pressure maximum",
        f"{systolic_pressure:.1f} mmHg"
    )

    c3.metric(
        "Simulated pressure minimum",
        f"{diastolic_pressure:.1f} mmHg"
    )

    c4.metric(
        "Nominal cardiac output",
        f"{cardiac_output:.2f} L/min"
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Simulated arterial pressure",
            "Simulated arterial inflow"
        ),
        vertical_spacing=0.12
    )

    fig.add_trace(
        go.Scatter(
            x=t,
            y=P,
            mode="lines",
            name="Pressure"
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=t,
            y=Q,
            mode="lines",
            name="Inflow"
        ),
        row=2,
        col=1
    )

    fig.update_xaxes(
        title_text="Time (seconds)",
        row=2,
        col=1
    )

    fig.update_yaxes(
        title_text="Pressure (mmHg)",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Flow (mL/s)",
        row=2,
        col=1
    )

    fig.update_layout(height=650)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Parameter sensitivity comparison")

    baseline = {
        "R": 1.0,
        "C": 1.5,
        "HR": 75,
        "SV": 70
    }

    scenarios = [
        ("Baseline", baseline),
        ("Higher resistance", {
            **baseline, "R": baseline["R"] * 1.2
        }),
        ("Lower compliance", {
            **baseline, "C": baseline["C"] * 0.8
        }),
        ("Higher heart rate", {
            **baseline, "HR": baseline["HR"] * 1.2
        })
    ]

    comparison = []

    for name, params in scenarios:

        _, p, _ = simulate_windkessel(
            **params,
            duration=10
        )

        comparison.append({
            "Scenario": name,
            "Mean pressure": np.mean(p[-300:]),
            "Maximum pressure": np.max(p[-300:]),
            "Minimum pressure": np.min(p[-300:])
        })

    comparison_df = pd.DataFrame(comparison)

    st.dataframe(
        comparison_df.round(2),
        use_container_width=True
    )

    st.download_button(
        "Download what-if simulation",
        data=pd.DataFrame({
            "Time_seconds": t,
            "Simulated_pressure_mmHg": P,
            "Simulated_inflow_mL_s": Q
        }).to_csv(index=False),
        file_name="what_if_simulation.csv",
        mime="text/csv"
    )


# ============================================================
# 11. INTERACTIVE 3D CARDIOVASCULAR MODEL
# ============================================================

elif page == "3D Cardiovascular Model":

    st.header("Interactive Whole Cardiovascular Circulation")

    st.write(
        "Conceptual 3D schematic of pulmonary and systemic circulation."
    )

    st.warning(
        "This is a conceptual flow schematic, not patient anatomy, "
        "segmented vessel geometry or a validated 3D CFD model."
    )

    nodes = {
        "Right atrium": (0, 0, 0),
        "Right ventricle": (0, -1, 0),
        "Pulmonary arteries": (-2, -1, 0),
        "Lungs": (-3, 0, 0),
        "Pulmonary veins": (-2, 1, 0),
        "Left atrium": (0, 1, 0),
        "Left ventricle": (0, 2, 0),
        "Systemic arteries": (2, 2, 0),
        "Body tissues": (3, 0, 0),
        "Systemic veins": (2, -2, 0)
    }

    edges = [
        ("Right atrium", "Right ventricle", "blue"),
        ("Right ventricle", "Pulmonary arteries", "blue"),
        ("Pulmonary arteries", "Lungs", "blue"),
        ("Lungs", "Pulmonary veins", "red"),
        ("Pulmonary veins", "Left atrium", "red"),
        ("Left atrium", "Left ventricle", "red"),
        ("Left ventricle", "Systemic arteries", "red"),
        ("Systemic arteries", "Body tissues", "red"),
        ("Body tissues", "Systemic veins", "blue"),
        ("Systemic veins", "Right atrium", "blue")
    ]

    fig = go.Figure()

    for start, end, color in edges:

        x1, y1, z1 = nodes[start]
        x2, y2, z2 = nodes[end]

        fig.add_trace(
            go.Scatter3d(
                x=[x1, x2],
                y=[y1, y2],
                z=[z1, z2],
                mode="lines",
                line=dict(
                    color=color,
                    width=7
                ),
                hoverinfo="text",
                text=[start, end],
                showlegend=False
            )
        )

    colors = []

    for name in nodes:

        if (
            "Right" in name
            or "Pulmonary arteries" in name
            or "Systemic veins" in name
        ):
            colors.append("blue")
        else:
            colors.append("red")

    fig.add_trace(
        go.Scatter3d(
            x=[v[0] for v in nodes.values()],
            y=[v[1] for v in nodes.values()],
            z=[v[2] for v in nodes.values()],
            mode="markers+text",
            text=list(nodes.keys()),
            textposition="top center",
            marker=dict(
                size=10,
                color=colors
            ),
            showlegend=False
        )
    )

    fig.update_layout(
        title="Whole cardiovascular circulation – conceptual 3D view",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data"
        ),
        height=700
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("""
    **Blue:** deoxygenated blood pathway in this schematic.

    **Red:** oxygenated blood pathway in this schematic.
    """)

    st.caption(
        "The colours represent the usual blood oxygenation convention, "
        "not direct measurements from the Auricle recording."
    )


# ============================================================
# 12. MODEL RESULTS AND DOWNLOADS
# ============================================================

elif page == "Model Results and Downloads":

    st.header("Project Results and Downloads")

    st.subheader("Day 1 outputs – Auricle and preliminary model")

    for name, df in [
        ("Hemodynamic results", hemodynamic_df),
        ("Model volumes", volumes_df),
        ("Model pressures", pressures_df),
        ("Model flows", flows_df)
    ]:

        st.markdown(f"**{name}**")

        if df is not None:

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            st.download_button(
                f"Download {name}",
                data=df.to_csv(index=False),
                file_name=name.lower().replace(" ", "_") + ".csv",
                mime="text/csv",
                key=name
            )

        else:

            st.info(f"{name} CSV is not available.")

    st.subheader("Day 2 outputs")

    if DAY2_DIR.exists():

        for file in sorted(DAY2_DIR.iterdir()):

            if file.is_file():

                st.write(file.name)

                if file.suffix.lower() == ".csv":

                    try:
                        df = pd.read_csv(file)

                        st.download_button(
                            f"Download {file.name}",
                            data=df.to_csv(index=False),
                            file_name=file.name,
                            mime="text/csv",
                            key=f"day2_{file.name}"
                        )

                    except Exception:
                        pass

                elif file.suffix.lower() == ".html":

                    st.caption(
                        "Open the HTML visualization from your project folder."
                    )

    else:

        st.warning("Day2_Results folder was not found.")


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Research prototype | Public Auricle physiological recording | "
    "Synthetic Windkessel AI | Not intended for clinical diagnosis."
)
