"""CARDIO TWIN — clinical-style cardiovascular digital-twin prototype.

Data provenance is deliberately separated:
  1) Auricle: recorded signals / dataset-provided channels.
  2) Derived: calculations from Auricle signals (e.g. ECG-derived HR).
  3) Synthetic: Windkessel simulations and AI model trained on synthetic data.
This is a research prototype, not a clinical monitoring or diagnostic device.
"""
from pathlib import Path
import io, json, zipfile, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from scipy.integrate import solve_ivp
except Exception:
    solve_ivp = None

try:
    import joblib
except Exception:
    joblib = None

try:
    import wfdb
except Exception:
    wfdb = None

# -----------------------------------------------------------------------------
# 0. PAGE CONFIGURATION + THEME
# -----------------------------------------------------------------------------
st.set_page_config(page_title="CARDIO TWIN | Cardiovascular Digital Twin", page_icon="🫀", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { --navy:#123247; --teal:#147D83; --pale:#EAF3F5; --ink:#183342; }
.block-container {padding-top:1.25rem; padding-bottom:2rem; max-width:1500px;}
[data-testid="stSidebar"] {background:#F2F6F8; border-right:1px solid #DCE6EA;}
[data-testid="stMetric"] {background:#F4F8FA; border:1px solid #DCE7EB; padding:14px 16px; border-radius:12px;}
[data-testid="stMetricLabel"] {color:#496574;}
.card-note {background:#EFF6F7; border-left:4px solid #147D83; padding:10px 14px; border-radius:6px; color:#244452;}
.source-tag {font-size:0.78rem; font-weight:650; color:#147D83; letter-spacing:.04em;}
.small-muted {font-size:.82rem; color:#637985;}
h1,h2,h3 {color:#123247;}
</style>
""", unsafe_allow_html=True)

PROJECT_DIR = Path(r"C:\Projects\New_Hussle")
DAY1_DIR = PROJECT_DIR / "Day1_Results"
DAY2_DIR = PROJECT_DIR / "Day2_Results"
FEATURES = ["mean_pressure", "std_pressure", "p95_pressure", "p05_pressure", "pulse_pressure", "HR", "SV"]

# -----------------------------------------------------------------------------
# 1. DATA LOADING HELPERS
# -----------------------------------------------------------------------------
def first_existing(paths):
    return next((Path(p) for p in paths if p and Path(p).exists()), None)

@st.cache_data(show_spinner=False)
def read_csv_cached(path_string, mtime):
    return pd.read_csv(path_string)

def load_csv(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return read_csv_cached(str(path), path.stat().st_mtime)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None

@st.cache_resource(show_spinner=False)
def load_model(path_string, mtime):
    if joblib is None:
        return None
    return joblib.load(path_string)

@st.cache_data(show_spinner=False)
def load_wfdb_record(record_base, header_mtime):
    if wfdb is None:
        raise RuntimeError("wfdb is not installed. Run: pip install wfdb")
    return wfdb.rdrecord(record_base)

def find_wfdb_header(root: Path, preferred="NCC_20_1"):
    if not root.exists():
        return None
    preferred_headers = list(root.rglob(preferred + ".hea"))
    if preferred_headers:
        return preferred_headers[0]
    headers = list(root.rglob("*.hea"))
    return headers[0] if headers else None

def load_auricle_from_wfdb(header_path):
    base = str(Path(header_path).with_suffix(""))
    header_mtime = Path(header_path).stat().st_mtime
    record = load_wfdb_record(base, header_mtime)
    signals = pd.DataFrame(record.p_signal, columns=record.sig_name)
    signals.insert(0, "time_s", np.arange(len(signals)) / float(record.fs))
    return signals, float(record.fs), list(record.sig_name)

def channel(df, name):
    if df is None or name not in df.columns:
        return None
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)

def safe_num(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return a

def describe_signal(values):
    a = safe_num(values)
    if len(a) == 0:
        return {"mean":np.nan,"median":np.nan,"std":np.nan,"min":np.nan,"max":np.nan}
    return {"mean":float(np.mean(a)),"median":float(np.median(a)),"std":float(np.std(a)),"min":float(np.min(a)),"max":float(np.max(a))}

def windkessel_sim(R=1.0, C=1.5, hr=75.0, sv=70.0, duration=8.0, fs=100, pv=5.0):
    """Synthetic 2-element Windkessel model: C*dP/dt = Qin - (P-Pv)/R."""
    if solve_ivp is None:
        raise RuntimeError("SciPy is required. Install scipy.")
    R, C, hr, sv = map(float, (R,C,hr,sv))
    if min(R,C,hr,sv) <= 0:
        raise ValueError("R, C, HR and SV must be positive.")
    period = 60.0 / hr
    cardiac_output_ml_s = sv * hr / 60.0
    pulse_duration = 0.30 * period
    def q_in(t):
        phase = t % period
        return cardiac_output_ml_s * period / pulse_duration if phase < pulse_duration else 0.0
    def rhs(t, y):
        return [(q_in(t) - (y[0] - pv)/R) / C]
    t_eval = np.arange(0, duration, 1/fs)
    sol = solve_ivp(rhs, (0,duration), [pv+10], t_eval=t_eval, method="LSODA", rtol=1e-6, atol=1e-8)
    if not sol.success:
        raise RuntimeError(sol.message)
    q = np.array([q_in(t) for t in sol.t])
    return pd.DataFrame({"time_s":sol.t,"pressure_mmHg":sol.y[0],"inflow_ml_s":q})

def feature_row(wave, hr, sv):
    p = safe_num(wave)
    return pd.DataFrame([{
        "mean_pressure":float(np.mean(p)), "std_pressure":float(np.std(p)),
        "p95_pressure":float(np.percentile(p,95)), "p05_pressure":float(np.percentile(p,5)),
        "pulse_pressure":float(np.percentile(p,95)-np.percentile(p,5)),
        "HR":float(hr), "SV":float(sv)
    }], columns=FEATURES)

def metric_card(label, value, suffix=""):
    st.metric(label, value, suffix if suffix else None)

# -----------------------------------------------------------------------------
# 2. LOAD AVAILABLE PROJECT OUTPUTS
# -----------------------------------------------------------------------------
hemo = load_csv(DAY1_DIR / "hemodynamic_results.csv")
model_volumes = load_csv(DAY1_DIR / "model_volumes.csv")
model_pressures = load_csv(DAY1_DIR / "model_pressures.csv")
model_flows = load_csv(DAY1_DIR / "model_flows.csv")
synthetic_data = load_csv(DAY2_DIR / "synthetic_training_dataset.csv")
ai_eval = load_csv(DAY2_DIR / "ai_evaluation.csv")
feature_importance = load_csv(DAY2_DIR / "ai_feature_importance.csv")
windkessel_demo_saved = load_csv(DAY2_DIR / "windkessel_demo.csv")

model_path = first_existing([DAY2_DIR / "cardiovascular_parameter_estimator.pkl", PROJECT_DIR / "cardiovascular_parameter_estimator.pkl"])
ai_model = None
if model_path and joblib:
    try:
        ai_model = load_model(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:
        st.sidebar.warning(f"AI model could not be loaded: {exc}")

# -----------------------------------------------------------------------------
# 3. SIDEBAR: SOURCE, RECORD, NAVIGATION
# -----------------------------------------------------------------------------
st.sidebar.markdown("# 🫀 CARDIO TWIN")
st.sidebar.caption("Cardiovascular Digital Twin | Research Prototype")
st.sidebar.divider()
page = st.sidebar.radio("NAVIGATION", ["Overview", "Live Monitoring", "3D Digital Twin", "What-if Simulator", "AI Predictions", "Validation", "Reports"], index=0)
st.sidebar.divider()
st.sidebar.markdown("**Data sources**")
st.sidebar.caption("🟢 Auricle = recorded dataset signals")
st.sidebar.caption("🔵 Derived = calculations from recorded signals")
st.sidebar.caption("🟠 Synthetic = simulated model data")
st.sidebar.caption("🟣 AI = model trained on synthetic simulations")

# Resolve local Auricle recording, or allow user to upload WFDB files.
record_df, record_fs, record_channels = None, None, []
header = find_wfdb_header(PROJECT_DIR)
if header:
    try:
        record_df, record_fs, record_channels = load_auricle_from_wfdb(header)
    except Exception as exc:
        st.sidebar.warning(f"Auricle WFDB load issue: {exc}")

uploaded_csv = st.sidebar.file_uploader("Optional: upload Auricle signal CSV", type=["csv"], key="auricle_csv_upload")
if uploaded_csv is not None:
    try:
        uploaded_df = pd.read_csv(uploaded_csv)
        if "time_s" not in uploaded_df.columns:
            uploaded_df.insert(0, "time_s", np.arange(len(uploaded_df))/1000.0)
        record_df = uploaded_df
        record_fs = 1000.0
        record_channels = [c for c in record_df.columns if c != "time_s"]
        st.sidebar.success("Using uploaded CSV as the Auricle signal source.")
    except Exception as exc:
        st.sidebar.error(f"CSV upload failed: {exc}")

if record_df is not None:
    st.sidebar.success(f"Auricle loaded · {len(record_df):,} samples")
else:
    st.sidebar.info("Auricle recording not loaded. Place NCC_20_1 WFDB files under C:\\Projects\\New_Hussle or upload a CSV.")

# -----------------------------------------------------------------------------
# 4. SHARED HEADER + UTILITY
# -----------------------------------------------------------------------------
st.markdown("<div class='source-tag'>BIOMEDICAL ENGINEERING • PHYSIOLOGICAL MODELLING • AI</div>", unsafe_allow_html=True)
st.title(page)
st.caption("A data-driven research prototype combining recorded physiology, reduced-order modelling and synthetic-data AI.")

def show_source_note(text):
    st.markdown(f"<div class='card-note'>{text}</div>", unsafe_allow_html=True)

def get_auricle_metric(name, fallback=None):
    # Prefer a channel-level summary from the actual loaded recording.
    if record_df is not None and name in record_df.columns:
        vals = safe_num(record_df[name])
        if len(vals): return float(np.median(vals))
    # Fallback to exported Day 1 summary only if a matching column exists.
    if hemo is not None and name in hemo.columns:
        vals = safe_num(hemo[name])
        if len(vals): return float(np.nanmedian(vals))
    return fallback

# -----------------------------------------------------------------------------
# 5. OVERVIEW
# -----------------------------------------------------------------------------
if page == "Overview":
    show_source_note("<b>Data provenance:</b> Auricle values below are shown only when an Auricle recording or Day 1 export is available. Missing values are not replaced with synthetic patient readings.")
    hr = get_auricle_metric("Heart_Rate")
    sbp = get_auricle_metric("Systolic_BP")
    dbp = get_auricle_metric("Diastolic_BP")
    mapv = get_auricle_metric("Mean_BP")
    co = get_auricle_metric("Cardiac_Output")
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("Recorded heart rate", f"{hr:.1f} BPM" if hr is not None else "—")
    with c2: st.metric("Recorded systolic BP", f"{sbp:.1f} mmHg" if sbp is not None else "—")
    with c3: st.metric("Recorded diastolic BP", f"{dbp:.1f} mmHg" if dbp is not None else "—")
    with c4: st.metric("Recorded mean BP", f"{mapv:.1f} mmHg" if mapv is not None else "—")
    with c5: st.metric("Dataset cardiac output", f"{co:.2f} L/min" if co is not None else "—")
    st.subheader("System status")
    a,b,c = st.columns(3)
    a.info("**Auricle source**\n\n" + (f"Loaded · {record_fs:g} Hz · {len(record_channels)} channels" if record_df is not None else "Not loaded"))
    b.info("**Synthetic Windkessel**\n\n" + ("Training dataset available" if synthetic_data is not None else "No saved training CSV; simulator remains available"))
    c.info("**AI estimator**\n\n" + ("Saved model loaded" if ai_model is not None else "Model file not found"))
    st.subheader("Project architecture")
    st.markdown("""
    1. **Auricle recorded signals** → ECG, PPG, BP and dataset-provided hemodynamic channels.
    2. **Derived signal features** → calculated only from the loaded recording.
    3. **Synthetic Windkessel simulations** → controlled simulations used to train/test the AI estimator.
    4. **AI parameter estimator** → estimates synthetic model resistance and compliance from simulated waveform features.
    5. **Interactive digital twin** → conceptual cardiovascular schematic and parameter what-if experiments.
    """)
    st.warning("Research prototype only. Not intended for diagnosis, treatment decisions, or real-time clinical monitoring. A single Auricle recording is not a complete patient-specific cardiovascular twin.")

# -----------------------------------------------------------------------------
# 6. LIVE MONITORING: DISPLAY RECORDED DATA, NOT FAKE STREAMING
# -----------------------------------------------------------------------------
elif page == "Live Monitoring":
    st.subheader("Auricle physiological signal viewer")
    if record_df is None:
        st.warning("No Auricle recording is currently loaded. Add the NCC_20_1 WFDB files to the project folder or upload an Auricle CSV in the sidebar.")
    else:
        time_col = "time_s" if "time_s" in record_df.columns else None
        if time_col is None:
            record_df = record_df.copy(); record_df.insert(0,"time_s",np.arange(len(record_df))/float(record_fs or 1000))
            time_col = "time_s"
        duration = float(record_df[time_col].iloc[-1]) if len(record_df)>1 else 0
        c1,c2 = st.columns(2)
        with c1: start_s = st.number_input("Start time (seconds)", min_value=0.0, max_value=max(0.0,duration), value=0.0, step=1.0)
        with c2: window_s = st.slider("Display window (seconds)", 2, 60, 10)
        end_s = min(duration, start_s + window_s)
        view = record_df[(record_df[time_col]>=start_s)&(record_df[time_col]<=end_s)]
        preferred = ["ECG","PPG_Finger","PPG_Ear","Systolic_BP","Diastolic_BP","Mean_BP","Heart_Rate"]
        available = [x for x in preferred if x in view.columns]
        if not available: available = [x for x in record_channels if x in view.columns][:8]
        selected = st.multiselect("Signals to display", available, default=available[:min(4,len(available))])
        if selected:
            fig = make_subplots(rows=len(selected), cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=selected)
            for i,name in enumerate(selected,1):
                fig.add_trace(go.Scattergl(x=view[time_col],y=view[name],mode="lines",name=name,line=dict(width=1.2)),row=i,col=1)
                fig.update_yaxes(title_text=name,row=i,col=1)
            fig.update_layout(height=max(300,190*len(selected)),showlegend=False,margin=dict(l=10,r=10,t=45,b=20),template="plotly_white")
            st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Source: Auricle recorded file · {record_fs:g} Hz · displayed interval {start_s:.1f}–{end_s:.1f} s.")
        st.subheader("Recorded channel summary")
        summary_names = [n for n in ["Heart_Rate","Systolic_BP","Diastolic_BP","Mean_BP","Cardiac_Output","Stroke_Volume","SVR"] if n in record_df.columns]
        if summary_names:
            rows=[]
            for n in summary_names:
                d=describe_signal(record_df[n]); rows.append({"Channel":n,"Mean":d["mean"],"Median":d["median"],"SD":d["std"],"Min":d["min"],"Max":d["max"]})
            st.dataframe(pd.DataFrame(rows).round(3),use_container_width=True,hide_index=True)
        else:
            st.info("No standard cardiovascular channels were found in this recording.")
        show_source_note("This is an offline viewer of recorded data, not a live bedside monitor. The plotted channels retain the original Auricle source provenance.")

# -----------------------------------------------------------------------------
# 7. 3D DIGITAL TWIN: CONCEPTUAL SCHEMATIC
# -----------------------------------------------------------------------------
elif page == "3D Digital Twin":
    st.subheader("Interactive whole-circulation schematic")
    st.caption("Conceptual 3D layout; not patient-specific anatomy, segmented imaging, or computational fluid dynamics.")
    fig=go.Figure()
    # Anatomical landmarks, schematic coordinates only.
    nodes={"Right heart":(-1.2,0.0,0.0),"Left heart":(1.2,0.0,0.0),"Lungs":(0.0,2.0,0.0),"Head & upper body":(0.0,4.0,0.0),"Lower body":(0.0,-3.0,0.0)}
    edges=[("Right heart","Lungs","#2476B8"),("Lungs","Left heart","#C94B4B"),("Left heart","Head & upper body","#C94B4B"),("Left heart","Lower body","#C94B4B"),("Head & upper body","Right heart","#2476B8"),("Lower body","Right heart","#2476B8")]
    for src,dst,color in edges:
        x0,y0,z0=nodes[src]; x1,y1,z1=nodes[dst]
        fig.add_trace(go.Scatter3d(x=[x0,x1],y=[y0,y1],z=[z0,z1],mode="lines+markers",line=dict(color=color,width=8),marker=dict(size=2,color=color),hoverinfo="text",text=[src,dst],showlegend=False))
    for name,(x,y,z) in nodes.items():
        color="#147D83" if "heart" in name.lower() else ("#8A9BA5" if name=="Lungs" else "#D18B42")
        fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode="markers+text",marker=dict(size=13,color=color,line=dict(color="white",width=2)),text=[name],textposition="top center",name=name,hovertemplate=f"{name}<extra>Schematic compartment</extra>"))
    fig.update_layout(height=650,margin=dict(l=0,r=0,t=20,b=0),template="plotly_white",scene=dict(xaxis_visible=False,yaxis_visible=False,zaxis_visible=False,aspectmode="manual",aspectratio=dict(x=1,y=1.5,z=.6)),legend=dict(orientation="h"))
    st.plotly_chart(fig,use_container_width=True)
    c1,c2=st.columns(2)
    c1.markdown("**Red pathway:** oxygenated systemic arterial flow and pulmonary venous return.")
    c2.markdown("**Blue pathway:** systemic venous return and pulmonary arterial flow.")
    if model_pressures is not None:
        st.subheader("Available 0D model pressure outputs")
        st.dataframe(model_pressures.head(100),use_container_width=True)
    else:
        st.info("No Day 1 compartment pressure export found. The 3D schematic is independent of the numerical 0D model output.")

# -----------------------------------------------------------------------------
# 8. WHAT-IF SIMULATOR: EXPLICITLY SYNTHETIC
# -----------------------------------------------------------------------------
elif page == "What-if Simulator":
    st.subheader("Explore a synthetic Windkessel circulation")
    show_source_note("<b>Simulation source:</b> all outputs on this page are generated by the simplified synthetic Windkessel model. They are not measured Auricle values or patient predictions.")
    c1,c2,c3,c4=st.columns(4)
    with c1: R=st.slider("Systemic resistance R",0.5,1.5,1.0,0.05,help="Synthetic model parameter; mmHg·s/mL")
    with c2: C=st.slider("Arterial compliance C",0.8,3.0,1.5,0.1,help="Synthetic model parameter; mL/mmHg")
    with c3: HR=st.slider("Heart rate",55,110,75,1,help="Beats per minute, set for simulation")
    with c4: SV=st.slider("Stroke volume",50,100,70,1,help="mL/beat, set for simulation")
    if st.button("Run synthetic simulation",type="primary"):
        st.session_state["whatif_params"]={"R":R,"C":C,"HR":HR,"SV":SV}
    params=st.session_state.get("whatif_params",{"R":R,"C":C,"HR":HR,"SV":SV})
    try:
        sim=windkessel_sim(**params,duration=10,fs=100)
        p=sim.pressure_mmHg.to_numpy()
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Mean model pressure",f"{np.mean(p):.1f} mmHg")
        m2.metric("Model pulse pressure",f"{np.percentile(p,95)-np.percentile(p,5):.1f} mmHg")
        m3.metric("Model pressure P95",f"{np.percentile(p,95):.1f} mmHg")
        m4.metric("Model cardiac output",f"{params['HR']*params['SV']/1000:.2f} L/min")
        f=go.Figure(); f.add_trace(go.Scatter(x=sim.time_s,y=sim.pressure_mmHg,mode="lines",name="Synthetic arterial pressure",line=dict(color="#147D83",width=2)))
        f.update_layout(template="plotly_white",height=380,xaxis_title="Time (s)",yaxis_title="Model pressure (mmHg)",margin=dict(l=10,r=10,t=25,b=10))
        st.plotly_chart(f,use_container_width=True)
        st.download_button("Download this synthetic simulation CSV",sim.to_csv(index=False).encode(),"synthetic_windkessel_whatif.csv","text/csv")
        st.caption(f"Simulation parameters: R={params['R']}, C={params['C']}, HR={params['HR']} BPM, SV={params['SV']} mL.")
    except Exception as exc:
        st.error(f"Simulation could not run: {exc}")

# -----------------------------------------------------------------------------
# 9. AI PREDICTIONS: SYNTHETIC TRAINING DOMAIN ONLY
# -----------------------------------------------------------------------------
elif page == "AI Predictions":
    st.subheader("Synthetic Windkessel parameter estimator")
    show_source_note("<b>AI provenance:</b> this estimator was trained on synthetic Windkessel simulations. Predictions describe parameters within that simplified simulation domain only; they are not clinical measurements or validated patient-specific estimates.")
    if ai_model is None:
        st.warning("Saved model not found. Expected: Day2_Results/cardiovascular_parameter_estimator.pkl. Run the Day 2 training notebook first.")
    else:
        st.success(f"Loaded estimator: {model_path.name}")
        c1,c2=st.columns(2)
        with c1: ai_hr=st.slider("Synthetic input HR (BPM)",55,110,78,key="ai_hr")
        with c2: ai_sv=st.slider("Synthetic input SV (mL)",50,100,72,key="ai_sv")
        try:
            if windkessel_demo_saved is not None and {"time_s","pressure_mmHg"}.issubset(windkessel_demo_saved.columns):
                wave=windkessel_demo_saved.pressure_mmHg.to_numpy()
                st.caption("Using the saved synthetic Windkessel demonstration waveform, with the HR/SV values selected above as model inputs.")
            else:
                temp=windkessel_sim(R=1.1,C=1.8,hr=ai_hr,sv=ai_sv,duration=8,fs=100)
                wave=temp.pressure_mmHg.to_numpy()
                st.caption("Generated a new synthetic Windkessel waveform for this demonstration.")
            X=feature_row(wave,ai_hr,ai_sv)
            # Preserve training feature order where available.
            if synthetic_data is not None:
                cols=[c for c in FEATURES if c in synthetic_data.columns]
                if len(cols)==len(FEATURES): X=X[cols]
            pred=np.asarray(ai_model.predict(X)).reshape(-1)
            if len(pred)>=2:
                p1,p2=st.columns(2)
                p1.metric("Estimated synthetic resistance",f"{pred[0]:.3f}","mmHg·s/mL")
                p2.metric("Estimated synthetic compliance",f"{pred[1]:.3f}","mL/mmHg")
            st.subheader("Input waveform")
            wf=go.Figure(go.Scatter(y=wave,mode="lines",name="Synthetic pressure")); wf.update_layout(template="plotly_white",height=280,xaxis_title="Sample",yaxis_title="Pressure (mmHg)")
            st.plotly_chart(wf,use_container_width=True)
            st.dataframe(X,use_container_width=True,hide_index=True)
            if feature_importance is not None:
                st.subheader("Synthetic-model feature importance")
                imp=feature_importance.copy()
                st.dataframe(imp,use_container_width=True,hide_index=True)
                name_col=next((c for c in ["feature","Feature","feature_name"] if c in imp.columns),None)
                val_col=next((c for c in ["importance","Importance","feature_importance"] if c in imp.columns),None)
                if name_col and val_col:
                    chart=go.Figure(go.Bar(x=imp[val_col],y=imp[name_col],orientation="h",marker_color="#147D83")); chart.update_layout(template="plotly_white",height=350,yaxis=dict(autorange="reversed"),xaxis_title="Importance")
                    st.plotly_chart(chart,use_container_width=True)
        except Exception as exc:
            st.error(f"AI inference failed. Check the saved model's input feature names/order: {exc}")
    if ai_eval is not None:
        st.subheader("Saved synthetic test-set evaluation")
        st.dataframe(ai_eval,use_container_width=True,hide_index=True)
        st.caption("These metrics evaluate a held-out synthetic simulation test split, not independent clinical data.")

# -----------------------------------------------------------------------------
# 10. VALIDATION: KEEP VALIDATION TRACKS SEPARATE
# -----------------------------------------------------------------------------
elif page == "Validation":
    st.subheader("Validation and model checks")
    st.markdown("#### A. Auricle recorded-data quality summary")
    if record_df is None:
        st.info("Load the Auricle recording to inspect its recorded channel ranges.")
    else:
        names=[n for n in ["Heart_Rate","Systolic_BP","Diastolic_BP","Mean_BP","Cardiac_Output","Stroke_Volume","SVR"] if n in record_df.columns]
        rows=[]
        for n in names:
            d=describe_signal(record_df[n]); rows.append({"Recorded channel":n,"Mean":d["mean"],"SD":d["std"],"Minimum":d["min"],"Maximum":d["max"]})
        if rows: st.dataframe(pd.DataFrame(rows).round(3),use_container_width=True,hide_index=True)
        st.caption("This is descriptive signal inspection, not clinical reference-range validation.")
    st.divider()
    st.markdown("#### B. AI performance on held-out synthetic simulations")
    if ai_eval is not None:
        st.dataframe(ai_eval,use_container_width=True,hide_index=True)
    else:
        st.info("No ai_evaluation.csv found in Day2_Results.")
    st.divider()
    st.markdown("#### C. Numerical 0D model outputs")
    if model_volumes is not None:
        st.write("Volume output preview")
        st.dataframe(model_volumes.head(30),use_container_width=True)
        if len(model_volumes)>1:
            numeric=model_volumes.select_dtypes(include=np.number)
            if numeric.shape[1]>1:
                st.caption("Inspect whether compartment volumes remain positive and whether total blood volume is conserved. Successful ODE integration alone does not establish physiological validity.")
    else:
        st.info("No Day 1 model volume export found.")
    st.warning("Do not directly compare the synthetic Windkessel waveform against the Auricle BP waveform as if they were paired measurements. They are different data sources and are not the same subject or synchronized experiment.")

# -----------------------------------------------------------------------------
# 11. REPORTS: EXPORT ONLY AVAILABLE RESULTS
# -----------------------------------------------------------------------------
elif page == "Reports":
    st.subheader("Download project outputs")
    st.write("Exports are assembled from files available in your local project folders. Missing files are not fabricated.")
    export_items={
        "Auricle / Day 1 hemodynamic summary":hemo,
        "Day 1 model volumes":model_volumes,
        "Day 1 model pressures":model_pressures,
        "Day 1 model flows":model_flows,
        "Synthetic training dataset":synthetic_data,
        "Synthetic AI evaluation":ai_eval,
        "Synthetic feature importance":feature_importance,
        "Synthetic Windkessel demo":windkessel_demo_saved,
    }
    available={k:v for k,v in export_items.items() if v is not None}
    if available:
        for label,df in available.items():
            st.download_button(f"Download {label} (CSV)",df.to_csv(index=False).encode("utf-8"),file_name=label.lower().replace(" ","_").replace("/","_")+".csv",mime="text/csv",key="dl_"+label)
    else:
        st.info("No exported CSV files found yet. Run the Day 1 and Day 2 notebooks to create the result files.")
    # Consolidated provenance manifest.
    manifest={
        "application":"CARDIO TWIN research prototype",
        "auricle_record_loaded":record_df is not None,
        "auricle_sampling_frequency_hz":record_fs,
        "auricle_channels":record_channels,
        "synthetic_training_dataset_loaded":synthetic_data is not None,
        "synthetic_ai_model_loaded":ai_model is not None,
        "clinical_use":False,
        "notes":[
            "Auricle values are recorded dataset values or clearly identified derived calculations.",
            "Windkessel simulations and AI training data are synthetic.",
            "AI predictions are limited to the synthetic model domain.",
            "The 3D visualization is a conceptual schematic, not patient-specific anatomy."
        ]
    }
    st.download_button("Download data provenance manifest (JSON)",json.dumps(manifest,indent=2).encode(),"cardio_twin_provenance.json","application/json")
    st.divider()
    st.markdown("**Suggested research report sections**")
    st.markdown("- Dataset and participant/record description\n- Signal processing and derived measurements\n- Reduced-order Windkessel model and assumptions\n- Synthetic AI training and held-out evaluation\n- Interactive visualization and what-if experiments\n- Validation, limitations, uncertainty and future work")

# -----------------------------------------------------------------------------
# 12. GLOBAL FOOTER
# -----------------------------------------------------------------------------
st.divider()
st.caption("CARDIO TWIN · Educational and research prototype · Not a medical device · Not for diagnosis or treatment decisions")
