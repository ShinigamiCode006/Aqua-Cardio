"""CARDIO TWIN — clinical-style cardiovascular digital-twin prototype.

Data provenance is deliberately separated:
  1) Auricle: recorded signals / dataset-provided channels.
  2) Derived: calculations from Auricle signals (e.g. ECG-derived HR).
  3) Synthetic: Windkessel simulations and AI model trained on synthetic data.
This is a research prototype, not a clinical monitoring or diagnostic device.
"""
from pathlib import Path
import io, json, zipfile, warnings, base64, html
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit.components.v1 as components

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
st.set_page_config(page_title="AQUA CARDIO | Cardiovascular Digital Twin", page_icon="🫀", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { --navy:#103B5C; --deep:#082D4B; --blue:#187EAE; --cyan:#59C7DF; --aqua:#DDF7FA; --ink:#123B59; --muted:#54758B; }
.stApp { background: linear-gradient(135deg,#EAFBFF 0%,#D8F3FA 38%,#EFFBFF 70%,#D4EDF8 100%); color:var(--ink); }
.block-container {padding-top:1.15rem; padding-bottom:2rem; max-width:1540px; position:relative; z-index:1;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#D8F2F8 0%,#EAF9FC 55%,#D5EEF7 100%); border-right:1px solid #B9DFEA;}
[data-testid="stMetric"] {background:rgba(255,255,255,.76); border:1px solid rgba(112,190,211,.42); padding:14px 16px; border-radius:16px; box-shadow:0 8px 24px rgba(29,105,139,.07);}
[data-testid="stMetricLabel"] {color:#426C85;}
[data-testid="stMetricValue"] {color:#103B5C;}
.stButton>button, .stDownloadButton>button {border-radius:13px; border:1px solid #8BCDDD; background:linear-gradient(110deg,#D9F7FB,#BDEBF5); color:#103B5C; font-weight:650;}
.stButton>button:hover, .stDownloadButton>button:hover {border-color:#299FC0; color:#082D4B; box-shadow:0 5px 18px rgba(27,132,169,.15);}
.stSlider [data-baseweb="slider"] div {background-color:#2D9FC0;}
.card-note {background:rgba(255,255,255,.72); border:1px solid #B9E3ED; border-left:4px solid #269FC0; padding:12px 15px; border-radius:13px; color:#173F5B; box-shadow:0 6px 20px rgba(29,105,139,.05);}
.source-tag {font-size:.76rem; font-weight:750; color:#1684A8; letter-spacing:.12em;}
.small-muted {font-size:.82rem; color:#54758B;}
h1,h2,h3,h4,p, label {color:#103B5C;}
[data-testid="stHeader"] {background:rgba(234,251,255,.72);}
.aqua-hero {position:relative; overflow:hidden; padding:25px 28px; border-radius:22px; margin:8px 0 22px; background:linear-gradient(115deg,rgba(255,255,255,.88),rgba(190,237,247,.82) 48%,rgba(126,205,226,.65)); border:1px solid rgba(104,184,208,.55); box-shadow:0 14px 36px rgba(21,103,139,.12);}
.aqua-hero:before {content:''; position:absolute; width:280px;height:280px;border-radius:50%;right:-70px;top:-150px;background:radial-gradient(circle,rgba(255,255,255,.85),rgba(88,193,220,.08) 68%,transparent 70%);animation:floatOrb 8s ease-in-out infinite;}
.aqua-hero h1 {font-size:clamp(1.8rem,4vw,3rem); line-height:1.05; margin:0; color:#0B3555; letter-spacing:.02em;}
.aqua-hero p {margin:9px 0 0;color:#386B85;font-size:1rem;max-width:720px;}
.aqua-kicker {font-size:.72rem;font-weight:800;letter-spacing:.16em;color:#1686A7;margin-bottom:9px;}
.aqua-heartbeat {width:100%;height:42px;margin-top:12px;opacity:.9;}
.aqua-heartbeat path {stroke:#148BB1;stroke-width:3;fill:none;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:500;stroke-dashoffset:500;animation:drawPulse 3s linear infinite;}
.water-bubbles {pointer-events:none;position:fixed;inset:0;overflow:hidden;z-index:0;opacity:.34;}
.water-bubbles i {position:absolute;bottom:-90px;width:18px;height:18px;border:1px solid rgba(52,159,194,.45);border-radius:50%;background:radial-gradient(circle at 30% 28%,rgba(255,255,255,.95),rgba(94,194,218,.13) 58%,rgba(255,255,255,.05));animation:rise 17s linear infinite;}
.water-bubbles i:nth-child(1){left:8%;width:13px;height:13px;animation-duration:19s;}
.water-bubbles i:nth-child(2){left:24%;width:24px;height:24px;animation-duration:24s;animation-delay:3s;}
.water-bubbles i:nth-child(3){left:48%;width:10px;height:10px;animation-duration:16s;animation-delay:6s;}
.water-bubbles i:nth-child(4){left:71%;width:20px;height:20px;animation-duration:22s;animation-delay:2s;}
.water-bubbles i:nth-child(5){left:91%;width:14px;height:14px;animation-duration:18s;animation-delay:5s;}
@keyframes rise {0%{transform:translateY(0) translateX(0);opacity:0}12%{opacity:.8}85%{opacity:.55}100%{transform:translateY(-115vh) translateX(35px);opacity:0}}
@keyframes floatOrb {0%,100%{transform:translateY(0)}50%{transform:translateY(22px)}}
@keyframes drawPulse {0%{stroke-dashoffset:500}55%{stroke-dashoffset:0}100%{stroke-dashoffset:-500}}
@media (prefers-reduced-motion: reduce) {.water-bubbles i,.aqua-heartbeat path,.aqua-hero:before{animation:none!important}}
</style>
<div class="water-bubbles" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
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
st.sidebar.markdown("# 🫧 AQUA CARDIO")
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
st.markdown("""
<div class="aqua-hero">
  <div class="aqua-kicker">AQUA CARDIO · DIGITAL PHYSIOLOGY LAB</div>
  <h1>Explore the rhythm<br/>of the cardiovascular system.</h1>
  <p>Recorded physiology, reduced-order hemodynamics and synthetic-data AI — presented in an ocean-inspired interactive workspace.</p>
  <svg class="aqua-heartbeat" viewBox="0 0 900 50" preserveAspectRatio="none" aria-label="Decorative heartbeat line"><path d="M0 26 L180 26 L205 26 L220 13 L235 40 L253 3 L273 45 L290 26 L410 26 L435 26 L450 13 L465 40 L483 3 L503 45 L520 26 L640 26 L665 26 L680 13 L695 40 L713 3 L733 45 L750 26 L900 26"/></svg>
</div>
""", unsafe_allow_html=True)
st.title(page)
st.caption("Research prototype · Recorded, derived and synthetic data remain separately identified.")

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
    st.subheader("Anatomical heart and whole-circulation explorer")
    st.caption("Hybrid presentation: a realistic anatomical heart asset, surrounded by an interactive circulation schematic. The schematic is conceptual, not patient-specific anatomy or CFD.")
    model_dir = PROJECT_DIR / "models"
    model_path_local = model_dir / "heart.glb"
    uploaded_model = st.file_uploader("Optional: upload a licensed anatomical heart model (.glb or .gltf)", type=["glb", "gltf"], key="heart_model_upload")
    model_bytes = uploaded_model.getvalue() if uploaded_model is not None else (model_path_local.read_bytes() if model_path_local.exists() else None)
    if model_bytes:
        mime = "model/gltf-binary" if (uploaded_model.name if uploaded_model else model_path_local.name).lower().endswith(".glb") else "model/gltf+json"
        encoded = base64.b64encode(model_bytes).decode("ascii")
        model_uri = f"data:{mime};base64,{encoded}"
        viewer_html = f"""<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><script type="module" src="https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js"></script><style>html,body{{margin:0;background:linear-gradient(145deg,#e8fbff,#c8edf7);font-family:Arial,sans-serif}}.wrap{{height:590px;border:1px solid #a9dce9;border-radius:20px;overflow:hidden;background:radial-gradient(ellipse at 50% 40%,rgba(255,255,255,.95),rgba(126,207,227,.22) 62%,rgba(209,244,250,.9))}}model-viewer{{width:100%;height:100%;--poster-color:transparent;--progress-bar-color:#168db2;--progress-bar-height:3px}}.hint{{position:absolute;bottom:12px;left:16px;color:#285a76;font-size:12px;background:#ffffffbb;padding:7px 10px;border-radius:10px}}</style></head><body><div class="wrap"><model-viewer src="{model_uri}" camera-controls auto-rotate rotation-per-second="14deg" shadow-intensity="1" exposure="1.05" environment-image="neutral" interaction-prompt="auto" ar="false" style="background:transparent"></model-viewer></div></body></html>"""
        components.html(viewer_html, height=610, scrolling=False)
        st.success("3D anatomical asset loaded. Drag to rotate, scroll to zoom.")
        st.caption("The 3D heart model is an external/user-supplied visual asset. It is not generated from the Auricle recording.")
    else:
        st.info("No anatomical GLB asset found yet. The interactive circulation schematic below remains available. To add a realistic heart, place a properly licensed file at C:\\Projects\\New_Hussle\\models\\heart.glb or upload it above.")
        # Stylized heart placeholder with connected chambers: explicitly schematic.
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter3d(
    x=[-0.45,-0.55,-0.25,0.0,0.28,0.52,0.45,0.15,-0.15,-0.45],
    y=[0.25,0.65,0.9,0.75,0.9,0.55,0.1,-0.35,-0.35,0.25],
    z=[0]*10,
    mode="lines",
    line=dict(color="#279BC0", width=9),
    name="Heart silhouette"
))
        fig_h.add_trace(go.Scatter3d(x=[-0.23,0.22],y=[0.35,0.35],z=[0.12,0.12],mode="markers+text",marker=dict(size=13,color=["#287FC1","#D45C70"]),text=["Right side","Left side"],textposition="bottom center",name="Chambers (schematic)"))
        fig_h.update_layout(height=380,template="plotly_white",margin=dict(l=0,r=0,t=10,b=0),scene=dict(xaxis_visible=False,yaxis_visible=False,zaxis_visible=False,aspectmode="data"),showlegend=False)
        st.plotly_chart(fig_h,use_container_width=True)
    st.subheader("Whole cardiovascular circulation")
    st.caption("Blue = venous return and pulmonary arterial pathway · Red = pulmonary venous return and systemic arterial pathway.")
    fig=go.Figure()
    nodes={"Right heart":(-1.2,0.0,0.0),"Left heart":(1.2,0.0,0.0),"Lungs":(0.0,2.0,0.0),"Head & upper body":(0.0,4.0,0.0),"Lower body":(0.0,-3.0,0.0)}
    edges=[("Right heart","Lungs","#258BC5"),("Lungs","Left heart","#D45B70"),("Left heart","Head & upper body","#D45B70"),("Left heart","Lower body","#D45B70"),("Head & upper body","Right heart","#258BC5"),("Lower body","Right heart","#258BC5")]
    for src,dst,color in edges:
        x0,y0,z0=nodes[src]; x1,y1,z1=nodes[dst]
        fig.add_trace(go.Scatter3d(x=[x0,x1],y=[y0,y1],z=[z0,z1],mode="lines",line=dict(color=color,width=10),hovertemplate=f"{src} → {dst}<extra>Conceptual pathway</extra>",showlegend=False))
    for name,(x,y,z) in nodes.items():
        color="#167EA8" if "heart" in name.lower() else ("#7FC8DA" if name=="Lungs" else "#80AFC5")
        fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode="markers+text",marker=dict(size=13,color=color,line=dict(color="white",width=2)),text=[name],textposition="top center",name=name,hovertemplate=f"{name}<extra>Conceptual compartment</extra>"))
    fig.update_layout(height=590,margin=dict(l=0,r=0,t=15,b=0),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",scene=dict(xaxis_visible=False,yaxis_visible=False,zaxis_visible=False,aspectmode="manual",aspectratio=dict(x=1,y=1.5,z=.6)),legend=dict(orientation="h"))
    st.plotly_chart(fig,use_container_width=True)
    c1,c2=st.columns(2)
    c1.markdown("**Oxygenated pathway:** pulmonary veins → left heart → systemic arteries.")
    c2.markdown("**Deoxygenated pathway:** systemic veins → right heart → pulmonary arteries.")
    if model_pressures is not None:
        st.subheader("Available 0D model pressure outputs")
        st.dataframe(model_pressures.head(100),use_container_width=True)
    else:
        st.info("No Day 1 compartment pressure export found. The anatomical viewer and circulation schematic are independent of numerical 0D outputs.")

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
        "application":"AQUA CARDIO research prototype",
        "auricle_record_loaded":record_df is not None,
        "auricle_sampling_frequency_hz":record_fs,
        "auricle_channels":record_channels,
        "synthetic_training_dataset_loaded":synthetic_data is not None,
        "synthetic_ai_model_loaded":ai_model is not None,
        "anatomical_heart_asset_available":(PROJECT_DIR / "models" / "heart.glb").exists(),
        "clinical_use":False,
        "notes":[
            "Auricle values are recorded dataset values or clearly identified derived calculations.",
            "Windkessel simulations and AI training data are synthetic.",
            "AI predictions are limited to the synthetic model domain.",
            "The 3D heart asset, if supplied, is a visualization asset and is not derived from the Auricle recording; circulation paths are conceptual, not CFD."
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
st.caption("AQUA CARDIO · Educational and research prototype · Not a medical device · Not for diagnosis or treatment decisions")
