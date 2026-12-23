# 💙 Aqua Cardio
### AI-Assisted Cardiovascular Digital Twin for Physiological Simulation and Visualization

<p align="center">
  <strong>Biomedical Engineering | Computational Physiology | Artificial Intelligence | 3D Visualization</strong>
</p>

---

## 🫀 Project Overview

**Aqua Cardio** is an interactive cardiovascular digital twin project designed to simulate, visualize, and explore the behavior of the human cardiovascular system using mathematical modelling, physiological data analysis, and artificial intelligence.

The project aims to develop a virtual representation of cardiovascular physiology, integrating the heart, arteries, and veins into a computational framework.

Users can explore cardiovascular parameters, investigate physiological relationships, and perform what-if simulations by modifying selected model inputs.

The project combines biomedical engineering principles with computational modelling and interactive visualization.

## 🎯 Project Objectives

- Develop a computational representation of the cardiovascular system.
- Simulate cardiovascular pressure, flow, and hemodynamic behavior.
- Explore arterial resistance and compliance using mathematical models.
- Analyze recorded physiological data.
- Investigate AI-assisted cardiovascular parameter estimation.
- Build an interactive 3D cardiovascular visualization.
- Develop an accessible dashboard for physiological exploration.

## ⚙️ Key Features

### 1. Cardiovascular Data Analysis
- Physiological signal exploration.
- Data preprocessing and visualization.
- Analysis of available recorded cardiovascular data.
- Extraction of relevant physiological parameters.

### 2. Cardiovascular Digital Twin
- Mathematical cardiovascular modelling.
- Windkessel-based arterial pressure simulation.
- Heart-rate and stroke-volume parameterization.
- Exploration of vascular resistance and compliance.
- Simulated pressure and blood-flow dynamics.

### 3. AI-Assisted Parameter Estimation
- Machine-learning-based parameter estimation.
- Model development using simulation-derived data.
- Evaluation of predictive performance.
- Exploration of relationships between cardiovascular parameters.

### 4. 3D Cardiovascular Visualization
- Interactive 3D heart representation.
- Visualization of systemic arteries and veins.
- Animated circulation concepts.
- Integration of physiological simulation outputs.

### 5. Interactive Dashboard
- Cardiovascular overview.
- Recorded signal viewer.
- 3D digital twin.
- What-if simulation.
- AI prediction interface.
- Validation and reporting.

*Features are under active development; availability depends on the current implementation.*

## 🧬 System Architecture

```text
        Physiological Data
                |
                v
       Data Preprocessing
                |
                v
     Cardiovascular Parameters
                |
                v
      Mathematical Modelling
                |
       +--------+--------+
       |                 |
       v                 v
  Windkessel         Cardiac Cycle
    Model               Model
       |                 |
       +--------+--------+
                |
                v
       Simulation Engine
                |
       +--------+--------+
       |                 |
       v                 v
   AI Estimation     3D Visualization
       |                 |
       +--------+--------+
                |
                v
       Interactive Dashboard
```

## 📐 Mathematical Foundation

Aqua Cardio uses cardiovascular modelling concepts to explore hemodynamic behavior.

**Cardiac Output**

\[
CO=HR\times SV
\]

Where:
- CO = Cardiac output
- HR = Heart rate
- SV = Stroke volume

**Windkessel Model**

\[
C_a\frac{dP_a}{dt}
=
Q_{in}-\frac{P_a-P_v}{R_s}
\]

Where:
- \(C_a\) = Arterial compliance
- \(P_a\) = Arterial pressure
- \(P_v\) = Venous pressure
- \(R_s\) = Systemic vascular resistance
- \(Q_{in}\) = Cardiac inflow

**Pressure–Flow Relationship**

\[
Q=\frac{\Delta P}{R}
\]

These equations provide a foundation for cardiovascular simulation and physiological experimentation.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Scientific Computing | NumPy, SciPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Plotly |
| Dashboard | Streamlit |
| 3D Visualization | Plotly 3D / compatible 3D assets |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
Aqua-Cardio/
│
├── Digital_Twin_01_Data_Exploration.ipynb
├── Cardiovascular_Digital_Twin_02_AI_3D.ipynb
├── Digital_Twin_03_Dashboard.ipynb
│
├── aqua_cardio_dashboard/
│   ├── app.py
│   └── requirements.txt
│
├── cardio_twin_dashboard/
│   ├── app.py
│   └── requirements.txt
│
├── cardiovascular_dashboard.py
│
├── Datasets/
├── Day1_Results/
├── Day2_Results/
├── Papers/
│
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ShinigamiCode006/Aqua-Cardio.git

cd Aqua-Cardio
```

### 2. Create a virtual environment

```bash
python -m venv aqua_env
```

Activate it:

**Windows**

```bash
aqua_env\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r aqua_cardio_dashboard/requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run aqua_cardio_dashboard/app.py
```

Open the local URL displayed in your terminal.

*Note: Additional dependencies or dataset files may be required depending on the dashboard features being used.*

## 📊 Development Roadmap

- [x] Initial cardiovascular data exploration.
- [x] Initial AI and 3D visualization notebook.
- [x] Initial Streamlit dashboard development.
- [x] Recovery and restoration of the three research notebooks.
- [ ] Modular cardiovascular simulation engine.
- [ ] Extended heart–arterial–venous model.
- [ ] Interactive physiological parameter experiments.
- [ ] Integrated 3D cardiovascular visualization.
- [ ] AI model evaluation and improvement.
- [ ] Physiological validation and sensitivity analysis.
- [ ] Final portfolio-ready application.

## 🔬 Scientific Scope and Limitations

Aqua Cardio is an academic and research-oriented computational prototype.

- Recorded physiological data, derived measurements, and synthetic simulations are treated as distinct data sources.
- AI models trained on synthetic simulations estimate model-generated parameters and are not automatically clinically generalizable.
- The 3D heart is a visualization component, not a patient-specific anatomical reconstruction.
- ECG signals alone do not directly measure cardiac output.
- The application is not intended for diagnosis, treatment decisions, or clinical monitoring.

Further physiological validation and comparison with appropriate reference datasets are necessary before clinical applications can be considered.

## 👨‍🔬 Project Domain

**Biomedical Engineering | Cardiovascular Physiology | Digital Health | Computational Modelling | AI in Healthcare**

Developed as an academic biomedical engineering project exploring the integration of physiological modelling, artificial intelligence, and interactive cardiovascular visualization.

## 📌 Repository

GitHub: https://github.com/ShinigamiCode006/Aqua-Cardio

---

*Building a computational bridge between cardiovascular physiology and interactive digital simulation.* 💙
