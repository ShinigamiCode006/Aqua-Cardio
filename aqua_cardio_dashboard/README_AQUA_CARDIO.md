# AQUA CARDIO – Streamlit cardiovascular digital twin

## Run on Windows

```bat
conda activate busbra310
cd /d C:\Projects\New_Hussle\cardio_twin_dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Data locations
The app expects the existing project data at `C:\Projects\New_Hussle`:
- `NCC_20_1` WFDB record (or upload a CSV from the sidebar)
- `Day1_Results\` exported Day 1 CSV files
- `Day2_Results\` synthetic Windkessel CSVs and `cardiovascular_parameter_estimator.pkl`

## Realistic 3D heart asset
The app supports a user-supplied, properly licensed `.glb` anatomical heart model. Create `C:\Projects\New_Hussle\models\` and place the file there as `heart.glb`, or upload a `.glb`/`.gltf` in the 3D Digital Twin page. The app embeds the uploaded asset in the viewer; the model-viewer web component is loaded from a CDN, so the 3D viewer needs an internet connection. If no model is provided, the app displays a clearly labelled schematic fallback.

Use a model whose licence permits your intended use and redistribution before putting it in a public GitHub repository or deployed app. The 3D asset is visual only; it is not patient-specific anatomy or derived from Auricle.

## Data provenance
- **Auricle:** recorded dataset signals and dataset-provided channels.
- **Derived:** calculations from recorded signals.
- **Synthetic:** Windkessel simulations and synthetic training/evaluation data.
- **AI:** trained on synthetic Windkessel data; estimates parameters only within that simulation domain.

This is an educational/research prototype, not a medical device or clinical monitor.
