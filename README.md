# Explainable Crop Prediction (GA-RF + Multi-Source Data)

**Goal**: Recommend suitable crops using ICAR agronomic features, Irish Open-Meteo weather, and Eurostat yield/production signals. Add SHAP/LIME explanations.

## How to run
1. `pip install -r requirements.txt`
2. Open `notebooks/main.ipynb` and run cells end-to-end.
3. Trained artifacts saved under `models/`.
4. (Optional) `streamlit run streamlit_app/app.py`.

## Repo
- `data/raw`: input CSVs
- `data/processed`: feature tables
- `src`: reusable feature engineering, GA search, modeling, XAI
- `reports/figures`: plots (SHAP/LIME, confusion matrices)
- `streamlit_app`: simple demo UI
