import json
from pathlib import Path

import numpy as np
import joblib
import streamlit as st
import shap
import matplotlib.pyplot as plt

# ------------------ Page config ------------------
st.set_page_config(
    page_title="GA–RF Crop Recommender",
    page_icon="🌾",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "ga_rf.pkl"
META_PATH = BASE_DIR / "model_meta.json"
CONF_MAT_PATH = BASE_DIR / "confusion_matrix.png"
GLOBAL_SHAP_PATH = BASE_DIR / "shap_global_bar.png"


# ------------------ Load model + meta ------------------
@st.cache_resource(show_spinner=False)
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    classes = meta["classes"]
    selected_features = meta["selected_features"]
    test_metrics = meta.get("test_metrics", {})

    return model, classes, selected_features, test_metrics


@st.cache_resource(show_spinner=False)
def get_explainer(_m):
    try:
        return shap.TreeExplainer(_m)
    except Exception:
        return None


model, CLASSES, BEST_FEATURES, TEST_METRICS = load_model_and_meta()
explainer = get_explainer(model)


# ------------------ Scenario presets ------------------
PRESETS = {
    "Custom (start from scratch)": {
        "p": 35,
        "k": 40,
        "temperature": 26.0,
        "humidity": 70,
        "rainfall": 200,
        "yield_z": 0.0,
        "temp_range": 8.0,
    },
    "Rice – warm & high rainfall": {
        "p": 40,
        "k": 50,
        "temperature": 28.0,
        "humidity": 80,
        "rainfall": 280,
        "yield_z": 0.5,
        "temp_range": 8.0,
    },
    "Maize – hot & moderate rainfall": {
        "p": 35,
        "k": 45,
        "temperature": 30.0,
        "humidity": 65,
        "rainfall": 180,
        "yield_z": 0.3,
        "temp_range": 10.0,
    },
    "Beans – mild & wet": {
        "p": 30,
        "k": 40,
        "temperature": 22.0,
        "humidity": 75,
        "rainfall": 220,
        "yield_z": 0.2,
        "temp_range": 7.0,
    },
    "Cotton – hot & dry": {
        "p": 30,
        "k": 50,
        "temperature": 32.0,
        "humidity": 50,
        "rainfall": 120,
        "yield_z": 0.1,
        "temp_range": 12.0,
    },
    "Groundnuts – semi-arid": {
        "p": 25,
        "k": 40,
        "temperature": 30.0,
        "humidity": 55,
        "rainfall": 140,
        "yield_z": 0.2,
        "temp_range": 11.0,
    },
    "Soyabeans – temperate & humid": {
        "p": 35,
        "k": 45,
        "temperature": 24.0,
        "humidity": 75,
        "rainfall": 210,
        "yield_z": 0.3,
        "temp_range": 7.0,
    },
}


# ------------------ Session-state helpers ------------------
def init_state():
    ss = st.session_state
    if "scenario" not in ss:
        ss.scenario = "Custom (start from scratch)"
    if "last_scenario" not in ss:
        ss.last_scenario = ss.scenario

    # Initialise feature values from preset if they don't exist yet
    for feat, val in PRESETS[ss.scenario].items():
        if feat not in ss:
            ss[feat] = val


def apply_preset(scenario_name: str):
    ss = st.session_state
    preset = PRESETS[scenario_name]
    for feat, val in preset.items():
        ss[feat] = val


# ------------------ Prediction + SHAP helpers ------------------
def predict_and_explain(feature_vector: np.ndarray):
    proba = model.predict_proba(feature_vector)[0]
    class_idx = int(np.argmax(proba))
    predicted_crop = CLASSES[class_idx]

    top_idx = np.argsort(proba)[::-1][:3]
    top_crops = [(CLASSES[i], float(proba[i])) for i in top_idx]

    local_shap = None
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(feature_vector)
            if isinstance(shap_values, list):
                local_shap = shap_values[class_idx][0]
            else:
                local_shap = shap_values[0]
        except Exception:
            local_shap = None

    return predicted_crop, top_crops, local_shap


def plot_top3_bar(top_crops):
    labels = [name for name, _ in top_crops]
    values = [prob * 100 for _, prob in top_crops]

    fig, ax = plt.subplots()
    ax.barh(labels, values)
    ax.set_xlabel("Probability (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.1f}%", va="center")
    fig.tight_layout()
    return fig


def plot_local_shap(local_shap, feature_names):
    # Make sure SHAP values are a flat 1D array
    values = np.array(local_shap).flatten()
    feature_names = np.array(feature_names)

    # Align lengths just in case SHAP returns extra values
    n = min(len(values), len(feature_names))
    values = values[:n]
    feature_names = feature_names[:n]

    # Order features by absolute impact
    order = np.argsort(np.abs(values))[::-1]
    values = values[order]
    feature_names = feature_names[order]

    colors = ["tab:red" if v < 0 else "tab:blue" for v in values]

    fig, ax = plt.subplots()
    ax.bar(feature_names, values, color=colors)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_ylabel("SHAP contribution")
    ax.set_title("Local explanation for this recommendation")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    return fig


def shap_bullets(local_shap, feature_names, crop_name):
    if local_shap is None:
        return ["Detailed SHAP explanation is not available in this run."]

    local_shap = np.array(local_shap).flatten()
    feature_names = np.array(feature_names)

    n = min(len(local_shap), len(feature_names))
    local_shap = local_shap[:n]
    feature_names = feature_names[:n]

    pairs = list(zip(feature_names, local_shap))
    pairs.sort(key=lambda x: abs(float(x[1])), reverse=True)

    bullets = []
    for feat, val in pairs[:3]:
        val = float(val)
        if val > 0:
            bullets.append(f"{feat} pushes the model towards **{crop_name}**.")
        else:
            bullets.append(f"{feat} slightly reduces the score for **{crop_name}**.")
    return bullets




# ------------------ Layout ------------------
st.title("GA–RF Crop Recommendation Assistant")
st.caption(
    "Genetic-Algorithm-optimised Random Forest model using soil nutrients, "
    "weather patterns and yield signal."
)

init_state()
ss = st.session_state

col_left, col_right = st.columns([1.1, 1.4])

# ------------ Left: inputs ------------
with col_left:
    st.subheader("Field setup")

    scenario = st.selectbox(
        "Scenario",
        list(PRESETS.keys()),
        index=list(PRESETS.keys()).index(ss.scenario),
        key="scenario",
    )

    # Detect change and apply preset
    if ss.scenario != ss.last_scenario:
        apply_preset(ss.scenario)
        ss.last_scenario = ss.scenario

    if st.button("Reset to scenario defaults"):
        apply_preset(ss.scenario)

    st.markdown("### Climate")

    st.slider(
        "Temperature (°C)",
        min_value=10.0,
        max_value=45.0,
        step=0.5,
        key="temperature",
    )
    st.slider(
        "Temperature range (°C, day–night difference)",
        min_value=0.0,
        max_value=20.0,
        step=0.5,
        key="temp_range",
    )
    st.slider(
        "Humidity (%)",
        min_value=20,
        max_value=100,
        step=1,
        key="humidity",
    )
    st.slider(
        "Seasonal rainfall (mm)",
        min_value=0,
        max_value=400,
        step=10,
        key="rainfall",
    )

    st.markdown("### Soil nutrients")

    st.slider(
        "Soil phosphorus (P index)",
        min_value=0,
        max_value=80,
        step=5,
        key="p",
    )
    st.slider(
        "Soil potassium (K index)",
        min_value=0,
        max_value=100,
        step=5,
        key="k",
    )

    st.markdown("### Yield / market signal")
    st.slider(
        "Expected yield / market signal (z-score)",
        min_value=-2.0,
        max_value=2.0,
        step=0.1,
        key="yield_z",
    )

    predict_clicked = st.button("🌱 Recommend best crop", type="primary")


# Build feature vector from state (always in correct order)
feature_vector = np.array([[ss[f] for f in BEST_FEATURES]])

# ------------ Right: output ------------
with col_right:
    if not predict_clicked and "top_crops" not in ss:
        st.subheader("How to use this tool")
        st.markdown(
            """
1. Choose a **scenario** on the left or keep `Custom`.
2. Adjust the **climate**, **soil**, and **yield** sliders.
3. Click **“Recommend best crop”** to see the suggestion and explanations.
            """
        )
    else:
        # Run prediction when button clicked
        if predict_clicked:
            pred, top_crops, local_shap = predict_and_explain(feature_vector)
            ss.predicted_crop = pred
            ss.top_crops = top_crops
            ss.local_shap = local_shap
            ss.last_inputs = {f: ss[f] for f in BEST_FEATURES}
            ss.last_scenario_label = ss.scenario

        # Use stored results
        top_crops = ss.top_crops
        local_shap = ss.local_shap
        pred_crop = ss.predicted_crop
        last_inputs = ss.last_inputs
        scenario_label = ss.last_scenario_label

        st.subheader("Recommended crop")
        best_name, best_prob = top_crops[0]
        st.markdown(f"### 🥇 {best_name}")
        st.write(f"**Confidence:** {best_prob * 100:.1f} %")

        st.caption(
            f"Scenario: **{scenario_label}**  \n"
            f"Temperature {last_inputs['temperature']}°C, "
            f"Humidity {last_inputs['humidity']}%, "
            f"Rainfall {last_inputs['rainfall']} mm, "
            f"P={last_inputs['p']}, K={last_inputs['k']}, "
            f"Yield signal={last_inputs['yield_z']:.1f}, "
            f"Temp range={last_inputs['temp_range']}°C."
        )

        st.markdown("#### Top 3 candidate crops")
        fig_top3 = plot_top3_bar(top_crops)
        st.pyplot(fig_top3)

        st.markdown("#### Key reasons")
        for b in shap_bullets(local_shap, BEST_FEATURES, pred_crop):
            st.markdown(f"- {b}")

# ------------ Advanced sections ------------
st.markdown("---")

exp_local = st.expander("🔍 Detailed local explanation (SHAP)", expanded=False)
with exp_local:
    if ss.get("local_shap") is not None:
        fig_local = plot_local_shap(ss.local_shap, BEST_FEATURES)
        st.pyplot(fig_local)
    else:
        st.info(
            "Local SHAP values are not available. "
            "This may happen if SHAP could not run in the current environment."
        )

exp_global = st.expander("📊 Global model behaviour & performance", expanded=False)
with exp_global:
    if TEST_METRICS:
        st.markdown("**Test-set performance**")
        st.write(
            f"- Accuracy: `{TEST_METRICS.get('accuracy', 0):.3f}`  \n"
            f"- Macro F1: `{TEST_METRICS.get('macro_f1', TEST_METRICS.get('macro_F1', 0)):.3f}`"
        )

    if CONF_MAT_PATH.exists():
        st.markdown("**Confusion matrix (test set)**")
        st.image(str(CONF_MAT_PATH))
    else:
        st.info("Confusion matrix image not found.")

    if GLOBAL_SHAP_PATH.exists():
        st.markdown("**Global feature importance (SHAP)**")
        st.image(str(GLOBAL_SHAP_PATH))
    else:
        st.info("Global SHAP plot not found.")
