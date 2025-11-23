import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import pickle
import joblib
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

st.title("🎓 Student Performance — Interactive Dashboard & Predictor")

PROJECT_ROOT = os.path.abspath(os.getcwd())
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ------------------------- Helpers ---------------------------------

def load_model(path_candidates):
    for p in path_candidates:
        if os.path.exists(p):
            try:
                return joblib.load(p)
            except Exception:
                with open(p, 'rb') as f:
                    return pickle.load(f)
    return None


def safe_load_json(p):
    if os.path.exists(p):
        with open(p, 'r') as f:
            return json.load(f)
    return None


def get_df(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def predict_from_input(user_df, model, encoders, scaler, encoded_columns):
    # Apply encoders if any
    X = user_df.copy()
    # If encoders is a dict mapping original categorical to LabelEncoder or dict info
    if encoders is not None:
        for col, enc in encoders.items():
            if col in X.columns:
                try:
                    if hasattr(enc, 'transform'):
                        X[col + '_encoded'] = enc.transform(X[col])
                        X = X.drop(columns=[col])
                    elif isinstance(enc, dict) and enc.get('type') == 'onehot':
                        # create dummy columns
                        for dcol in enc['columns']:
                            X[dcol] = 0
                        # set selected value if present
                        val = X.loc[0, col]
                        # find which dummy column corresponds to val
                        # original_values list tells mapping order
                        if val in enc['original_values']:
                            # if drop_first used, ensure mapping
                            try:
                                idx = list(enc['original_values']).index(val)
                                # If drop_first, the first value is dropped. We need to map accordingly
                                # We'll attempt to match column names that contain the value string
                                for dcol in enc['columns']:
                                    if str(val) in dcol:
                                        X.loc[0, dcol] = 1
                            except Exception:
                                pass
                        X = X.drop(columns=[col])
                except Exception:
                    pass
    # Ensure all encoded_columns exist; if not, add with 0
    for c in encoded_columns:
        if c not in X.columns:
            X[c] = 0
    # Reorder
    X = X[encoded_columns]
    # Scale if scaler provided
    if scaler is not None:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
    else:
        X_scaled = X
    preds = model.predict(X_scaled)
    return preds

# ------------------------- Load artifacts --------------------------
model = load_model([
    os.path.join(MODELS_DIR, 'linear_regression_model.pkl'),
    os.path.join(MODELS_DIR, 'linear_regression_model.joblib'),
    os.path.join(MODELS_DIR, 'model.pkl'),
    os.path.join(MODELS_DIR, 'model.joblib')
])

feature_names = safe_load_json(os.path.join(MODELS_DIR, 'feature_names.json')) or {}
encoders = None
scaler = None
try:
    if os.path.exists(os.path.join(MODELS_DIR, 'feature_encoders.pkl')):
        with open(os.path.join(MODELS_DIR, 'feature_encoders.pkl'), 'rb') as f:
            encoders = pickle.load(f)
    if os.path.exists(os.path.join(MODELS_DIR, 'feature_scaler.pkl')):
        with open(os.path.join(MODELS_DIR, 'feature_scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
except Exception as e:
    st.warning(f"Could not load encoders/scaler: {e}")

# Load processed feature columns if available
X_encoded = get_df(os.path.join(DATA_DIR, 'X_encoded.csv'))
X_scaled = get_df(os.path.join(DATA_DIR, 'X_scaled.csv'))
clean_df = get_df(os.path.join(DATA_DIR, 'student_data_clean.csv'))
feature_importance = get_df(os.path.join(PROJECT_ROOT, 'feature_importance.csv'))

all_features = feature_names.get('all_features') if feature_names else (list(X_encoded.columns) if X_encoded is not None else [])
numerical_features = feature_names.get('numerical_features', []) if feature_names else []
categorical_features = feature_names.get('categorical_features', []) if feature_names else []

if all_features is None:
    all_features = list(X_encoded.columns) if X_encoded is not None else []

# ------------------------- Layout ----------------------------------

st.sidebar.header("Prediction Inputs")
st.sidebar.markdown("Provide student attributes to get an exam score prediction.")

input_data = {}

# Use cleaned dataframe to infer reasonable ranges
sample_df = X_encoded if X_encoded is not None else clean_df

for feat in all_features:
    # Try to determine if this is numeric
    if feat in numerical_features or (sample_df is not None and pd.api.types.is_numeric_dtype(sample_df.get(feat, pd.Series(dtype=float)))):
        # number input with min/max from sample if available
        if sample_df is not None and feat in sample_df.columns:
            mn = float(sample_df[feat].min())
            mx = float(sample_df[feat].max())
            mean = float(sample_df[feat].median())
        else:
            mn, mx, mean = 0.0, 100.0, 0.0
        input_data[feat] = st.sidebar.number_input(label=feat, min_value=mn, max_value=mx, value=mean, step=(mx-mn)/100 if mx>mn else 1.0, format="%f")
    else:
        # categorical: if we have original clean_df, use unique values
        options = None
        if clean_df is not None and feat in clean_df.columns:
            options = sorted(clean_df[feat].dropna().unique().tolist())
        if options and len(options) > 0 and len(options) <= 20:
            input_data[feat] = st.sidebar.selectbox(label=feat, options=options)
        else:
            # fallback to text
            input_data[feat] = st.sidebar.text_input(label=feat, value="")

st.sidebar.markdown("---")
if st.sidebar.button("Predict"):
    if model is None:
        st.error("No model found in models/. Please place your trained model in the models/ folder as linear_regression_model.pkl or model.pkl")
    else:
        user_df = pd.DataFrame([input_data])
        # Strip whitespace from column names and values
        user_df.columns = user_df.columns.str.strip()
        user_df = user_df.replace({np.nan: None})
        # Ensure columns expected by model
        encoded_columns = list(X_encoded.columns) if X_encoded is not None else all_features
        try:
            preds = predict_from_input(user_df.copy(), model, encoders, scaler, encoded_columns)
            st.success(f"Predicted Exam Score: {float(preds[0]):.2f}")
            # allow download
            out_df = user_df.copy()
            out_df['predicted_exam_score'] = float(preds[0])
            csv = out_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download prediction (CSV)", csv, file_name='prediction.csv', mime='text/csv')
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ------------------------- EDA & Model Insights ---------------------
st.markdown("---")
col1, col2 = st.columns([2,1])

with col1:
    st.header("Dataset Preview & Summary")
    if clean_df is not None:
        st.subheader("Cleaned Data (first 10 rows)")
        st.dataframe(clean_df.head(10))
        st.write(clean_df.describe().T)
    else:
        st.info("No cleaned dataset found at data/student_data_clean.csv")

    if X_encoded is not None:
        st.subheader("Final Feature Set (encoded)")
        st.write(f"Total features: {len(X_encoded.columns)}")
        st.dataframe(pd.DataFrame({'feature': X_encoded.columns, 'dtype': X_encoded.dtypes.astype(str)}))

with col2:
    st.header("Model & Feature Insights")
    if model is not None:
        st.write("**Model loaded.**")
    else:
        st.warning("No model found — upload one to models/ folder named linear_regression_model.pkl or model.joblib")

    if feature_importance is not None:
        st.subheader("Feature Importance")
        fig, ax = plt.subplots(figsize=(4,6))
        sns.barplot(x='importance', y='feature', data=feature_importance.sort_values('importance', ascending=False).head(15), ax=ax)
        ax.set_xlabel('Importance')
        st.pyplot(fig)
    else:
        st.info("No feature_importance.csv found at project root.")

# ------------------------- Prediction Batch Upload -----------------
st.markdown("---")
st.header("Batch Predictions")
st.write("Upload a CSV with the same input feature columns to get predictions for multiple rows.")
file = st.file_uploader("Upload CSV for batch prediction", type=['csv'])

if file is not None:
    try:
        df_upload = pd.read_csv(file)
        st.write(f"Uploaded {df_upload.shape[0]} rows")
        # basic validation
        missing_cols = [c for c in encoded_columns if c not in df_upload.columns]
        if len(missing_cols) > 0:
            st.warning(f"Uploaded file is missing these encoded columns: {missing_cols}\nYou can upload files containing original columns — the app will attempt to map/encode them.")
        # attempt prediction row by row
        out_preds = []
        for _, row in df_upload.iterrows():
            try:
                pred = predict_from_input(pd.DataFrame([row]), model, encoders, scaler, encoded_columns)[0]
            except Exception as e:
                pred = None
            out_preds.append(pred)
        df_upload['predicted_exam_score'] = out_preds
        st.dataframe(df_upload.head(10))
        csv = df_upload.to_csv(index=False).encode('utf-8')
        st.download_button("Download predictions", csv, file_name='batch_predictions.csv', mime='text/csv')
    except Exception as e:
        st.error(f"Failed to process uploaded file: {e}")

# ------------------------- Footer ----------------------------------
st.markdown("---")
st.write("Built with ❤ — Streamlit. If something fails, check the models/ and data/ folders for expected files:\n- models/linear_regression_model.pkl or model.pkl\n- models/feature_encoders.pkl (optional)\n- models/feature_scaler.pkl (optional)\n- models/feature_names.json\- data/X_encoded.csv (recommended)\- data/student_data_clean.csv")
