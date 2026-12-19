from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "house_price_model.joblib"
META_PATH = ROOT / "artifacts" / "model_metadata.json"

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

st.title("🏠 House Price Prediction System")
st.caption("Advanced Machine Learning Regression Project | Final-year BCA AI & DS")
st.warning(
    "Educational prototype: the included dataset is synthetic. Predictions demonstrate the ML workflow "
    "and are not real property valuations, market quotes, loan estimates, or investment advice."
)

if not MODEL_PATH.exists():
    st.error("Trained model file is missing. Run the Colab notebook or use the included project artifacts.")
    st.stop()

model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}

with st.sidebar:
    st.header("Project details")
    st.write(f"**Selected model:** {meta.get('model_name', 'Trained regression model')}")
    st.write("**Prediction unit:** ₹ lakh")
    st.markdown("---")
    st.caption("Model trained using synthetic educational data. Replace with verified local transaction data before real use.")

st.subheader("Enter property details")
with st.form("property_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        city = st.selectbox("City", ["Ludhiana","Chandigarh","Amritsar","Jalandhar","Delhi","Jaipur","Pune","Bengaluru"])
        area_sqft = st.number_input("Built-up area (sq ft)", min_value=300, max_value=10000, value=1200, step=50)
        bedrooms = st.slider("Bedrooms", 1, 8, 3)
        bathrooms = st.slider("Bathrooms", 1, 8, 2)
    with c2:
        locality_tier = st.selectbox("Locality category", ["Prime","Established","Developing"])
        property_age_years = st.slider("Property age (years)", 0, 80, 5)
        parking_spaces = st.slider("Parking spaces", 0, 5, 1)
        floor_number = st.slider("Floor number", 0, 60, 2)
    with c3:
        furnishing = st.selectbox("Furnishing", ["Unfurnished","Semi-Furnished","Furnished"])
        property_type = st.selectbox("Property type", ["Apartment","Independent House","Villa"])
        st.write("")
        submitted = st.form_submit_button("Predict estimated price", type="primary")

if submitted:
    row = pd.DataFrame([{
        "city":city, "locality_tier":locality_tier, "area_sqft":area_sqft,
        "bedrooms":bedrooms, "bathrooms":bathrooms, "property_age_years":property_age_years,
        "parking_spaces":parking_spaces, "furnishing":furnishing,
        "property_type":property_type, "floor_number":floor_number
    }])
    prediction = float(model.predict(row)[0])
    st.success(f"Model-estimated price: ₹{prediction:,.2f} lakh")
    st.caption(f"Approx. ₹{prediction*100000:,.0f}")
    st.info("This is a synthetic-data demonstration estimate. It must not be interpreted as a current market value.")

st.divider()
st.subheader("Model evaluation")
metrics = meta.get("metrics", {})
m1,m2,m3 = st.columns(3)
m1.metric("Test MAE", f"₹{metrics.get('MAE_lakh', float('nan')):.2f} lakh")
m2.metric("Test RMSE", f"₹{metrics.get('RMSE_lakh', float('nan')):.2f} lakh")
m3.metric("Test R²", f"{metrics.get('R2', float('nan')):.3f}")
st.caption("These scores are from a held-out synthetic test split and are not evidence of real-market accuracy.")

comparison_path = ROOT / "artifacts" / "model_comparison.csv"
if comparison_path.exists():
    st.subheader("Algorithm comparison")
    comp = pd.read_csv(comparison_path)
    st.dataframe(comp, use_container_width=True, hide_index=True)
    st.bar_chart(comp.set_index("model")[["RMSE_lakh"]])

st.subheader("Batch prediction")
upload = st.file_uploader("Upload a CSV containing the 10 input feature columns", type=["csv"])
if upload is not None:
    batch = pd.read_csv(upload)
    required = meta.get("features", [])
    missing = [c for c in required if c not in batch.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
    else:
        if st.button("Predict uploaded properties"):
            batch["predicted_price_lakh_inr"] = model.predict(batch[required])
            st.dataframe(batch, use_container_width=True)
            st.download_button("Download predictions", batch.to_csv(index=False).encode("utf-8"),
                               "house_price_predictions.csv", "text/csv")

with st.expander("About the project and limitations"):
    st.markdown("""
    **Workflow:** data validation → preprocessing → one-hot encoding and scaling → regression model comparison → held-out evaluation → Streamlit deployment.

    **Limitations:** the supplied dataset is simulated, not collected from property transactions. Its generated relationships are illustrative. Actual prices depend on micro-location, legal title, construction quality, amenities, market conditions, date, and many other factors not represented here. Train and validate on verified, representative local data before any real-world use.
    """)
