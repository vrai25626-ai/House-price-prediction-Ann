import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("house_price_ann.keras")
    preprocessor = joblib.load("ann_preprocessor.pkl")
    locations = joblib.load("locations.pkl")
    return model, preprocessor, sorted(locations)


model, preprocessor, locations = load_assets()

st.set_page_config(
    page_title="EstateIQ | Bengaluru",
    page_icon="🏠",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: #f4f6fa;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: calc(100vw - 110px);
    width: calc(100vw - 110px);
    padding-top: 1.1rem;
    padding-bottom: 1.5rem;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.8rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    color: #111827;
    font-size: 1.05rem;
    font-weight: 800;
}

.brand-mark {
    display: grid;
    place-items: center;
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: #5865f2;
    color: white;
}

.status-pill {
    border: 1px solid #dde3f0;
    background: white;
    color: #667085;
    border-radius: 999px;
    padding: 0.38rem 0.7rem;
    font-size: 0.75rem;
    font-weight: 700;
}

.hero {
    min-height: 540px;
    border-radius: 18px;
    padding: 1.35rem 1.7rem;
    background: linear-gradient(120deg, #171d35 0%, #27375f 100%);
    color: white;
    box-shadow: 0 12px 30px rgba(23, 29, 53, 0.12);
    margin-bottom: 1rem;
}

.hero h1 {
    margin: 0 0 0.35rem 0;
    color: white;
    font-size: clamp(1.55rem, 3vw, 2.25rem);
    line-height: 1.08;
    letter-spacing: -0.035em;
}

.hero p {
    max-width: 670px;
    margin: 0;
    color: #dfe5f7;
    font-size: 0.88rem;
}

[data-testid="stColumn"] {
    align-items: stretch;
}

.card {
    height: 540px;
    border: 1px solid #e3e7ef;
    border-radius: 18px;
    background: #ffffff;
    padding: 1.35rem;
    box-shadow: 0 8px 24px rgba(27, 39, 75, 0.08);
}

.panel-title {
    color: #111827;
    font-size: 1.08rem;
    font-weight: 800;
    margin-bottom: 0.15rem;
}

.panel-subtitle {
    color: #6b7280;
    font-size: 0.78rem;
    margin-bottom: 0.9rem;
}

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #111827 !important;
    font-size: 0.86rem !important;
    font-weight: 800 !important;
}

[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] div,
[data-testid="stSelectbox"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stButton button,
[data-testid="stFormSubmitButton"] button {
    width: 100%;
    height: 48px;
    border: 0;
    border-radius: 11px;
    background: #5865f2;
    color: white;
    font-weight: 800;
    box-shadow: 0 8px 18px rgba(88, 101, 242, 0.18);
}

.stButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    border: 0;
    background: #4b57d9;
    color: white;
}

.result-card {
    height: 360px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.result-label {
    color: #6b7280;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.result-price {
    color: #1b2551;
    font-size: clamp(2rem, 4.5vw, 3.1rem);
    font-weight: 800;
    line-height: 1.08;
    margin: 0.55rem 0;
    letter-spacing: -0.04em;
}

.result-copy {
    color: #697289;
    font-size: 0.82rem;
    line-height: 1.45;
}

.summary-strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.55rem;
    margin-top: 1rem;
}

.summary-item {
    min-width: 0;
    border-radius: 10px;
    background: #f3f5fa;
    padding: 0.65rem;
}

.summary-key,
.summary-value {
    display: block;
}

.summary-key {
    color: #7c8495;
    font-size: 0.64rem;
    font-weight: 700;
    text-transform: uppercase;
}

.summary-value {
    color: #111827;
    font-size: 0.78rem;
    font-weight: 800;
    margin-top: 0.12rem;
    overflow-wrap: anywhere;
}

@media (max-width: 760px) {
    .block-container { padding-top: 0.6rem; }
    .hero { padding: 1.1rem 1.2rem; }
    .card, .result-card { height: auto; min-height: 330px; }
    .summary-strip { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="topbar">
    <div class="brand"><div class="brand-mark">🏠</div> EstateIQ</div>
    <div class="status-pill">● ANN model ready</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.markdown("""
    <div class="hero" style="height: 540px; display:flex; flex-direction:column; justify-content:center; padding:2.2rem;">
        <div style="font-size:0.74rem; letter-spacing:0.12em; text-transform:uppercase; color:#9da9cf; font-weight:800; margin-bottom:0.55rem;">
            Bengaluru Property Intelligence
        </div>
        <h1>House Price Prediction<br>using ANN</h1>
        <p style="margin-bottom:1.15rem;">
            A supervised regression system trained on Bengaluru housing data to estimate residential property values from location and house features.
        </p>
        <div style="display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:0.55rem 0.7rem;">
            <div style="border:1px solid rgba(255,255,255,0.12); background:rgba(255,255,255,0.06); border-radius:10px; padding:0.6rem 0.7rem;">
                <div style="font-size:0.65rem; color:#aeb8d8; text-transform:uppercase; letter-spacing:0.06em;">Architecture</div>
                <div style="font-size:0.82rem; color:#ffffff; font-weight:700; margin-top:0.15rem;">128 → 64 → 1 Neurons</div>
            </div>
            <div style="border:1px solid rgba(255,255,255,0.12); background:rgba(255,255,255,0.06); border-radius:10px; padding:0.6rem 0.7rem;">
                <div style="font-size:0.65rem; color:#aeb8d8; text-transform:uppercase; letter-spacing:0.06em;">Activation</div>
                <div style="font-size:0.82rem; color:#ffffff; font-weight:700; margin-top:0.15rem;">ReLU / Linear Output</div>
            </div>
            <div style="border:1px solid rgba(255,255,255,0.12); background:rgba(255,255,255,0.06); border-radius:10px; padding:0.6rem 0.7rem;">
                <div style="font-size:0.65rem; color:#aeb8d8; text-transform:uppercase; letter-spacing:0.06em;">Optimizer</div>
                <div style="font-size:0.82rem; color:#ffffff; font-weight:700; margin-top:0.15rem;">Adam · MSE Loss</div>
            </div>
            <div style="border:1px solid rgba(255,255,255,0.12); background:rgba(255,255,255,0.06); border-radius:10px; padding:0.6rem 0.7rem;">
                <div style="font-size:0.65rem; color:#aeb8d8; text-transform:uppercase; letter-spacing:0.06em;">Training</div>
                <div style="font-size:0.82rem; color:#ffffff; font-weight:700; margin-top:0.15rem;">92 Epochs · 20% Validation</div>
            </div>
        </div>
        <div style="margin-top:0.85rem; color:#dfe5f7; font-size:0.78rem; line-height:1.55;">
            <b>Inputs:</b> Area, bedrooms, bathrooms and location &nbsp;•&nbsp;
            <b>Preprocessing:</b> Scaling and one-hot encoding &nbsp;•&nbsp;
            <b>Target:</b> Log-transformed price
        </div>
    </div>
    """, unsafe_allow_html=True)

with right:
    with st.container(border=True, height=540):
        st.markdown('<div class="panel-title">Property details</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-subtitle">Enter the property details for an estimated value.</div>', unsafe_allow_html=True)

        location = st.selectbox("Location", locations)

        area_column, bedroom_column, bathroom_column = st.columns(3)
        with area_column:
            area = st.number_input("Area (sq ft)", min_value=300.0, max_value=10000.0, value=1000.0, step=50.0)
        with bedroom_column:
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
        with bathroom_column:
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=12, value=2)

        submitted = st.button("Calculate property estimate", use_container_width=True)

        if submitted:
            input_data = pd.DataFrame([{
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "location": location,
            }])

            try:
                processed_input = preprocessor.transform(input_data)
                log_prediction = model.predict(processed_input, verbose=0)[0][0]
                prediction = np.expm1(log_prediction)

                st.markdown('<div class="result-label">Estimated property value</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="result-price">₹{prediction:,.0f}</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="summary-strip">
                    <div class="summary-item"><span class="summary-key">Area</span><span class="summary-value">{area:,.0f} sq ft</span></div>
                    <div class="summary-item"><span class="summary-key">Rooms</span><span class="summary-value">{bedrooms:g} BHK</span></div>
                    <div class="summary-item"><span class="summary-key">Location</span><span class="summary-value">{location.title()}</span></div>
                </div>
                """, unsafe_allow_html=True)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.markdown('<div class="result-label">Estimated property value</div>', unsafe_allow_html=True)
            st.markdown('<div class="result-price" style="font-size:2rem">₹ —</div>', unsafe_allow_html=True)
            st.markdown('<div class="result-copy">Complete the property details and calculate to see an estimated price.</div>', unsafe_allow_html=True)