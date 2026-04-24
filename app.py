import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from transformers import pipeline


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="ClimateRisk AI | Research System",
    page_icon="🌍",
    layout="wide",
)

# --- CUSTOM CSS FOR STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .risk-box {
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        margin-bottom: 20px;
    }
    .researcher-note {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        font-size: 0.95rem;
        color: #31333F;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_nlp():
    return pipeline("zero-shot-classification", model="facebook/bart-large-mnli")


@st.cache_data
def get_data():
    df = pd.read_csv("climate_data.csv")
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['J-D'] = pd.to_numeric(df['J-D'], errors='coerce')
    return df.dropna()


# --- INITIALIZATION ---
df = get_data()
X = df[['Year']].values
y = df['J-D'].values
regressor = LinearRegression().fit(X, y)

future_years = np.arange(2025, 2051).reshape(-1, 1)
future_preds = regressor.predict(future_years)
future_df = pd.DataFrame({'Year': future_years.flatten(), 'J-D': future_preds})


# --- SIDEBAR ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/e/e5/NASA_logo.svg", width=80)
    st.title("System Controls")
    view_mode = st.radio("Analysis Mode", ["Historical Analysis", "2050 Projection"])

    if view_mode == "Historical Analysis":
        target_year = st.slider("Select Year", 1880, 2024, 2024)
        current_temp = df[df['Year'] == target_year]['J-D'].values[0]
    else:
        target_year = st.slider("Forecast Year", 2025, 2050, 2040)
        current_temp = future_df[future_df['Year'] == target_year]['J-D'].values[0]


# --- MAIN LAYOUT ---
st.title("🌍 AI-Based Climate Risk Communication and Visualization System")

col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.subheader("Temperature Anomaly Visualization")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x='Year', y='J-D', color='#dee2e6', alpha=0.6,
                 label="Historical Data", ax=ax)

    if view_mode == "2050 Projection":
        sns.lineplot(data=future_df[future_df['Year'] <= target_year], x='Year', y='J-D',
                     color='#1f77b4', linestyle='--', label="AI Future Trend", ax=ax)
        ax.scatter(target_year, current_temp, color='#1f77b4', s=100, zorder=5)
    else:
        sns.lineplot(data=df[df['Year'] <= target_year], x='Year', y='J-D',
                     color='#1f77b4', label="Observed Path", ax=ax)
        ax.scatter(target_year, current_temp, color='#1f77b4', s=100, zorder=5)

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_ylabel("Degrees Above Baseline (°C)")
    st.pyplot(fig)

with col2:
    st.subheader("AI Risk Classification")
    nlp = load_nlp()

    text = f"The temperature anomaly is {current_temp:.2f} degrees Celsius."
    labels = ["Low Risk", "Moderate Risk", "High Risk", "Extreme Climate Crisis"]
    res = nlp(text, labels)
    top_label = res['labels'][0]

    st.markdown(f"""
        <div style="background-color: #1f77b4;" class="risk-box">
            {top_label.upper()}
        </div>
    """, unsafe_allow_html=True)

    st.metric("Recorded Anomaly", f"{current_temp:.2f} °C")
    st.write(f"**Year Analyzed:** {target_year}")
    st.caption(f"System Confidence: {res['scores'][0] * 100:.1f}%")


# --- RESEARCHER NOTE ---
st.markdown("---")
st.markdown("""
<div class="researcher-note">
    <strong>📘 Researcher Note:</strong><br>
    This system utilizes <strong>NASA GISTEMP v4</strong> for historical climate metrics and the
    <strong>BART-Large-MNLI</strong> Transformer model for automated AI classification.
    By integrating predictive regression with Natural Language Processing, the framework
    translates complex numerical anomalies into accessible risk assessments to improve
    scientific communication and public awareness.
</div>
""", unsafe_allow_html=True)
