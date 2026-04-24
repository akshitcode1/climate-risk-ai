# AI and NLP-Based Climate Risk Communication and Visualization System

An interactive dashboard that translates complex climate data into accessible, human-readable risk assessments. The system combines historical NASA temperature data, a linear-regression forecaster, and a Transformer-based NLP model to automatically categorize climate risk and communicate it to non-expert users.

## What it does

- **Ingests** historical global temperature anomalies from NASA GISTEMP v4 (1880–present).
- **Visualizes** the long-term warming trend with a 10-year rolling average.
- **Forecasts** temperature anomalies through 2050 using Linear Regression.
- **Classifies** climate risk into plain-English categories (Low / Moderate / High / Extreme Crisis) using the `facebook/bart-large-mnli` zero-shot classifier.
- **Delivers** the whole pipeline through an interactive Streamlit dashboard.

## Tech stack

| Layer | Technology |
|---|---|
| Data | NASA GISTEMP v4 |
| Analysis | pandas, numpy, scikit-learn (Linear Regression) |
| Visualization | matplotlib, seaborn |
| NLP | HuggingFace Transformers, BART-Large-MNLI (zero-shot classification) |
| Interface | Streamlit |

## Project structure

```
ClimateProject/
├── step1_get_data.py       # Downloads NASA GISTEMP data → climate_data.csv
├── step2_visualize.py      # Generates climate_risk_visual.png + risk years
├── step3_nlp_engine.py     # Standalone NLP risk communicator (CLI)
├── check_accuracy.py       # Reports R² and MAE of the regression model
├── app.py                  # Streamlit dashboard (main product)
├── climate_data.csv        # NASA temperature anomaly data
├── risk_labels.csv         # NLP reference labels
├── climate_risk_visual.png # Pre-generated visualization
├── requirements.txt
└── .streamlit/config.toml  # Silences transformers hot-reload noise
```

## Setup

### 1. Clone the repo

```bash
git clone <repository-url>
cd ClimateProject
```

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## How to run

All commands assume the virtual environment is active.

### Launch the full dashboard (recommended)

```bash
python -m streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). The first run downloads the BART model (~1.6 GB) into the HuggingFace cache; subsequent runs are fast.

### Run the individual pipeline steps

```bash
python step1_get_data.py      # Re-fetch the NASA data
python step2_visualize.py     # Regenerate the trend chart
python step3_nlp_engine.py    # CLI version of the NLP risk report
python check_accuracy.py      # Print R² and MAE for the regression model
```

## Model performance

Validated on NASA GISTEMP v4 (1880–present):

| Metric | Value |
|---|---|
| R² | ~0.76 |
| Mean Absolute Error | ~0.16 °C |

For future projections (through 2050), the linear model produces a statistically-grounded trajectory based on historical momentum — not a physical climate simulation.

## Notes

- First run of `app.py` or `step3_nlp_engine.py` downloads the BART model; be patient.
- If you see a flood of `torchvision` tracebacks on Streamlit startup, the bundled `.streamlit/config.toml` already disables the file watcher that causes them.
- The dashboard uses the NASA GISTEMP "J-D" (January–December) annual mean column.

## License

MIT
