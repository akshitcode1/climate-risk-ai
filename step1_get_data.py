import pandas as pd

def setup_project():
    print("--- 1. Downloading Global Temperature Data ---")
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    try:
        df = pd.read_csv(url, skiprows=1)
        df.to_csv("climate_data.csv", index=False)
        print("SUCCESS: 'climate_data.csv' created.")
    except Exception as e:
        print(f"ERROR: Could not download data. {e}")

    print("\n--- 2. Creating NLP Reference file ---")
    descriptions = {
        "Low Risk": "Stable temperature patterns with minimal deviation from the 1951-1980 baseline.",
        "Moderate Risk": "Increasing thermal anomalies detected. Potential for localized heatwaves.",
        "High Risk": "Critical temperature deviation. High probability of glacial melt and extreme weather events."
    }
    pd.DataFrame(list(descriptions.items()), columns=['Level', 'Description']).to_csv("risk_labels.csv", index=False)
    print("SUCCESS: 'risk_labels.csv' created.")

if __name__ == "__main__":
    setup_project()