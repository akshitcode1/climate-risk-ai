import pandas as pd
from transformers import pipeline


def run_nlp_analysis():
    print("--- Initializing NLP Risk Communicator ---")
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    df = pd.read_csv("climate_data.csv")
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['J-D'] = pd.to_numeric(df['J-D'], errors='coerce')

    latest_data = df.dropna().iloc[-1]
    year = int(latest_data['Year'])
    anomaly = latest_data['J-D']

    text_to_analyze = (
        f"The global temperature anomaly for the year {year} is {anomaly} "
        f"degrees Celsius above the baseline."
    )
    candidate_labels = ["Safe Climate Level", "Moderate Climate Risk", "Extreme Climate Crisis"]

    print(f"\nAI is analyzing data for year: {year}...")
    result = classifier(text_to_analyze, candidate_labels)

    top_label = result['labels'][0]
    confidence = result['scores'][0] * 100

    print("\n" + "=" * 40)
    print(f"COMMUNICATION REPORT FOR {year}")
    print("=" * 40)
    print(f"RAW METRIC: {anomaly}°C Anomaly")
    print(f"AI ASSESSMENT: {top_label}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("-" * 40)

    if "Extreme" in top_label:
        insight = "URGENT: This level of warming is linked to rapid glacial melt and ecosystem collapse."
    else:
        insight = "Baseline monitoring recommended. Current trends show manageable deviation."

    print(f"INSIGHT: {insight}")
    print("=" * 40)


if __name__ == "__main__":
    run_nlp_analysis()
