import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def create_visualization():
    df = pd.read_csv("climate_data.csv")

    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['J-D'] = pd.to_numeric(df['J-D'], errors='coerce')
    df = df.dropna(subset=['Year', 'J-D'])

    plt.figure(figsize=(12, 6))
    sns.set_style("whitegrid")

    plt.plot(df['Year'], df['J-D'], marker='o', linestyle='-', color='royalblue',
             markersize=4, alpha=0.6, label='Annual Temperature Anomaly')

    df['Trend'] = df['J-D'].rolling(window=10).mean()
    plt.plot(df['Year'], df['Trend'], color='crimson', linewidth=3, label='10-Year Climate Trend')

    plt.title('Climate Risk Analysis: Global Temperature Anomalies (1880-Present)', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Temperature Change (°C)', fontsize=12)
    plt.axhline(0, color='black', linewidth=1, linestyle='--')
    plt.legend()

    plt.savefig('climate_risk_visual.png', dpi=150, bbox_inches='tight')
    print("SUCCESS: 'climate_risk_visual.png' has been created.")

    high_risk = df[df['J-D'] > 1.0].sort_values(by='Year', ascending=False)
    print("\n--- Top 3 Recent High-Risk Years Identified ---")
    print(high_risk[['Year', 'J-D']].head(3))


if __name__ == "__main__":
    create_visualization()
