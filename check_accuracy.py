import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


def main():
    df = pd.read_csv("climate_data.csv")
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['J-D'] = pd.to_numeric(df['J-D'], errors='coerce')
    df = df.dropna()

    y_true = df['J-D'].values
    X = df[['Year']].values

    model = LinearRegression().fit(X, y_true)
    y_pred = model.predict(X)

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    print("--- MODEL ACCURACY REPORT ---")
    print(f"R-Squared Score: {r2:.4f} (Closer to 1 is better)")
    print(f"Mean Absolute Error: {mae:.4f} °C")


if __name__ == "__main__":
    main()
