import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    'Water', 'Energy (Atwater General Factors)', 'Protein',
    'Total lipid (fat)', 'Carbohydrate, by difference', 'Ash',
    'Calcium, Ca', 'Iron, Fe', 'Magnesium, Mg'
]

def build_processed_csv(input_csv="cleaned_nutrition.csv", output_csv="processed_nutrition.csv"):
    df = pd.read_csv(input_csv)
    df = df.fillna(0)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for preprocessing: {missing}")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[FEATURE_COLS].values.astype(float))

    for i, col in enumerate(FEATURE_COLS):
        df[col + "_scaled"] = scaled[:, i]

    for col in FEATURE_COLS:
        lvl_col = col + "_level"
        df[lvl_col] = df[col + "_scaled"].apply(lambda x: "High" if x > 0 else "Low")

    df.to_csv(output_csv, index=False)
    print(f"Processed CSV written to: {output_csv}")
    return df

if __name__ == "__main__":
    build_processed_csv()
