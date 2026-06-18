import pandas as pd
import numpy as np

def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv(path)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace invalid zeros with NaN in specific columns and fill with median.
    Returns a copy to avoid modifying the original dataframe.
    """
    df = df.copy()
    cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in cols_with_zero:
        df[col] = df[col].replace(0, np.nan)
    df.fillna(df.median(), inplace=True)
    return df

def get_features_and_target(df: pd.DataFrame):
    """
    Split dataset into features (X) and target (y)
    """
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return X, y
