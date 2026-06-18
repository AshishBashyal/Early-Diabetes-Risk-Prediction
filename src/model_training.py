import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """
    Train a Logistic Regression model.
    """
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    return model

def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_depth: int = 3,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5
) -> DecisionTreeClassifier:
    """
    Train a Decision Tree model with controlled depth to reduce overfitting.
    """
    model = DecisionTreeClassifier(
        random_state=42,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf
    )
    model.fit(X_train, y_train)
    return model

def save_model(model, filepath: str):
    """
    Save a trained model to a file using pickle.
    """
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def predict_single(model, patient_data: dict) -> int:
    """
    Predict diabetes risk for a single patient.

    Parameters:
    - model: trained model (Logistic Regression or Decision Tree)
    - patient_data: dict with feature values

    Returns:
    - prediction: 0 (No diabetes) or 1 (Diabetes)
    """
    # Convert dict to DataFrame
    df = pd.DataFrame([patient_data])

    # Ensure feature columns match model (optional: add checks)
    prediction = model.predict(df)[0]
    return prediction
