"""
===============================================================================
Agent 3: Modeler & Synthesizer (Titanic Dataset)
===============================================================================

File: agent3_modeler.py
Location: agents/

Purpose:
--------
This agent trains a machine learning model on the engineered Titanic dataset.
It synthesizes insights by predicting survival outcomes and reporting accuracy.

Enhancements:
-------------
- Adds engineered features: FamilySize, IsAlone.
- Extracts Title from passenger names and encodes it numerically.
- Uses GradientBoostingClassifier for stronger performance.
- Ensures all features are numeric before training.

Usage:
------
Run directly for standalone testing:
    python agents/agent3_modeler.py

Dependencies:
-------------
- pandas
- scikit-learn

Author:
-------
Satya Prakash Nigam (Project Lead)
===============================================================================
"""

import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score


def extract_title(name: str) -> str:
    """Extracts title (Mr, Mrs, Miss, etc.) from a passenger name."""
    match = re.search(r",\s*([^\.]+)\.", name)
    if match:
        return match.group(1).strip()
    return "Other"


def agent3_model(file_path: str = "titanic.csv") -> pd.DataFrame:
    """
    Trains a GradientBoosting model on the Titanic dataset.

    Parameters
    ----------
    file_path : str, optional
        Path to the Titanic CSV file. Defaults to "titanic.csv".

    Returns
    -------
    pd.DataFrame
        DataFrame containing actual vs predicted survival outcomes.
    """
    from agents.agent1_curator import agent1_cleanse

    # Load cleansed dataset
    df = agent1_cleanse(file_path)
    print(f"📂 Loaded cleansed dataset from: {file_path}")

    # Feature engineering
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    print("👨‍👩‍👧 Created 'FamilySize' feature")

    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    print("🧍 Created 'IsAlone' feature")

    df["Title"] = df["Name"].apply(extract_title)
    print("🏷️ Extracted 'Title' from names")

    # Simplify titles
    df["Title"] = df["Title"].replace(
        ["Mlle", "Ms"], "Miss"
    ).replace(
        ["Mme"], "Mrs"
    ).replace(
        ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"],
        "Other"
    )

    # Encode categorical variables
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
        print("🔧 Encoded 'Sex' column (male=0, female=1)")
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=True)
    print("🔧 One-hot encoded 'Embarked' and 'Title' columns")

    # Drop unused text columns
    for col in ["Name", "Ticket"]:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"🗑️ Dropped column: {col}")

    # Define features and target
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Gradient Boosting model
    model = GradientBoostingClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Agent 3 completed successfully. Model accuracy: {accuracy:.2f}")

    results = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    }).reset_index(drop=True)

    return results


def main() -> None:
    results_df = agent3_model()
    print("\nPreview of predictions:")
    print(results_df.head())


if __name__ == "__main__":
    main()
