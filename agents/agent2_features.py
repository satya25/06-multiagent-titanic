"""
===============================================================================
Agent 2: Feature Engineer (Titanic Dataset)
===============================================================================

File: agent2_features.py
Location: agents/

Purpose:
--------
This agent is responsible for transforming the cleansed Titanic dataset
into a machine-learning-ready format. It encodes categorical variables,
scales numerical features, and outputs a feature matrix suitable for modeling.

Key Responsibilities:
---------------------
1. Load the cleansed dataset (from Agent 1).
2. Encode categorical variables (Sex, Embarked).
3. Scale numerical features (Age, Fare).
4. Return a processed DataFrame with engineered features.

Usage:
------
Run directly for standalone testing:
    python agents/agent2_features.py

This will print the shape of the engineered dataset and preview the first rows.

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
from sklearn.preprocessing import StandardScaler


def agent2_features(file_path: str = "titanic.csv") -> pd.DataFrame:
    """
    Performs feature engineering on the Titanic dataset.

    Parameters
    ----------
    file_path : str, optional
        Path to the Titanic CSV file. Defaults to "titanic.csv".

    Returns
    -------
    pd.DataFrame
        A DataFrame containing engineered features ready for modeling.
    """
    from agents.agent1_curator import agent1_cleanse

    # Load and cleanse dataset
    df = agent1_cleanse(file_path)
    print(f"📂 Loaded cleansed dataset from: {file_path}")

    # Encode categorical variables
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
        print("🔧 Encoded 'Sex' column (male=0, female=1)")
    if "Embarked" in df.columns:
        df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked")
        print("🔧 One-hot encoded 'Embarked' column")

    # Scale numerical features
    numeric_features = [col for col in ["Age", "Fare"] if col in df.columns]
    if numeric_features:
        scaler = StandardScaler()
        df[numeric_features] = scaler.fit_transform(df[numeric_features])
        print(f"📊 Scaled numerical features: {numeric_features}")

    # Drop non-essential text columns
    for col in ["Name", "Ticket"]:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"🗑️ Dropped column: {col}")

    return df


def main() -> None:
    """
    Entry point for standalone execution.
    Loads, engineers features, and prints summary information.
    """
    features_df = agent2_features()
    print("✅ Agent 2 completed successfully.")
    print("Engineered dataset shape:", features_df.shape)
    print("\nPreview of engineered dataset:")
    print(features_df.head())


if __name__ == "__main__":
    main()
