"""
===============================================================================
Agent 4: Feature Synthesizer (Titanic Dataset)
===============================================================================

File: agent4_features.py
Location: agents/

Purpose:
--------
This agent enriches the Titanic dataset by generating new derived features
internally, without external API calls. These features are known to improve
model performance and provide deeper insights.

Key Responsibilities:
---------------------
1. Load cleansed dataset (Agent 1).
2. Derive new features:
   - FamilySize = SibSp + Parch + 1
   - IsAlone = binary flag if FamilySize == 1
   - Title = extracted from Name (Mr, Mrs, Miss, etc.)
   - AgeBand = categorical age grouping
   - FareBand = categorical fare grouping
3. Encode categorical features numerically.
4. Return enriched DataFrame.

Usage:
------
Run directly for standalone testing:
    python agents/agent4_features.py

Dependencies:
-------------
- pandas
===============================================================================
"""

import pandas as pd
import re


def extract_title(name: str) -> str:
    """Extracts title (Mr, Mrs, Miss, etc.) from a passenger name."""
    match = re.search(r",\s*([^\.]+)\.", name)
    if match:
        return match.group(1).strip()
    return "Other"


def agent4_features(file_path: str = "titanic.csv") -> pd.DataFrame:
    """
    Enriches Titanic dataset with derived features.
    """
    from agents.agent1_curator import agent1_cleanse

    # Load cleansed dataset
    df = agent1_cleanse(file_path)
    print(f"📂 Loaded cleansed dataset from: {file_path}")

    # Family size and isolation
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    print("👨‍👩‍👧 Created 'FamilySize' feature")

    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    print("🧍 Created 'IsAlone' feature")

    # Title extraction
    if "Name" in df.columns:
        df["Title"] = df["Name"].apply(extract_title)
        df["Title"] = df["Title"].replace(
            ["Mlle", "Ms"], "Miss"
        ).replace(
            ["Mme"], "Mrs"
        ).replace(
            ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"],
            "Other"
        )
        print("🏷️ Extracted and simplified 'Title' feature")

    # Age bands
    if "Age" in df.columns:
        df["AgeBand"] = pd.cut(df["Age"], bins=[0, 12, 18, 40, 60, 100],
                               labels=["Child", "Teen", "Adult", "MiddleAge", "Senior"])
        print("📊 Created 'AgeBand' feature")

    # Fare bands
    if "Fare" in df.columns:
        df["FareBand"] = pd.qcut(df["Fare"], 4, labels=["Low", "Medium", "High", "VeryHigh"])
        print("💰 Created 'FareBand' feature")

    # Encode categorical features
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
        print("🔧 Encoded 'Sex' column (male=0, female=1)")
    df = pd.get_dummies(df, columns=["Embarked", "Title", "AgeBand", "FareBand"], drop_first=True)
    print("🔧 One-hot encoded categorical features")

    # Drop unused text columns
    for col in ["Name", "Ticket"]:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"🗑️ Dropped column: {col}")

    return df


def main() -> None:
    enriched_df = agent4_features()
    print("✅ Agent 4 completed successfully.")
    print("Enriched dataset shape:", enriched_df.shape)
    print("\nPreview of enriched dataset:")
    print(enriched_df.head())


if __name__ == "__main__":
    main()
