"""
===============================================================================
Agent 1: Data Curator (Titanic Dataset)
===============================================================================

File: agent1_curator.py
Location: agents/

Purpose:
--------
This agent is responsible for ingesting and cleansing the Titanic dataset.
It prepares the data for downstream agents by handling missing values,
dropping irrelevant columns, and ensuring schema consistency.

Key Responsibilities:
---------------------
1. Load the Titanic dataset from CSV.
2. Drop columns with excessive missing values (e.g., 'Cabin').
3. Fill missing numerical values (e.g., 'Age') with median.
4. Fill missing categorical values (e.g., 'Embarked') with mode.
5. Reset index for consistency.
6. Return a clean pandas DataFrame.

Usage:
------
Run directly for standalone testing:
    python agents/agent1_curator.py

This will print the shape of the cleaned dataset and preview the first rows.

Dependencies:
-------------
- pandas (MIT/BSD license)

Author:
-------
Satya Prakash Nigam (Project Lead)
===============================================================================
"""

import pandas as pd


def agent1_cleanse(file_path: str = "titanic.csv") -> pd.DataFrame:
    """
    Cleanses the Titanic dataset.

    Parameters
    ----------
    file_path : str, optional
        Path to the Titanic CSV file. Defaults to "titanic.csv".

    Returns
    -------
    pd.DataFrame
        A cleaned DataFrame with missing values handled and schema normalized.

    Notes
    -----
    - Drops 'Cabin' column due to excessive missing values.
    - Fills missing 'Age' with median.
    - Fills missing 'Embarked' with mode.
    - Resets index for consistency.
    """
    # Load dataset
    df = pd.read_csv(file_path)
    print(f"📂 Loaded dataset from: {file_path}")

    # Drop columns with too many missing values
    if "Cabin" in df.columns:
        df = df.drop(columns=["Cabin"])
        print("🗑️ Dropped column: Cabin")

    # Handle missing numerical values
    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(df["Age"].median())
        print("🔧 Filled missing Age values with median")

    # Handle missing categorical values
    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
        print("🔧 Filled missing Embarked values with mode")

    # Reset index
    df = df.reset_index(drop=True)

    return df


def main() -> None:
    """
    Entry point for standalone execution.
    Loads and cleanses the Titanic dataset, then prints summary information.
    """
    clean_df = agent1_cleanse()
    print("✅ Agent 1 completed successfully.")
    print("Clean dataset shape:", clean_df.shape)
    print("\nPreview of cleaned dataset:")
    print(clean_df.head())


if __name__ == "__main__":
    main()
