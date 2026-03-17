"""
===============================================================================
Agent 6: Narrative Interpreter (Titanic Dataset)
===============================================================================

File: agent6_narrative_interpreter.py
Location: agents/

Purpose:
--------
This agent converts the visual insights from Agent 5 into clear English
narratives. It interprets survival patterns, demographic distributions,
and model outcomes, producing human-readable paragraphs that explain
the meaning behind the charts.

Responsibilities:
-----------------
1. Load figures and/or enriched dataset from Agent 4.
2. Generate English summaries for:
   - Survival by gender.
   - Survival by class.
   - Age distribution.
   - Fare distribution.
   - Confusion matrix (model performance).
3. Return a dictionary of narrative paragraphs for embedding in reports
   or Streamlit dashboards.

Usage:
------
Run directly for standalone testing:
    python agents/agent6_narrative_interpreter.py

Dependencies:
-------------
- pandas
- scikit-learn
===============================================================================
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix


def agent6_narrative(file_path: str = "titanic.csv") -> dict[str, str]:
    """
    Generates English narrative interpretations of the Titanic dataset.
    """
    from agents.agent4_features import agent4_features

    df = agent4_features(file_path)
    print(f"📂 Loaded enriched dataset from: {file_path}")

    narratives = {}

    # Survival by gender
    if "Sex" in df.columns:
        survival_by_gender = df.groupby("Sex")["Survived"].mean()
        male_rate = survival_by_gender.get(0, 0) * 100
        female_rate = survival_by_gender.get(1, 0) * 100
        narratives["gender"] = (
            f"Survival rates differed sharply by gender. Approximately {female_rate:.1f}% "
            f"of women survived compared to only {male_rate:.1f}% of men. "
            "This reflects the 'women and children first' evacuation principle."
        )
        print("📝 Generated gender survival narrative")

    # Survival by class
    if "Pclass" in df.columns:
        survival_by_class = df.groupby("Pclass")["Survived"].mean() * 100
        narratives["class"] = (
            "Passenger class strongly influenced survival chances. "
            f"First-class passengers had a survival rate of {survival_by_class.get(1, 0):.1f}%, "
            f"second-class {survival_by_class.get(2, 0):.1f}%, and third-class only "
            f"{survival_by_class.get(3, 0):.1f}%. This highlights socio-economic disparities "
            "in access to lifeboats and safety."
        )
        print("📝 Generated class survival narrative")

    # Age distribution
    if "Age" in df.columns:
        avg_age = df["Age"].mean()
        narratives["age"] = (
            f"The average age of passengers was {avg_age:.1f} years. "
            "Most passengers were between 20 and 40 years old, reflecting a young adult majority. "
            "Children and elderly passengers formed smaller groups."
        )
        print("📝 Generated age distribution narrative")

    # Fare distribution
    if "Fare" in df.columns:
        avg_fare = df["Fare"].mean()
        narratives["fare"] = (
            f"The average fare paid was ${avg_fare:.2f}. "
            "Most passengers paid modest fares, but a small group of wealthy passengers "
            "paid significantly higher amounts, reflecting the class divisions aboard the ship."
        )
        print("📝 Generated fare distribution narrative")

    # Confusion matrix (model performance)
    if "Survived" in df.columns:
        X = df.drop(columns=["Survived"])
        y = df["Survived"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        accuracy = (cm[0][0] + cm[1][1]) / cm.sum() * 100
        narratives["confusion"] = (
            f"The predictive model achieved an accuracy of {accuracy:.1f}%. "
            "It correctly identified most survivors and non-survivors, though some misclassifications "
            "remain. This demonstrates the model’s usefulness while acknowledging its limitations."
        )
        print("📝 Generated confusion matrix narrative")

    print("✅ Agent 6 completed successfully. Narratives generated.")
    return narratives


def main() -> None:
    narratives = agent6_narrative()
    print("\nPreview of narratives:")
    for key, text in narratives.items():
        print(f"\n--- {key.upper()} ---\n{text}")


if __name__ == "__main__":
    main()
