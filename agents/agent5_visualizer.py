"""
===============================================================================
Agent 5: Visualizer & Reporter (Titanic Dataset) - Plotly Version
===============================================================================

File: agent5_visualizer.py
Location: agents/

Purpose:
--------
Generates interactive visualizations and summary reports using Plotly.
Returns figure objects for embedding in Streamlit, while also saving HTML
files for archival.

Responsibilities:
-----------------
1. Load enriched dataset (Agent 4).
2. Generate interactive charts:
   - Survival rate by gender and class.
   - Age and Fare distributions.
   - Confusion matrix of model predictions.
3. Return figures for embedding in Streamlit.
4. Save charts as HTML files in outputs/ folder.

Dependencies:
-------------
- pandas
- plotly
- scikit-learn
===============================================================================
"""

import os
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix


def agent5_visualizer(file_path: str = "titanic.csv") -> dict[str, object]:
    """
    Generates visualizations and returns Plotly figure objects.
    """
    from agents.agent4_features import agent4_features

    # Ensure outputs folder exists
    os.makedirs("outputs", exist_ok=True)

    df = agent4_features(file_path)
    figs = {}

    # Survival by gender
    if "Sex" in df.columns:
        figs["gender"] = px.bar(df, x="Sex", y="Survived", title="Survival Rate by Gender")
        figs["gender"].write_html("outputs/survival_by_gender.html")
        print("📊 Generated survival by gender chart")

    # Survival by class
    if "Pclass" in df.columns:
        figs["class"] = px.bar(df, x="Pclass", y="Survived", title="Survival Rate by Class")
        figs["class"].write_html("outputs/survival_by_class.html")
        print("📊 Generated survival by class chart")

    # Age distribution
    if "Age" in df.columns:
        figs["age"] = px.histogram(df, x="Age", nbins=20, title="Age Distribution")
        figs["age"].write_html("outputs/age_distribution.html")
        print("📊 Generated age distribution chart")

    # Fare distribution
    if "Fare" in df.columns:
        figs["fare"] = px.histogram(df, x="Fare", nbins=20, title="Fare Distribution")
        figs["fare"].write_html("outputs/fare_distribution.html")
        print("📊 Generated fare distribution chart")

    # Confusion matrix
    if "Survived" in df.columns:
        X = df.drop(columns=["Survived"])
        y = df["Survived"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=5, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred).tolist()
        figs["confusion"] = ff.create_annotated_heatmap(
            cm, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"], colorscale="Blues"
        )
        figs["confusion"].update_layout(title="Confusion Matrix")
        figs["confusion"].write_html("outputs/confusion_matrix.html")
        print("📊 Generated confusion matrix chart")

    print("✅ Agent 5 completed successfully.")
    return figs


def main() -> None:
    figs = agent5_visualizer()
    print("Preview of generated figures:", list(figs.keys()))


if __name__ == "__main__":
    main()
