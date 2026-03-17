# Requirements Document

## Introduction
This project implements a modular multi-agent pipeline application using the Titanic dataset.  
The pipeline demonstrates how distinct agents can collaborate to perform data cleansing, feature engineering, modeling, visualization, narrative interpretation, and executive insight synthesis.  
The goal is to showcase how multi-agent workflows can be orchestrated in Python using open-source, MIT/Apache-licensed libraries and free datasets.

---

## Features
- **Dataset ingestion**: Download Titanic dataset from GitHub (datasciencedojo) or other free sources.
- **Agent 1 (Data Curator)**: Cleanses raw dataset, handles missing values, ensures schema consistency.
- **Agent 2 (Feature Engineer)**: Extracts and transforms features, applies scaling and encoding.
- **Agent 3 (Modeler)**: Trains lightweight ML models (e.g., Gradient Boosting) and generates predictions.
- **Agent 4 (Feature Synthesizer)**: Enriches dataset with derived features (FamilySize, IsAlone, AgeBand, FareBand).
- **Agent 5 (Visualizer)**: Generates interactive Plotly charts (survival rates, distributions, confusion matrix).
- **Agent 6 (Narrative Interpreter)**: Converts visual insights into English narratives for storytelling.
- **Agent 7 (Insight Synthesizer)**: Produces executive-level summaries and key takeaways.
- **Orchestrator**: Coordinates Agents 1–7, manages data flow, logging, and consolidated outputs.
- **Streamlit Front-End**: Interactive dashboard with tabs for Visualizations, Narratives, and Insights.

---

## Technology Stack
- **Python 3.11+**
- **Libraries**:
  - pandas (data manipulation)
  - numpy (numerical operations)
  - scikit-learn (ML modeling)
  - plotly (interactive charts)
  - streamlit (dashboard UI)
  - requests (API calls, optional)
- **Dataset**: Titanic dataset (~59 KB, CSV format) from free sources.
- **Licensing**: All libraries and datasets are MIT/Apache licensed or free to use.

---

## Non-Functional Requirements
- **Open-source compliance**: Only MIT/Apache licensed libraries used.
- **Lightweight design**: Minimal dependencies, small dataset size.
- **Extensibility**: Easy to add new agents or swap datasets.
- **Auditability**: Each agent logs its operations for transparency.
- **Reproducibility**: Pipeline runs deterministically with consistent outputs.

---

## Deliverables
- Modular agent scripts (`agents/agent1_curator.py` … `agent7_insight_synthesizer.py`).
- Orchestrator (`orchestrator/pipeline_orchestrator.py`) coordinating all agents.
- Streamlit app (`app/streamlit_app.py`) for interactive exploration.
- Outputs folder (`outputs/`) containing charts and reports.
- Documentation (`README.md`, `REQUIREMENTS.md`, `pipeline-journal.md`).

---

## Attribution
Developed by **Satya Prakash Nigam**  
Powered by [AI AlchemyHub](https://www.aialchemyhub.in)
