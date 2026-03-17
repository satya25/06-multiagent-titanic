
# Titanic Multi-Agent Pipeline

## Overview
This project demonstrates a modular multi-agent pipeline application using the Titanic dataset.  
The pipeline is designed to be lightweight, extensible, and fully open-source, relying only on MIT/Apache-licensed libraries and free datasets/APIs.  
It integrates data cleansing, feature engineering, modeling, visualization, narrative interpretation, and executive insight synthesis into one cohesive system.

## Pipeline Architecture
1. **Agent 1: Data Curator**
   - Cleanses raw Titanic dataset.
   - Handles missing values and normalizes schema.

2. **Agent 2: Feature Engineer**
   - Encodes categorical variables and scales numerical features.
   - Drops non-essential text columns for ML readiness.

3. **Agent 3: Modeler**
   - Adds engineered features (FamilySize, IsAlone, Title).
   - Trains Gradient Boosting model and evaluates accuracy.
   - Produces predictions DataFrame.

4. **Agent 4: Feature Synthesizer**
   - Enriches dataset with derived features (AgeBand, FareBand).
   - Simplifies categorical encodings for deeper analysis.

5. **Agent 5: Visualizer**
   - Generates interactive Plotly charts:
     - Survival by gender and class.
     - Age and fare distributions.
     - Confusion matrix of predictions.

6. **Agent 6: Narrative Interpreter**
   - Converts charts into English narratives.
   - Provides contextual explanations for visual insights.

7. **Agent 7: Insight Synthesizer**
   - Produces executive-level summaries.
   - Generates concise bullet-point takeaways.

8. **Orchestrator**
   - Coordinates Agents 1–7 in sequence.
   - Manages data flow, logging, and error handling.
   - Returns consolidated outputs for dashboard integration.

9. **Streamlit Front-End**
   - Interactive dashboard with three tabs:
     - **📊 Visualizations** – Charts with interpretations.
     - **📝 Narratives** – Summarized explanations.
     - **💡 Insights** – Executive summary and key takeaways.
   - Footer attribution:  
     *Developed by Satya Prakash Nigam · Powered by [AI AlchemyHub](https://www.aialchemyhub.in)*

## Features
- End-to-end pipeline from dataset ingestion to executive insights.
- Modular agent design for clarity and extensibility.
- Interactive dashboard built with Streamlit and Plotly.
- Outputs saved to `outputs/` folder for archival.
- Free-to-use datasets and libraries under permissive licenses.

## Project Structure
```
.
|-- README.md
|-- REQUIREMENTS.md         # Requirements document
|-- requirements.txt        # Python dependencies
|-- agents/                 # Agents 1–7
|-- orchestrator/           # Pipeline orchestrator
|-- app/                    # Streamlit front-end
|-- outputs/                # Generated charts and reports
|-- tests/                  # Folder for future unit tests
|-- pipeline-journal.md     # Development journal
|-- pipeline_app.py         # Initial orchestrator script
|-- check-environment.py    # Environment validation script
|-- titanic.csv             # Dataset
```

## Installation
Clone the repository and install dependencies:
```bash
git clone  http://github.com/satya25/06-multiagent-titanic
cd 06-multiagent-titanic
pip install -r requirements.txt
```

## Developer Setup
Before running the pipeline, validate your environment:

```bash
python check-environment.py
```

This script will:
- Verify installation of all required libraries (pandas, numpy, scikit-learn, streamlit, plotly, requests, xarray, matplotlib, seaborn).
- Print installed versions or highlight missing packages.
- Ensure your setup matches the pinned versions in `requirements.txt`.

If any library is missing, install it using:
```bash
pip install -r requirements.txt
```

You can also run the placeholder tests to confirm that the testing framework (`pytest`) is set up correctly:

```bash
pytest tests/
```

This will execute the dummy test in `tests/test_placeholder.py` and verify that your environment is ready for adding real unit tests later.

## Usage
Run the Streamlit dashboard:
```bash
streamlit run app/streamlit_app.py
```

Run the orchestrator directly (CLI mode):
```bash
python orchestrator/pipeline_orchestrator.py
```

## License
This project uses only MIT/Apache-licensed libraries and free datasets/APIs.  
All code is open-source and free to use under permissive terms.

## Attribution
Developed by **Satya Prakash Nigam**  
Powered by [AI AlchemyHub](https://www.aialchemyhub.in)
 

