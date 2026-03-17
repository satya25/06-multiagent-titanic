"""
===============================================================================
Pipeline Orchestrator (Titanic Multi-Agent System with Agent 7)
===============================================================================

File: pipeline_orchestrator.py
Location: orchestrator/

Purpose:
--------
Coordinates execution of Agents 1–7 in sequence. Manages data flow, logging,
and error handling. Provides a single entry point for running the full pipeline.

Enhancements:
-------------
- Returns figures (Agent 5), narratives (Agent 6), and synthesized insights (Agent 7).
- Supports both CLI and Streamlit logging (avoids closed file errors).
===============================================================================
"""

import traceback


def run_pipeline(file_path: str = "titanic.csv", logger=print) -> dict:
    """
    Executes the full Titanic pipeline using Agents 1–7.

    Parameters
    ----------
    file_path : str, optional
        Path to Titanic CSV dataset. Defaults to "titanic.csv".
    logger : callable, optional
        Logging function (default: print). Use st.write/st.error in Streamlit.

    Returns
    -------
    dict
        Dictionary containing:
        - "figs": Plotly figures from Agent 5.
        - "narratives": English interpretations from Agent 6.
        - "insights": Synthesized executive summary and takeaways from Agent 7.
    """
    try:
        from agents.agent1_curator import agent1_cleanse
        from agents.agent2_features import agent2_features
        from agents.agent3_modeler import agent3_model
        from agents.agent4_features import agent4_features
        from agents.agent5_visualizer import agent5_visualizer
        from agents.agent6_narrative_interpreter import agent6_narrative
        from agents.agent7_insight_synthesizer import agent7_synthesize

        logger("🚀 Starting pipeline orchestration...\n")

        # Agent 1
        df1 = agent1_cleanse(file_path)
        logger(f"✅ Agent 1 complete. Shape: {df1.shape}")

        # Agent 2
        df2 = agent2_features(file_path)
        logger(f"✅ Agent 2 complete. Shape: {df2.shape}")

        # Agent 3
        model_results = agent3_model(file_path)
        logger(f"✅ Agent 3 complete. Predictions shape: {model_results.shape}")

        # Agent 4
        df4 = agent4_features(file_path)
        logger(f"✅ Agent 4 complete. Shape: {df4.shape}")

        # Agent 5
        figs = agent5_visualizer(file_path)
        logger(f"✅ Agent 5 complete. Visualizations generated: {list(figs.keys())}")

        # Agent 6
        narratives = agent6_narrative(file_path)
        logger(f"✅ Agent 6 complete. Narratives generated: {list(narratives.keys())}")

        # Agent 7
        insights = agent7_synthesize(file_path)
        logger("✅ Agent 7 complete. Insights synthesized.")

        logger("\n🎉 Pipeline execution finished successfully.")
        return {"figs": figs, "narratives": narratives, "insights": insights}

    except Exception as e:
        logger("❌ Pipeline execution failed.")
        traceback.print_exc()
        return {}


def main() -> None:
    """Main entry point for the orchestrator script."""
    run_pipeline()


if __name__ == "__main__":
    main()
