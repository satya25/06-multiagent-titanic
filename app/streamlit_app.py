"""
===============================================================================
Streamlit Front-End (Titanic Multi-Agent Pipeline with Agent 7)
===============================================================================

File: streamlit_app.py
Location: app/

Purpose:
--------
Provides a user interface for the Titanic multi-agent pipeline. Calls the
orchestrator to run Agents 1–7 and displays results interactively.

Key Responsibilities:
---------------------
1. Provide a clean UI for pipeline execution.
2. Embed Plotly charts (Agent 5) directly inside the app.
3. Display Agent 6 narrative interpretations alongside charts.
4. Present Agent 7 synthesized executive summary and key takeaways.
5. Organize outputs into tabs for clarity.
6. Display footer attribution to Satya and AI AlchemyHub.

Enhancements:
-------------
- Sanitizes logs for Streamlit (removes emojis).
- Uses Streamlit tabs for Charts, Narratives, and Insights.
- Adds expanders for narrative sections to keep UI tidy.
- Updated chart rendering to use `width='stretch'` instead of deprecated
  `use_container_width`.
- Added footer attribution.
===============================================================================
"""

import streamlit as st
import re
from orchestrator.pipeline_orchestrator import run_pipeline


def sanitize_logs(logs: str) -> str:
    """Remove emojis/unicode that Streamlit cannot render cleanly."""
    return re.sub(r"[^\x00-\x7F]+", "", logs)


def main() -> None:
    """Main entry point for the Streamlit app."""
    st.set_page_config(page_title="Titanic Multi-Agent Dashboard", layout="wide")
    st.title("🚢 Titanic Multi-Agent Storytelling Dashboard")
    st.markdown("This app runs the full pipeline (Agents 1–7) via the orchestrator.")

    if st.button("Run Pipeline"):
        st.info("Pipeline execution started...")

        try:
            results = run_pipeline()
        except Exception as e:
            st.error(f"Pipeline execution failed: {e}")
            return

        if not results:
            st.error("Pipeline execution failed. No results returned.")
            return

        figs = results.get("figs", {})
        narratives = results.get("narratives", {})
        insights = results.get("insights", {})

        st.success("Pipeline execution finished. Outputs generated in `outputs/` folder.")

        # Tabs for structured UI
        tab1, tab2, tab3 = st.tabs(["📊 Visualizations", "📝 Narratives", "💡 Insights"])

        # Tab 1: Visualizations
        with tab1:
            st.subheader("Interactive Visualizations")
            for name, fig in figs.items():
                st.plotly_chart(fig, width="stretch")
                if name in narratives:
                    with st.expander(f"Interpretation: {name.capitalize()}"):
                        st.markdown(narratives[name])

        # Tab 2: Narratives
        with tab2:
            st.subheader("Narrative Summaries")
            for key, text in narratives.items():
                with st.expander(f"{key.capitalize()} Narrative"):
                    st.markdown(text)

        # Tab 3: Insights
        with tab3:
            st.subheader("Executive Summary")
            st.markdown(insights.get("summary", "No summary available."))

            st.subheader("Key Takeaways")
            for point in insights.get("takeaways", []):
                st.markdown(f"- {point}")

    # Footer attribution
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; font-size: 14px;'>"
        "Developed by <b>Satya Prakash Nigam</b> · Powered by "
        "<a href='https://www.aialchemyhub.in' target='_blank'>AI AlchemyHub</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
