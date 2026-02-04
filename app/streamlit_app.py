"""Streamlit web interface for Genomics Dataset Miner."""

import streamlit as st
import httpx
from typing import Any

# API endpoint
API_URL = "http://localhost:8000/api/v1"


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Genomics Dataset Miner",
        page_icon="🧬",
        layout="wide",
    )

    st.title("🧬 Genomics Dataset Miner")
    st.markdown(
        "Discover and rank single-cell genomics datasets using LLM-powered analysis"
    )

    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")

        st.subheader("Data Sources")
        sources = []
        if st.checkbox("GEO", value=True):
            sources.append("geo")
        if st.checkbox("CELLxGENE Census", value=True):
            sources.append("cellxgene")
        if st.checkbox("Single Cell Portal", value=True):
            sources.append("scp")
        if st.checkbox("Human Cell Atlas", value=True):
            sources.append("hca")
        if st.checkbox("ArrayExpress", value=True):
            sources.append("arrayexpress")

        st.subheader("LLM Settings")
        st.info("LLM provider settings are configured via .env file")

    # Main query interface
    st.header("Search Query")

    col1, col2 = st.columns(2)

    with col1:
        data_type = st.selectbox(
            "Data Type",
            [
                "scRNA-seq",
                "scATAC-seq",
                "Multiome (RNA+ATAC)",
                "CITE-seq",
                "Spatial Transcriptomics",
            ],
        )

        tissue = st.text_input(
            "Tissue/Organ (optional)",
            placeholder="e.g., lung, brain, tumor microenvironment",
        )

    with col2:
        cell_type = st.text_input(
            "Cell Type (optional)",
            placeholder="e.g., T cells, macrophages, neurons",
        )

        keywords = st.text_input(
            "Additional Keywords (optional)",
            placeholder="comma-separated keywords",
        )

    research_question = st.text_area(
        "Research Question",
        placeholder="What biological question are you trying to answer?",
        height=100,
    )

    # Search button
    if st.button("Search Datasets", type="primary"):
        if not research_question:
            st.error("Please provide a research question")
            return

        with st.spinner("Searching datasets..."):
            try:
                # Prepare query
                query_data = {
                    "data_type": data_type,
                    "tissue": tissue or None,
                    "cell_type": cell_type or None,
                    "research_question": research_question,
                    "keywords": [k.strip() for k in keywords.split(",")] if keywords else None,
                    "sources": sources if sources else None,
                }

                # Call API
                response = httpx.post(
                    f"{API_URL}/search",
                    json=query_data,
                    timeout=300.0,
                )
                response.raise_for_status()
                results = response.json()

                # Display results
                if not results:
                    st.warning("No datasets found matching your criteria")
                    return

                st.success(f"Found {len(results)} relevant datasets")

                # Display ranked results
                st.header("Results")
                for i, result in enumerate(results, 1):
                    dataset = result["dataset"]
                    score = result["relevance_score"]
                    rationale = result["ranking_rationale"]

                    with st.expander(
                        f"#{i} - {dataset['title']} (Score: {score:.1f}/100)"
                    ):
                        st.markdown(f"**Source:** {dataset['source']}")
                        st.markdown(f"**Dataset ID:** {dataset['dataset_id']}")
                        st.markdown(f"**Data Type:** {dataset['data_type']}")

                        if dataset.get("organism"):
                            st.markdown(f"**Organism:** {dataset['organism']}")
                        if dataset.get("tissue"):
                            st.markdown(f"**Tissue:** {dataset['tissue']}")
                        if dataset.get("cell_types"):
                            st.markdown(
                                f"**Cell Types:** {', '.join(dataset['cell_types'])}"
                            )

                        st.markdown("**Description:**")
                        st.write(dataset.get("description", "N/A"))

                        st.markdown("**Relevance Rationale:**")
                        st.write(rationale)

                        if dataset.get("url"):
                            st.markdown(f"[View Dataset]({dataset['url']})")

            except httpx.HTTPError as e:
                st.error(f"Error connecting to API: {e}")
            except Exception as e:
                st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
