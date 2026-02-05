"""Streamlit web interface for Genomics Dataset Miner."""

import json
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

# Add src directory to path to allow importing genomics_miner
app_dir = Path(__file__).parent
project_root = app_dir.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Import config to read LLM settings from .env (after path setup)
from genomics_miner.config import settings  # noqa: E402

# API endpoint
API_URL = "http://localhost:8000/api/v1"


def make_progress_bar(completed: int, total: int, width: int = 30, current: str = None) -> str:
    """Create a tqdm-style text progress bar.

    Args:
        completed: Number of completed items
        total: Total number of items
        width: Width of the progress bar in characters
        current: Current item being processed (optional)

    Returns:
        Formatted progress string like: "12/47 [████████████░░░░░░░░░░░░░░░░░░] geo"
    """
    if total == 0:
        return "0/0 [" + "░" * width + "]"

    ratio = completed / total
    filled = int(width * ratio)
    empty = width - filled

    bar = "█" * filled + "░" * empty

    if current:
        return f"{completed}/{total} [{bar}] {current}"
    else:
        return f"{completed}/{total} [{bar}]"


# Cache for ontology terms
@st.cache_data(ttl=3600)
def search_ontology_terms(ontology_type: str, query: str, limit: int = 10) -> list[dict]:
    """Search ontology terms (cached)."""
    try:
        endpoint = f"{API_URL}/ontology/{ontology_type}"
        response = httpx.get(endpoint, params={"query": query, "limit": limit}, timeout=10.0)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


@st.cache_data(ttl=3600)
def get_sources() -> list[dict]:
    """Get available data sources (cached)."""
    try:
        response = httpx.get(f"{API_URL}/sources", timeout=10.0)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


def simple_text_input(
    label: str,
    key: str,
    placeholder: str = "",
    help_text: str = "",
) -> str | None:
    """Create a simple text input field.

    The search agent handles ontology mapping automatically behind the scenes,
    so users can just type natural language terms like "T cells" or "lung".
    """
    user_input = st.text_input(
        label,
        key=key,
        placeholder=placeholder,
        help=help_text,
    )

    if user_input:
        stripped = user_input.strip()
        return stripped if stripped else None
    return None


def format_accessibility(accessibility: dict | None) -> str:
    """Format accessibility information for display."""
    if not accessibility:
        return "❓ Unknown"

    if not accessibility.get("is_available", False):
        return "❌ Not Available"

    formats = accessibility.get("formats", [])
    requires_auth = accessibility.get("requires_auth", False)

    status = "✅ Available"
    if formats:
        status += f" ({', '.join(formats)})"
    if requires_auth:
        status += " 🔒 Auth Required"

    return status


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Genomics Dataset Miner",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🧬 Genomics Dataset Miner")
    st.markdown("Discover and rank single-cell genomics datasets using LLM-powered analysis")

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Data Sources
        st.subheader("📊 Data Sources")
        sources_data = get_sources()
        selected_sources = []

        for source in sources_data:
            enabled = source.get("enabled", True)
            source_id = source.get("id", "")
            source_name = source.get("name", source_id)

            if enabled:
                if st.checkbox(
                    source_name,
                    value=True,
                    key=f"source_{source_id}",
                    help=source.get("description", ""),
                ):
                    selected_sources.append(source_id)
            else:
                st.checkbox(
                    source_name,
                    value=False,
                    disabled=True,
                    key=f"source_{source_id}_disabled",
                    help=f"{source.get('description', '')} (Disabled in configuration)",
                )

        # LLM Settings
        st.subheader("🤖 LLM Settings")
        st.info("Configure LLM providers for each stage of analysis")

        # Provider options including gemini
        provider_options = ["ollama", "openai", "anthropic", "gemini"]

        # Get default provider indices from config
        def get_provider_index(provider: str) -> int:
            """Get the index of a provider in the options list."""
            try:
                return provider_options.index(provider.lower())
            except ValueError:
                return 0  # Default to ollama if not found

        # Search Agent settings
        search_provider_default_idx = get_provider_index(settings.search_llm_provider)
        st.selectbox(
            "Search Agent",
            options=provider_options,
            index=search_provider_default_idx,
            key="search_provider",
            help="LLM provider for dataset search stage",
        )
        st.text_input(
            "Search Model",
            value=settings.search_llm_model,
            key="search_model",
            help="Model name for search agent",
        )

        # Accessibility Screener settings
        screen_provider_default_idx = get_provider_index(settings.screen_llm_provider)
        st.selectbox(
            "Accessibility Screener",
            options=provider_options,
            index=screen_provider_default_idx,
            key="screen_provider",
            help="LLM provider for accessibility screening stage",
        )
        st.text_input(
            "Screen Model",
            value=settings.screen_llm_model,
            key="screen_model",
            help="Model name for accessibility screener",
        )

        # Relevance Ranker settings
        rank_provider_default_idx = get_provider_index(settings.rank_llm_provider)
        st.selectbox(
            "Relevance Ranker",
            options=provider_options,
            index=rank_provider_default_idx,
            key="rank_provider",
            help="LLM provider for relevance ranking stage",
        )
        st.text_input(
            "Rank Model",
            value=settings.rank_llm_model,
            key="rank_model",
            help="Model name for relevance ranker",
        )

        st.caption(
            "💡 Note: LLM settings are configured via .env file. "
            "UI settings are for reference only."
        )

    # Main query interface
    st.header("🔍 Search Query")

    data_type = st.selectbox(
        "Data Type",
        [
            "scRNA-seq",
            "scATAC-seq",
            "Multiome (RNA+ATAC)",
            "CITE-seq",
            "Spatial Transcriptomics",
            "Other",
        ],
        help="Type of single-cell genomics data",
    )

    must_haves = st.text_input(
        "Must haves (optional)",
        key="must_haves_input",
        placeholder="e.g., human, T cells, lung — strict requirements",
        help=(
            "Strict requirements for the search. Can include species, cell type, "
            "tissue, or other filters. Ontology mapping is automatic."
        ),
    )

    research_question = st.text_area(
        "Research Question",
        placeholder=(
            "What biological question are you trying to answer? "
            "(e.g., 'How do T cells respond to immunotherapy in lung cancer?')"
        ),
        height=100,
        help=(
            "Describe your research question. This will be used to narrow the search "
            "and rank datasets by relevance."
        ),
    )

    # Search button
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        search_button = st.button("🔍 Search Datasets", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)

    if clear_button:
        st.rerun()

    # Initialize session state for results
    if "search_results" not in st.session_state:
        st.session_state.search_results = None
    if "search_metadata" not in st.session_state:
        st.session_state.search_metadata = None

    # Perform search
    if search_button:
        if not research_question:
            st.error("❌ Please provide a research question")
            st.stop()

        # Prepare query
        must_haves_val = (
            (must_haves.strip() or None) if (must_haves and must_haves.strip()) else None
        )
        query_data = {
            "data_type": data_type,
            "must_haves": must_haves_val,
            "research_question": research_question,
            "sources": selected_sources if selected_sources else None,
        }

        # Progress display
        st.subheader("🔍 Search Progress")

        # Progress placeholders using code blocks for monospace font
        search_label = st.empty()
        search_bar = st.empty()

        access_label = st.empty()
        access_bar = st.empty()

        rank_label = st.empty()
        rank_bar = st.empty()

        overall_status = st.empty()

        # Track state for final display
        final_datasets_found = 0
        final_accessible = 0
        final_ranked = 0
        search_queries = {}  # Track search queries from each source

        try:
            # Use streaming endpoint
            with httpx.stream(
                "POST",
                f"{API_URL}/search/stream",
                json=query_data,
                timeout=600.0,
            ) as response:
                response.raise_for_status()

                result_data = None

                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue

                    data = json.loads(line[6:])
                    event_type = data.get("type")
                    stage = data.get("stage", "")

                    if event_type == "progress":
                        if stage == "validating":
                            search_label.markdown("**🔍 Validating configuration...**")

                        elif stage == "searching":
                            completed = data.get("completed", 0)
                            total = data.get("total", 0)
                            current = data.get("current")
                            datasets_found = data.get("datasets_found")

                            if datasets_found is not None:
                                # Search complete - capture search queries
                                final_datasets_found = datasets_found
                                search_queries = data.get("search_queries", {})
                                search_label.markdown(
                                    f"**✅ Searching sources** — Found {datasets_found} datasets"
                                )
                                search_bar.code(make_progress_bar(total, total), language=None)
                            else:
                                # Still searching
                                search_label.markdown("**🔎 Searching sources**")
                                search_bar.code(
                                    make_progress_bar(completed, total, current=current),
                                    language=None,
                                )

                        elif stage == "screening":
                            completed = data.get("completed", 0)
                            total = data.get("total", 0)
                            current = data.get("current")
                            accessible = data.get("accessible")

                            if accessible is not None:
                                # Screening complete
                                final_accessible = accessible
                                access_label.markdown(
                                    f"**✅ Checking accessibility** — {accessible} accessible"
                                )
                                access_bar.code(make_progress_bar(total, total), language=None)
                            else:
                                # Still screening
                                access_label.markdown("**📋 Checking accessibility**")
                                access_bar.code(
                                    make_progress_bar(completed, total, current=current),
                                    language=None,
                                )

                        elif stage == "ranking":
                            completed = data.get("completed", 0)
                            total = data.get("total", 0)
                            current = data.get("current")

                            if current is None and completed == total:
                                # Ranking complete
                                final_ranked = completed
                                rank_label.markdown(
                                    f"**✅ Ranking by relevance** — {completed} ranked"
                                )
                                rank_bar.code(make_progress_bar(total, total), language=None)
                            else:
                                # Still ranking
                                rank_label.markdown("**⭐ Ranking by relevance**")
                                rank_bar.code(
                                    make_progress_bar(completed, total, current=current),
                                    language=None,
                                )

                    elif event_type == "error":
                        error_msg = data.get("message", "Unknown error")
                        overall_status.error(f"❌ Error: {error_msg}")
                        st.session_state.search_results = None

                        # Show helpful suggestions
                        if "ollama" in error_msg.lower() or "api key" in error_msg.lower():
                            st.info(
                                "💡 **Configuration Issue**\n\n"
                                "- Ollama not running? Start with `ollama serve`\n"
                                "- Missing API keys? Check your `.env` file"
                            )
                        break

                    elif event_type == "result":
                        result_data = data
                        overall_status.success(
                            f"✅ Done! Found {final_datasets_found} → {final_accessible} "
                            f"accessible → {final_ranked} ranked"
                        )

            # Process final results
            if result_data:
                st.session_state.search_results = result_data.get("results", [])
                st.session_state.search_metadata = {
                    "total_found": result_data.get("total_found", 0),
                    "total_accessible": result_data.get("total_accessible", 0),
                    "total_ranked": result_data.get("total_ranked", 0),
                    "errors": None,
                    "search_queries": search_queries,
                    "relevance_criteria_summary": result_data.get("relevance_criteria_summary"),
                    "relevance_citations": result_data.get("relevance_citations"),
                }

        except httpx.HTTPStatusError as e:
            overall_status.error(f"❌ API Error ({e.response.status_code})")
            try:
                error_detail = e.response.json().get("detail", str(e))
            except Exception:
                error_detail = str(e)
            st.error(error_detail)
            st.session_state.search_results = None

        except httpx.TimeoutException:
            overall_status.error("⏱️ Request timed out")
            st.error("The search is taking too long. Please try again.")
            st.session_state.search_results = None

        except httpx.RequestError as e:
            overall_status.error("❌ Connection Error")
            st.error(f"Cannot connect to API: {e}")
            st.info("💡 Make sure the FastAPI server is running on http://localhost:8000")
            st.session_state.search_results = None

        except Exception as e:
            overall_status.error("❌ Unexpected Error")
            st.error(f"Error: {e}")
            st.session_state.search_results = None

    # Display results
    if st.session_state.search_results is not None:
        results = st.session_state.search_results
        metadata = st.session_state.search_metadata

        if not results:
            st.warning("⚠️ No datasets found matching your criteria")

            # Display errors if available
            if metadata and metadata.get("errors"):
                st.error("**Issues encountered during search:**")
                for error in metadata["errors"]:
                    with st.expander("Error Details", expanded=True):
                        st.text(error)

            if metadata:
                st.info(
                    f"Found {metadata['total_found']} datasets, "
                    f"{metadata['total_accessible']} accessible, "
                    f"{metadata['total_ranked']} ranked"
                )

                # Provide helpful suggestions if no results
                if metadata["total_found"] == 0:
                    st.info(
                        "💡 **Suggestions:**\n"
                        "  - Try broader search terms\n"
                        "  - Check that data sources are enabled\n"
                        "  - Verify network connectivity\n"
                        "  - Check server logs for data source errors"
                    )
                elif metadata["total_found"] > 0 and metadata["total_accessible"] == 0:
                    st.info(
                        "💡 **Found datasets but none are accessible.**\n"
                        "This may indicate authentication requirements or data format issues."
                    )
        else:
            # Results summary
            st.success(f"✅ Found {len(results)} relevant datasets")
            if metadata:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Found", metadata["total_found"])
                with col2:
                    st.metric("Accessible", metadata["total_accessible"])
                with col3:
                    st.metric("Ranked", metadata["total_ranked"])

                # Display search queries used by each source
                search_queries = metadata.get("search_queries", {})
                if search_queries:
                    with st.expander("🔍 Search Queries Used", expanded=False):
                        for source_name, query_str in search_queries.items():
                            st.markdown(f"**{source_name.upper()}**")
                            st.code(query_str, language=None)

            # Relevance criteria summary (what the relevance LLM looked for, from PaperQA2)
            relevance_summary = metadata.get("relevance_criteria_summary") if metadata else None
            relevance_citations = metadata.get("relevance_citations") if metadata else None
            if relevance_summary:
                st.subheader("📚 What we looked for (relevance criteria)")
                st.caption(
                    "Summary from the literature (PaperQA2) used to rank datasets by relevance to your research question."
                )
                st.info(relevance_summary)
                if relevance_citations:
                    st.markdown("**Literature citations (PMIDs):**")
                    for pmid in relevance_citations[:10]:
                        st.markdown(f"- [PMID {pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid})")
                    if len(relevance_citations) > 10:
                        st.caption(f"... and {len(relevance_citations) - 10} more.")

            # Export options
            st.subheader("📥 Export Results")
            col1, col2 = st.columns(2)

            with col1:
                # Prepare CSV export
                df_data = []
                for result in results:
                    dataset = result["dataset"]
                    df_data.append(
                        {
                            "Rank": results.index(result) + 1,
                            "Title": dataset.get("title", ""),
                            "Source": dataset.get("source", ""),
                            "Dataset ID": dataset.get("dataset_id", ""),
                            "Data Type": dataset.get("data_type", ""),
                            "Organism": dataset.get("organism", ""),
                            "Tissue": dataset.get("tissue", ""),
                            "Cell Types": ", ".join(dataset.get("cell_types", [])),
                            "Relevance Score": result.get("relevance_score", 0),
                            "Accessibility": format_accessibility(dataset.get("accessibility")),
                            "URL": dataset.get("url", ""),
                        }
                    )

                df = pd.DataFrame(df_data)
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📊 Download CSV",
                    data=csv,
                    file_name="genomics_datasets_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with col2:
                # Prepare JSON export
                json_str = json.dumps(results, indent=2, default=str)
                st.download_button(
                    label="📄 Download JSON",
                    data=json_str,
                    file_name="genomics_datasets_results.json",
                    mime="application/json",
                    use_container_width=True,
                )

            # Results table
            st.subheader("📋 Results")

            # Create sortable dataframe
            table_data = []
            for i, result in enumerate(results, 1):
                dataset = result["dataset"]
                table_data.append(
                    {
                        "Rank": i,
                        "Score": f"{result.get('relevance_score', 0):.1f}",
                        "Title": (
                            dataset.get("title", "")[:80] + "..."
                            if len(dataset.get("title", "")) > 80
                            else dataset.get("title", "")
                        ),
                        "Source": dataset.get("source", "").upper(),
                        "Dataset ID": dataset.get("dataset_id", ""),
                        "Data Type": dataset.get("data_type", ""),
                        "Tissue": (
                            dataset.get("tissue", "")[:40] + "..."
                            if len(dataset.get("tissue", "")) > 40
                            else dataset.get("tissue", "")
                        ),
                        "Cell Types": ", ".join(dataset.get("cell_types", [])[:3])
                        + ("..." if len(dataset.get("cell_types", [])) > 3 else ""),
                        "Accessibility": format_accessibility(dataset.get("accessibility")),
                    }
                )

            results_df = pd.DataFrame(table_data)

            # Display sortable table
            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Score": st.column_config.TextColumn("Score", width="small"),
                    "Title": st.column_config.TextColumn("Title", width="large"),
                    "Source": st.column_config.TextColumn("Source", width="small"),
                    "Dataset ID": st.column_config.TextColumn("Dataset ID", width="medium"),
                    "Data Type": st.column_config.TextColumn("Data Type", width="small"),
                    "Tissue": st.column_config.TextColumn("Tissue", width="medium"),
                    "Cell Types": st.column_config.TextColumn("Cell Types", width="medium"),
                    "Accessibility": st.column_config.TextColumn("Accessibility", width="medium"),
                },
            )

            # Detailed results with expanders
            st.subheader("📖 Detailed Results")
            for i, result in enumerate(results, 1):
                dataset = result["dataset"]
                score = result.get("relevance_score", 0)
                rationale = result.get("ranking_rationale", "")
                cited_papers = result.get("cited_papers", [])

                title = dataset.get("title", "Untitled")
                source_upper = dataset.get("source", "").upper()
                expander_title = f"#{i} - {title} | Score: {score:.1f}/100 | {source_upper}"
                with st.expander(
                    expander_title,
                    expanded=(i == 1),  # Expand first result by default
                ):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("### 📊 Dataset Information")
                        st.markdown(f"**Source:** `{dataset.get('source', 'N/A')}`")
                        st.markdown(f"**Dataset ID:** `{dataset.get('dataset_id', 'N/A')}`")
                        st.markdown(f"**Data Type:** {dataset.get('data_type', 'N/A')}")

                        if dataset.get("organism"):
                            st.markdown(f"**Organism:** {dataset.get('organism')}")
                        if dataset.get("tissue"):
                            st.markdown(f"**Tissue:** {dataset.get('tissue')}")
                        if dataset.get("cell_types"):
                            st.markdown(
                                f"**Cell Types:** {', '.join(dataset.get('cell_types', []))}"
                            )

                        if dataset.get("sample_count"):
                            st.markdown(f"**Samples:** {dataset.get('sample_count'):,}")
                        if dataset.get("cell_count"):
                            st.markdown(f"**Cells:** {dataset.get('cell_count'):,}")

                        # Accessibility info
                        accessibility = dataset.get("accessibility")
                        if accessibility:
                            st.markdown("### 🔓 Accessibility")
                            st.markdown(f"**Status:** {format_accessibility(accessibility)}")
                            if accessibility.get("notes"):
                                st.info(accessibility.get("notes"))

                    with col2:
                        st.markdown("### 📄 Publication")
                        if dataset.get("publication_title"):
                            st.markdown(f"**Title:** {dataset.get('publication_title')}")
                        if dataset.get("publication_pmid"):
                            pmid = dataset.get("publication_pmid")
                            st.markdown(
                                f"**PMID:** [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid})"
                            )
                        if dataset.get("abstract"):
                            with st.expander("Abstract"):
                                st.write(dataset.get("abstract"))

                        if dataset.get("url"):
                            st.markdown("### 🔗 Links")
                            st.markdown(f"[View Dataset →]({dataset.get('url')})")

                    st.markdown("### 📝 Description")
                    st.write(dataset.get("description", "No description available"))

                    st.markdown("### 🎯 Relevance Rationale")
                    st.write(rationale)

                    if cited_papers:
                        st.markdown("### 📚 Cited Papers")
                        for pmid in cited_papers:
                            st.markdown(f"- [PMID {pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid})")


if __name__ == "__main__":
    main()
