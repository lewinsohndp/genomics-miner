"""Streamlit web interface for Genomics Dataset Miner."""

import json

import httpx
import pandas as pd
import streamlit as st

# API endpoint
API_URL = "http://localhost:8000/api/v1"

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


def autocomplete_input(
    label: str,
    ontology_type: str,
    key: str,
    placeholder: str = "",
    help_text: str = "",
) -> str | None:
    """Create an autocomplete input field for ontology terms."""
    # Initialize session state for selected term
    if f"{key}_selected" not in st.session_state:
        st.session_state[f"{key}_selected"] = None
    
    user_input = st.text_input(
        label,
        key=key,
        placeholder=placeholder,
        help=help_text,
        value=st.session_state[f"{key}_selected"] or "",
    )
    
    # Reset selected if user is typing something new
    if user_input != st.session_state[f"{key}_selected"]:
        st.session_state[f"{key}_selected"] = None
    
    if user_input and len(user_input) >= 2:
        terms = search_ontology_terms(ontology_type, user_input, limit=10)
        if terms:
            term_options = [""] + [f"{term['name']} ({term['id']})" for term in terms]
            selected = st.selectbox(
                "💡 Suggestions",
                options=term_options,
                key=f"{key}_select",
                help=f"Select from matching {ontology_type} terms",
                label_visibility="collapsed",
            )
            if selected:
                # Extract the term name (without ID)
                term_name = selected.split(" (")[0] if " (" in selected else selected
                st.session_state[f"{key}_selected"] = term_name
                return term_name
    
    return user_input if user_input else None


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
    st.markdown(
        "Discover and rank single-cell genomics datasets using LLM-powered analysis"
    )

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
        
        search_provider = st.selectbox(
            "Search Agent",
            options=["ollama", "openai", "anthropic"],
            index=0,
            key="search_provider",
            help="LLM provider for dataset search stage",
        )
        search_model = st.text_input(
            "Search Model",
            value="llama3" if search_provider == "ollama" else "gpt-4o-mini",
            key="search_model",
            help="Model name for search agent",
        )
        
        screen_provider = st.selectbox(
            "Accessibility Screener",
            options=["ollama", "openai", "anthropic"],
            index=0,
            key="screen_provider",
            help="LLM provider for accessibility screening stage",
        )
        screen_model = st.text_input(
            "Screen Model",
            value="llama3" if screen_provider == "ollama" else "gpt-4o-mini",
            key="screen_model",
            help="Model name for accessibility screener",
        )
        
        rank_provider = st.selectbox(
            "Relevance Ranker",
            options=["ollama", "openai", "anthropic"],
            index=1,  # Default to OpenAI for ranking
            key="rank_provider",
            help="LLM provider for relevance ranking stage",
        )
        rank_model = st.text_input(
            "Rank Model",
            value="gpt-4o-mini" if rank_provider == "openai" else "llama3",
            key="rank_model",
            help="Model name for relevance ranker",
        )
        
        st.caption("💡 Note: LLM settings are configured via .env file. UI settings are for reference only.")

    # Main query interface
    st.header("🔍 Search Query")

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
                "Other",
            ],
            help="Type of single-cell genomics data",
        )

        tissue = autocomplete_input(
            "Tissue/Organ (optional)",
            "tissues",
            "tissue_input",
            placeholder="e.g., lung, brain, tumor microenvironment",
            help_text="Search UBERON ontology terms for tissues/organs",
        )

    with col2:
        cell_type = autocomplete_input(
            "Cell Type (optional)",
            "cell-types",
            "cell_type_input",
            placeholder="e.g., T cells, macrophages, neurons",
            help_text="Search Cell Ontology terms for cell types",
        )

        keywords = st.text_input(
            "Additional Keywords (optional)",
            placeholder="comma-separated keywords",
            help="Additional search terms to refine results",
        )

    research_question = st.text_area(
        "Research Question",
        placeholder="What biological question are you trying to answer? (e.g., 'How do T cells respond to immunotherapy in lung cancer?')",
        height=100,
        help="Describe your research question. This will be used to rank datasets by relevance.",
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

        with st.spinner("🔍 Searching datasets... This may take a few minutes."):
            try:
                # Prepare query
                query_data = {
                    "data_type": data_type,
                    "tissue": tissue or None,
                    "cell_type": cell_type or None,
                    "research_question": research_question,
                    "keywords": [k.strip() for k in keywords.split(",")] if keywords else None,
                    "sources": selected_sources if selected_sources else None,
                }

                # Call API
                response = httpx.post(
                    f"{API_URL}/search",
                    json=query_data,
                    timeout=600.0,  # 10 minutes timeout for long searches
                )
                response.raise_for_status()
                results_data = response.json()

                # Store results in session state
                st.session_state.search_results = results_data.get("results", [])
                st.session_state.search_metadata = {
                    "total_found": results_data.get("total_found", 0),
                    "total_accessible": results_data.get("total_accessible", 0),
                    "total_ranked": results_data.get("total_ranked", 0),
                    "errors": results_data.get("errors"),
                }

            except httpx.HTTPStatusError as e:
                error_detail = "Unknown error"
                try:
                    error_detail = e.response.json().get("detail", str(e))
                except:
                    error_detail = str(e)
                
                # Format error message nicely
                st.error(f"❌ API Error ({e.response.status_code})")
                
                # Display error detail in an expander for long messages
                if len(error_detail) > 200:
                    with st.expander("Error Details", expanded=True):
                        st.text(error_detail)
                else:
                    st.error(error_detail)
                
                # Add helpful suggestions based on status code
                if e.response.status_code == 503:
                    st.info("💡 **Configuration Issue Detected**\n\n"
                           "This usually means:\n"
                           "  - **Ollama not running**: Start it with `ollama serve`\n"
                           "  - **Missing API keys**: Check your `.env` file\n"
                           "  - **Model not installed**: Run `ollama pull <model-name>`\n\n"
                           "Check the error details above for specific guidance.")
                elif e.response.status_code == 400:
                    st.info("💡 Check your query parameters and try again.")
                
                st.session_state.search_results = None
            except httpx.TimeoutException:
                st.error("⏱️ Request timed out. The search may be taking longer than expected.")
                st.session_state.search_results = None
            except httpx.RequestError as e:
                st.error(f"❌ Error connecting to API: {e}")
                st.info("💡 Make sure the FastAPI server is running on http://localhost:8000")
                st.session_state.search_results = None
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")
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
                if metadata['total_found'] == 0:
                    st.info("💡 **Suggestions:**\n"
                           "  - Try broader search terms\n"
                           "  - Check that data sources are enabled\n"
                           "  - Verify network connectivity\n"
                           "  - Check server logs for data source errors")
                elif metadata['total_found'] > 0 and metadata['total_accessible'] == 0:
                    st.info("💡 **Found datasets but none are accessible.**\n"
                           "This may indicate authentication requirements or data format issues.")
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

            # Export options
            st.subheader("📥 Export Results")
            col1, col2 = st.columns(2)
            
            with col1:
                # Prepare CSV export
                df_data = []
                for result in results:
                    dataset = result["dataset"]
                    df_data.append({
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
                    })
                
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
                table_data.append({
                    "Rank": i,
                    "Score": f"{result.get('relevance_score', 0):.1f}",
                    "Title": dataset.get("title", "")[:80] + "..." if len(dataset.get("title", "")) > 80 else dataset.get("title", ""),
                    "Source": dataset.get("source", "").upper(),
                    "Dataset ID": dataset.get("dataset_id", ""),
                    "Data Type": dataset.get("data_type", ""),
                    "Tissue": dataset.get("tissue", "")[:40] + "..." if len(dataset.get("tissue", "")) > 40 else dataset.get("tissue", ""),
                    "Cell Types": ", ".join(dataset.get("cell_types", [])[:3]) + ("..." if len(dataset.get("cell_types", [])) > 3 else ""),
                    "Accessibility": format_accessibility(dataset.get("accessibility")),
                })
            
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

                with st.expander(
                    f"#{i} - {dataset.get('title', 'Untitled')} | Score: {score:.1f}/100 | {dataset.get('source', '').upper()}",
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
                            st.markdown(f"**Cell Types:** {', '.join(dataset.get('cell_types', []))}")
                        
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
                            st.markdown(f"**PMID:** [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid})")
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
