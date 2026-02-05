# Genomics Dataset Miner

Build a web application that uses LLM agents to discover, screen, and rank single-cell genomics datasets from multiple public repositories based on data type and research questions.

## Architecture Overview

```mermaid
flowchart TB
    subgraph frontend [Web Interface]
        UI[Streamlit App]
    end
    
    subgraph backend [Backend Services]
        API[FastAPI Server]
        Orchestrator[Agent Orchestrator]
    end
    
    subgraph agents [LLM Agents]
        SearchAgent[Search Agent]
        ScreenAgent[Accessibility Screener]
        RankAgent[Relevance Ranker]
    end
    
    subgraph llm [LLM Providers]
        LocalLLM[Ollama - Local]
        CloudLLM[OpenAI/Anthropic API]
    end
    
    subgraph sources [Data Sources]
        PubMed[PubMed/PaperQA2]
        GEO[GEO]
        CELLxGENE[CELLxGENE Census]
        SCP[Single Cell Portal]
        HCA[Human Cell Atlas]
        AE[ArrayExpress]
    end
    
    UI --> API
    API --> Orchestrator
    Orchestrator --> SearchAgent
    Orchestrator --> ScreenAgent
    Orchestrator --> RankAgent
    
    SearchAgent --> PubMed
    SearchAgent --> GEO
    SearchAgent --> CELLxGENE
    SearchAgent --> SCP
    SearchAgent --> HCA
    SearchAgent --> AE
    
    ScreenAgent --> LocalLLM
    ScreenAgent --> CloudLLM
    RankAgent --> LocalLLM
    RankAgent --> CloudLLM
```

## Tech Stack

- **Backend**: Python 3.11+, FastAPI
- **Frontend**: Streamlit (fast iteration, good for research tools)
- **LLM Integration**: LiteLLM (unified interface for local/cloud models)
- **Local Models**: Ollama (llama3, mistral, etc.)
- **Cloud Models**: OpenAI, Anthropic (via API keys)
- **Literature Search**: PaperQA2 (FutureHouse)
- **Database Clients**: GEOparse, cellxgene-census, Biopython (Entrez), httpx (for HCA/SCP/ArrayExpress APIs)

## Project Structure

```
genomics-miner/
├── pyproject.toml
├── README.md
├── .env.example
├── src/
│   └── genomics_miner/
│       ├── __init__.py
│       ├── config.py              # Settings and LLM provider config
│       ├── main.py                # FastAPI app entry
│       ├── sources/               # Database connectors
│       │   ├── __init__.py
│       │   ├── base.py            # Abstract base class
│       │   ├── pubmed.py          # PubMed via Entrez + PaperQA2
│       │   ├── geo.py             # GEO via GEOparse
│       │   ├── cellxgene.py       # CELLxGENE Census API
│       │   ├── single_cell_portal.py
│       │   ├── hca.py             # Human Cell Atlas
│       │   └── arrayexpress.py
│       ├── agents/                # LLM agent logic
│       │   ├── __init__.py
│       │   ├── llm_provider.py    # LiteLLM wrapper (local/cloud)
│       │   ├── search_agent.py    # Orchestrates multi-source search
│       │   ├── accessibility_agent.py  # Screens for data availability
│       │   └── relevance_agent.py      # Ranks by research question
│       ├── ontology/              # Biological ontology utilities
│       │   ├── __init__.py
│       │   ├── cell_ontology.py   # Cell Ontology (CL) term lookup
│       │   └── uberon.py          # UBERON tissue/organ term lookup
│       ├── models/                # Pydantic schemas
│       │   ├── __init__.py
│       │   ├── query.py           # Input query (data_type, tissue, cell_type, question)
│       │   ├── dataset.py         # Dataset metadata schema
│       │   └── result.py          # Ranked result with literature-backed rationale
│       └── api/                   # FastAPI routes
│           ├── __init__.py
│           └── routes.py
├── app/
│   └── streamlit_app.py           # Web UI
└── tests/
```

## Key Implementation Details

### 1. LLM Provider Abstraction (`src/genomics_miner/agents/llm_provider.py`)

Use LiteLLM to provide a unified interface:

```python
from litellm import completion

class LLMProvider:
    def __init__(self, provider: str = "ollama", model: str = "llama3"):
        self.provider = provider
        self.model = model if provider == "ollama" else f"{provider}/{model}"
    
    def complete(self, messages: list, **kwargs) -> str:
        response = completion(model=self.model, messages=messages, **kwargs)
        return response.choices[0].message.content
```

Configuration allows per-step model selection:

- `SEARCH_LLM_PROVIDER`: ollama | openai | anthropic
- `SCREEN_LLM_PROVIDER`: ollama | openai | anthropic  
- `RANK_LLM_PROVIDER`: ollama | openai | anthropic

### 2. Data Source Connectors

Each source implements a common interface:

```python
class DataSource(ABC):
    @abstractmethod
    async def search(self, data_type: str, keywords: list[str]) -> list[DatasetMetadata]:
        """Search for datasets matching criteria"""
    
    @abstractmethod
    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check if dataset is downloadable and in what formats"""
```

**Key libraries per source**:

- **GEO**: `GEOparse` + Biopython `Entrez.esearch`
- **CELLxGENE**: `cellxgene-census` (`open_soma()`, metadata queries)
- **HCA**: HCA Data Portal API via `httpx` (Python package deprecated)
- **PubMed**: `paper-qa` (PaperQA2) for literature + Entrez for metadata
- **Single Cell Portal**: REST API via `httpx`
- **ArrayExpress**: REST API via `httpx`

### 3. Three-Stage Agent Pipeline

**Stage 1: Search Agent**

- Parses user query to extract:
  - Data type keywords (scRNA-seq, ATAC, multiome, etc.)
  - Tissue/organ specificity (e.g., "lung", "brain", "tumor microenvironment")
  - Cell type constraints (e.g., "T cells", "macrophages", "neurons")
- Uses LLM to interpret natural language queries and map to ontology terms (Cell Ontology, UBERON for tissues)
- Queries all enabled sources in parallel with tissue/cell type filters where APIs support it:
  - CELLxGENE: Native filtering via `cell_type`, `tissue` columns
  - HCA: Filtering via organ/cell type metadata
  - GEO/SCP: Keyword-based filtering, then LLM post-filters results
- Deduplicates results (same dataset may appear in multiple sources)
- Uses PaperQA2 to find relevant papers, then extracts dataset accessions

**Stage 2: Accessibility Screener**

- For each candidate dataset, checks:
  - Is raw/processed data available for download?
  - What formats are available? (h5ad, 10X, etc.)
  - Are there access restrictions (dbGaP, controlled access)?
- LLM helps interpret ambiguous metadata descriptions
- Filters out inaccessible datasets

**Stage 3: Relevance Ranker**

- Takes research question + dataset metadata + paper abstract
- **Literature-informed ranking** using PaperQA2:
  - Queries scientific literature to understand the biological context of the research question
  - Retrieves relevant prior work studying similar questions
  - Uses this knowledge to assess whether a dataset's experimental design could address the question
- LLM scoring considers:
  - Dataset metadata match to query
  - Biological plausibility (does this tissue/cell type make sense for the question?)
  - Prior literature (have similar datasets been used to study this question before?)
  - Experimental design quality (sample size, conditions, perturbations)
- Scores relevance (0-100) with detailed reasoning explaining the biological rationale
- Returns ranked list with explanations citing relevant literature where applicable

### 4. Web Interface (Streamlit)

Simple, functional UI with:

- **Query Input**:
  - Data type selector (scRNA-seq, multiome, ATAC, etc.)
  - Optional tissue/organ filter (autocomplete with UBERON ontology terms)
  - Optional cell type filter (autocomplete with Cell Ontology terms)
  - Free-text research question
- **Source Selection**: Checkboxes for which databases to search
- **LLM Settings**: Dropdowns for local vs. cloud per step
- **Results View**: Sortable table with dataset info, accessibility status, relevance score, and ranking rationale
- **Export**: Download results as CSV/JSON

## Dependencies (pyproject.toml highlights)

```toml
[project]
dependencies = [
    "fastapi>=0.109.0",
    "uvicorn>=0.27.0",
    "streamlit>=1.30.0",
    "litellm>=1.30.0",
    "paper-qa>=2026.1.0",
    "GEOparse>=2.0.0",
    "cellxgene-census>=1.0.0",
    "hca>=0.1.0",
    "biopython>=1.83",
    "httpx>=0.26.0",
    "pydantic>=2.5.0",
    "pydantic-settings>=2.1.0",
    "python-dotenv>=1.0.0",
    "pronto>=2.5.0",           # Ontology parsing (Cell Ontology, UBERON)
]

[project.optional-dependencies]
local = ["ollama>=0.1.0"]
```

## Configuration (.env.example)

```
# LLM Providers (ollama, openai, anthropic)
SEARCH_LLM_PROVIDER=ollama
SEARCH_LLM_MODEL=llama3
SCREEN_LLM_PROVIDER=ollama
SCREEN_LLM_MODEL=llama3
RANK_LLM_PROVIDER=openai
RANK_LLM_MODEL=gpt-4o-mini

# API Keys (only needed if using cloud providers)
OPENAI_API_KEY=
ANTHROPIC_API_KEY=

# NCBI (required for PubMed/GEO)
NCBI_EMAIL=your@email.com
NCBI_API_KEY=

# Data sources to enable
ENABLE_GEO=true
ENABLE_CELLXGENE=true
ENABLE_SCP=true
ENABLE_HCA=true
ENABLE_ARRAYEXPRESS=true
```

## Cost Optimization Strategy

1. **Local models for bulk work**: Use Ollama (free) for initial screening of many datasets
2. **Cloud models for precision**: Use GPT-4o-mini or Claude Haiku (cheap) for final relevance ranking
3. **Caching**: Cache search results and LLM responses (Redis or SQLite)
4. **Batch processing**: Group LLM calls to reduce overhead
5. **PaperQA2**: Already optimized for cost-effective literature search

## Implementation Todos

- [x] Initialize Python project with pyproject.toml, dependencies, and folder structure
- [x] Implement LLM provider abstraction with LiteLLM (supports Ollama + cloud APIs)
- [x] Build data source connectors: GEO, CELLxGENE, Single Cell Portal, HCA, ArrayExpress, PubMed
- [x] Implement Cell Ontology and UBERON utilities for tissue/cell type term mapping and autocomplete
- [x] Implement search agent with tissue/cell type filtering, ontology mapping, and multi-source deduplication
- [x] Implement accessibility screener to check data availability and formats
- [x] Implement literature-informed relevance ranker using PaperQA2 for biological context and prior work
- [x] Create FastAPI backend with routes for query submission and results retrieval
- [x] Build Streamlit web interface for query input, settings, and results display
- [x] Add tests for source connectors and agent logic

## Recent Fixes (February 4, 2026)

### Search Issues Fixed

1. **HCA Source API** - Updated to use correct Azul API format:
   - Changed from POST to GET requests with proper query parameters
   - Updated catalog version to `dcp56` (latest)
   - Fixed size parameter (max 75 per API limit)
   - Added better text-based filtering for cell types

2. **CELLxGENE Source** - Fixed filter syntax:
   - Removed broken SOMA filter syntax
   - Simplified to fetch all datasets and filter by search terms
   - Added text-based matching for cell type and tissue

3. **GEO Source** - Improved search flexibility:
   - Changed from strict AND to more flexible OR within categories
   - Added automatic broader search fallback when no results found
   - Improved cell type/tissue term matching

4. **Search Agent** - Enhanced search term handling:
   - Added `_expand_search_term()` method to generate variations (singular/plural, hyphenated, etc.)
   - Improved keyword expansion for better text-based matching
   - Better error logging and reporting

5. **Streamlit UI** - Simplified user experience:
   - Removed mandatory ontology ID selection from cell type/tissue inputs
   - Users now just type natural language (e.g., "T cells", "lung")
   - Ontology mapping happens automatically behind the scenes

### Additional Fixes (February 4, 2026)

6. **Spatial Transcriptomics Filtering** - scRNA-seq searches now exclude spatial data:
   - Added `SPATIAL_ASSAY_KEYWORDS` list to CELLxGENE source (Visium, MERFISH, Slide-seq, etc.)
   - Added `SPATIAL_METHOD_KEYWORDS` list to HCA source
   - When searching for scRNA-seq, datasets with spatial assay types are filtered out
   - Prevents spatial transcriptomics results appearing in scRNA-seq searches

7. **LLM API Request Optimization** - Dramatically reduced LLM calls in Relevance Agent:
   - Changed from 1 LLM call per dataset to batched scoring (10 datasets per call)
   - 50 datasets now requires ~5 LLM calls instead of 50
   - Added `_score_datasets_batch()` method for efficient batch processing
   - Literature context query still uses 1 call (shared across all datasets)

## Test Results Summary

**Last Updated**: February 4, 2026  
**Test Environment**: Conda environment `genomics-miner`  
**Overall Status**: Tests passing (59 total: 34 source + 25 streamlit)

### Component Test Status

#### ✅ Completed and Tested

1. **Project Initialization** ✅
   - All dependencies configured correctly
   - Project structure verified

2. **LLM Provider Abstraction** ✅
   - **Tests**: 7/7 passing
   - Supports Ollama, OpenAI, and Anthropic
   - Sync and async interfaces working
   - Model name formatting correct

3. **Data Source Connectors** ✅
   - **Tests**: 18/18 passing (excluding network-dependent tests)
   - All 6 sources implemented: GEO, CELLxGENE, HCA, Single Cell Portal, ArrayExpress, PubMed
   - All sources implement `search()` and `check_accessibility()` methods
   - Interface compliance verified

4. **Search Agent** ✅
   - Core functionality verified
   - Query extraction working
   - Ontology mapping with graceful fallback
   - Source filtering and deduplication working

5. **Accessibility Agent** ✅
   - **Tests**: 19/19 passing
   - Filters inaccessible datasets correctly
   - Updates accessibility information
   - Handles errors gracefully
   - LLM interpretation for ambiguous metadata working
   - Parallel execution verified

6. **Relevance Ranker** ✅
   - **Tests**: 26/26 passing (24 unit tests + 2 integration tests)
   - Literature-informed ranking using PaperQA2 implemented
   - Queries scientific literature for biological context
   - Scores datasets on relevance (0-100) with detailed rationale
   - Extracts and includes PMID citations
   - Handles empty questions, exceptions, and edge cases gracefully
   - Batch processing for efficient scoring
   - Integration tests verify real PaperQA2 queries work

7. **FastAPI Backend** ✅
   - App initializes correctly
   - 7 API routes implemented:
     - `POST /api/v1/search` - Main search endpoint
     - `GET /api/v1/sources` - List data sources
     - `GET /api/v1/ontology/cell-types` - Search cell types
     - `GET /api/v1/ontology/cell-types/{term_id}` - Get cell type by ID
     - `GET /api/v1/ontology/tissues` - Search tissues
     - `GET /api/v1/ontology/tissues/{term_id}` - Get tissue by ID
     - `GET /api/v1/health` - Health check

8. **Streamlit Web Interface** ✅
   - **Tests**: 26/26 passing
   - Query input interface with data type selector, tissue/organ autocomplete (UBERON), cell type autocomplete (Cell Ontology), and research question input
   - Source selection checkboxes for database filtering
   - LLM settings configuration (provider selection per stage)
   - Results display with sortable table showing dataset info, accessibility status, relevance scores, and ranking rationale
   - Export functionality (CSV and JSON download)
   - Error handling for API errors, timeouts, and connection issues
   - Ontology term search with caching
   - Accessibility status formatting
   - Autocomplete input logic with selection reset

### Known Issues

1. **Ontology Parsing**: External OBO files have parsing issues (404 errors, syntax warnings). Code handles this gracefully with OLS API fallback.
2. **Network-Dependent Tests**: Some tests require network access for real API calls.

### Test Coverage

- **Unit Tests**: Comprehensive coverage for all implemented components
- **Integration Tests**: Available but require network access and API keys
- **Test Files**:
  - `tests/test_llm_provider.py` - LLM provider tests (7 tests)
  - `tests/test_ontology.py` - Ontology utility tests (6 tests)
  - `tests/test_sources.py` - Data source connector tests (18+ tests)
  - `tests/test_accessibility_agent.py` - Accessibility agent tests (19 tests)
  - `tests/test_relevance_agent.py` - Relevance agent tests (26 tests: 24 unit + 2 integration)
  - `tests/test_streamlit_app.py` - Streamlit web interface tests (26 tests)
  - `tests/test_basic.py` - Basic structure tests (2 tests)

### Next Steps

1. Fix ontology parsing issues (optional - code works with fallback)
2. End-to-end testing with real API calls
3. Performance optimization and caching for production use
4. User documentation and deployment guide
