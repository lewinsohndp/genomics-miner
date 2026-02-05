# Genomics Dataset Miner

LLM-powered discovery and ranking of single-cell genomics datasets from multiple public repositories.

## Overview

Genomics Dataset Miner uses a three-stage LLM agent pipeline to help researchers discover relevant genomics datasets:

1. **Search Agent**: Queries multiple data sources (GEO, CELLxGENE, HCA, Single Cell Portal, ArrayExpress) with tissue/cell type filtering
2. **Accessibility Screener**: Filters datasets based on data availability and format compatibility
3. **Relevance Ranker**: Ranks datasets using literature-informed analysis with PaperQA2

## Features

- 🔍 Multi-source dataset search across major genomics repositories
- 🧠 LLM-powered query interpretation with ontology mapping (Cell Ontology, UBERON)
- 📊 Literature-informed relevance ranking using PaperQA2
- 🏠 Support for local models (Ollama) or cloud APIs (OpenAI, Anthropic)
- 🌐 Web interface built with Streamlit
- ⚡ FastAPI backend for programmatic access

## Installation

Use and development of this project should happen **inside the `genomics-miner` conda environment** so your system and other environments stay isolated. All commands below (running the app, tests, lint) assume this env is activated.

### Prerequisites

- [Conda](https://docs.conda.io/en/latest/miniconda.html) or Miniconda
- (Optional) [Ollama](https://ollama.ai/) installed for local LLM inference

### Setup

1. Clone the repository and enter the project directory:
```bash
git clone https://github.com/lewinsohndp/genomics-miner.git
cd genomics-miner
```

2. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate genomics-miner
```

3. Install the package (editable) with pip:
```bash
pip install -e ".[local]"
```

For development (tests, lint, type-checking):
```bash
pip install -e ".[dev]"
```

4. Configure environment variables:
```bash
cp .env.example .env
```

Edit `.env` and configure:
- LLM providers (ollama, openai, anthropic)
- API keys (if using cloud providers)
- NCBI email and API key (required for PubMed/GEO access)
- Data source toggles

### Configuration

The `.env` file controls which LLM providers to use for each stage:

```bash
# Use local models for search and screening, cloud for ranking
SEARCH_LLM_PROVIDER=ollama
SEARCH_LLM_MODEL=llama3
SCREEN_LLM_PROVIDER=ollama
SCREEN_LLM_MODEL=llama3
RANK_LLM_PROVIDER=openai
RANK_LLM_MODEL=gpt-4o-mini

# Cloud API keys (only needed if using cloud providers)
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here

# NCBI credentials (required for PubMed/GEO)
NCBI_EMAIL=your@email.com
NCBI_API_KEY=your_ncbi_key
```

## Usage

### Web Interface (Streamlit)

Start the Streamlit web app:
```bash
streamlit run app/streamlit_app.py
```

Open your browser to `http://localhost:8501` and:
1. Select data type (scRNA-seq, ATAC-seq, etc.)
2. Optionally filter by tissue/organ and cell type
3. Enter your research question
4. Select which data sources to search
5. View ranked results with relevance scores and rationale

### API Server (FastAPI)

Start the FastAPI server:
```bash
genomics-miner-api
```

Or run directly:
```bash
python -m genomics_miner.main
```

The API will be available at `http://localhost:8000`. View API documentation at `http://localhost:8000/docs`.

#### Example API Usage

```python
import httpx

query = {
    "data_type": "scRNA-seq",
    "tissue": "lung",
    "cell_type": "macrophages",
    "research_question": "What drives macrophage polarization in lung inflammation?",
    "sources": ["geo", "cellxgene", "hca"]
}

response = httpx.post("http://localhost:8000/api/v1/search", json=query)
results = response.json()

for result in results:
    print(f"Dataset: {result['dataset']['title']}")
    print(f"Score: {result['relevance_score']}")
    print(f"Rationale: {result['ranking_rationale']}\n")
```

## Project Structure

```
genomics-miner/
├── pyproject.toml              # Project configuration and dependencies
├── README.md
├── .env.example                # Example environment configuration
├── src/genomics_miner/
│   ├── config.py               # Settings and configuration
│   ├── main.py                 # FastAPI application
│   ├── sources/                # Data source connectors
│   │   ├── base.py             # Abstract base class
│   │   ├── geo.py              # GEO connector
│   │   ├── cellxgene.py        # CELLxGENE Census connector
│   │   ├── single_cell_portal.py
│   │   ├── hca.py              # Human Cell Atlas connector
│   │   └── arrayexpress.py
│   ├── agents/                 # LLM agents
│   │   ├── llm_provider.py     # LiteLLM wrapper
│   │   ├── search_agent.py     # Multi-source search orchestrator
│   │   ├── accessibility_agent.py  # Data availability screener
│   │   └── relevance_agent.py      # Literature-informed ranker
│   ├── ontology/               # Placeholder (ontology utilities removed)
│   ├── models/                 # Pydantic schemas
│   │   ├── query.py            # Input query models
│   │   ├── dataset.py          # Dataset metadata
│   │   └── result.py           # Ranked results
│   └── api/                    # FastAPI routes
│       └── routes.py
├── app/
│   └── streamlit_app.py        # Streamlit web interface
└── tests/
```

## Development

### Running Tests

```bash
pytest
```

With coverage:
```bash
pytest --cov=genomics_miner --cov-report=html
```

### Code Formatting

Format code with Black:
```bash
black src/ app/ tests/
```

Lint with Ruff:
```bash
ruff check src/ app/ tests/
```

Type check with mypy:
```bash
mypy src/
```

## Cost Optimization

The architecture supports flexible LLM provider selection per stage:

- **Local models (Ollama)**: Free, good for bulk screening
- **Cloud models (OpenAI/Anthropic)**: Cheap models like GPT-4o-mini or Claude Haiku for precision ranking
- **Hybrid approach**: Use local for search/screening, cloud for final ranking

## Data Sources

Currently supported:
- ✅ GEO (Gene Expression Omnibus)
- ✅ CELLxGENE Census
- ✅ Single Cell Portal
- ✅ Human Cell Atlas
- ✅ ArrayExpress
- ✅ PubMed (via PaperQA2)

## License

MIT License - see LICENSE file for details

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, code standards, and how to use AI assistants when contributing. Please open an issue or submit a pull request.

## Acknowledgments

- [PaperQA2](https://github.com/Future-House/paper-qa) by FutureHouse for literature search
- [LiteLLM](https://github.com/BerriAI/litellm) for unified LLM interface
- [CELLxGENE](https://chanzuckerberg.github.io/cellxgene-census/) for Census API
- [GEOparse](https://github.com/guma44/GEOparse) for GEO data access
- [Human Cell Atlas](https://data.humancellatlas.org/) for HCA Data Portal API