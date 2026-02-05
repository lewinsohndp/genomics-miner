# Contributing to Genomics Dataset Miner

Genomics Dataset Miner is an LLM-powered tool for discovering and ranking single-cell genomics datasets from public repositories. Extensions (new data sources, agents, UI tweaks) are welcome. For architecture and context, see [plan.md](plan.md) and [README.md](README.md).

## Development environment

Work (and have AI work) **inside the project's conda env**. After cloning:

```bash
conda env create -f environment.yml
conda activate genomics-miner
pip install -e ".[dev]"
```

All commands (pytest, black, ruff, streamlit, etc.) should be run with this env activated so the project stays isolated and reproducible.

## How to contribute

1. Branch from `main` (or the default branch).
2. Make your changes.
3. Run tests and lint locally (with the `genomics-miner` conda env active).
4. Open a pull request.

## Code standards

We use:

- **Black** for formatting
- **Ruff** for linting
- **mypy** for type checking (optional but encouraged)

Configuration is in [pyproject.toml](pyproject.toml). Before pushing, run:

```bash
black src/ app/ tests/
ruff check src/ app/ tests/
```

(with the `genomics-miner` conda env active).

## Tests

- Run the full suite: `pytest`
- Skip integration (network-dependent) tests: `pytest -m "not integration"`
- With coverage: `pytest --cov=genomics_miner --cov-report=html`

New code should include or update tests as appropriate.

## Using AI assistants

When using Cursor or other AI tools, work within the `genomics-miner` conda env and follow this CONTRIBUTING guide and the project rules in `.cursor/rules/`. Ensure tests pass and lint is clean before submitting a PR.

## Scope

This repo focuses on LLM-powered discovery and ranking of single-cell genomics datasets. New data sources, agents, and UI improvements are welcome; keep [plan.md](plan.md) and [README.md](README.md) in mind for architecture and existing patterns.
