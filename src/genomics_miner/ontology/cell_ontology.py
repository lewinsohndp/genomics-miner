"""Cell Ontology (CL) utilities for cell type term lookup."""


class CellOntology:
    """Cell Ontology term lookup and autocomplete."""

    def __init__(self):
        """Initialize Cell Ontology."""
        # TODO: Load Cell Ontology using pronto
        pass

    def search_terms(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search for cell type terms matching query.

        Args:
            query: Search query
            limit: Maximum number of results

        Returns:
            List of term dicts with id, name, and definition
        """
        # TODO: Implement ontology search
        return []

    def get_term(self, term_id: str) -> dict | None:
        """
        Get term by ID.

        Args:
            term_id: Cell Ontology term ID (e.g., "CL:0000236")

        Returns:
            Term dict or None if not found
        """
        # TODO: Implement term lookup
        return None
