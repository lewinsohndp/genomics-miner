"""Cell Ontology (CL) utilities for cell type term lookup."""

import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import pronto

logger = logging.getLogger(__name__)

# Cell Ontology OBO file URL
CL_OBO_URL = "https://raw.githubusercontent.com/obophenotype/cell-ontology/master/cl.obo"


class CellOntology:
    """Cell Ontology term lookup and autocomplete."""

    def __init__(self, obo_url: Optional[str] = None):
        """
        Initialize Cell Ontology.

        Args:
            obo_url: Optional URL or path to Cell Ontology OBO file.
                     Defaults to official Cell Ontology URL.
        """
        self.obo_url = obo_url or CL_OBO_URL
        self._ontology: Optional[pronto.Ontology] = None
        self._load_error: Optional[str] = None
        try:
            self._load_ontology()
        except Exception as e:
            logger.warning(f"Failed to load Cell Ontology during init: {e}. Will attempt lazy loading.")
            self._load_error = str(e)

    def _load_ontology(self) -> None:
        """Load the Cell Ontology from OBO file."""
        try:
            logger.info(f"Loading Cell Ontology from {self.obo_url}")
            
            # If it's a URL, download and preprocess to fix syntax errors
            if self.obo_url.startswith(("http://", "https://")):
                self._ontology = self._load_from_url(self.obo_url)
            else:
                # Local file path - use import_depth=0 to avoid loading external imports
                try:
                    self._ontology = pronto.Ontology(self.obo_url, import_depth=0)
                except Exception as e:
                    logger.warning(f"Error loading local ontology with import_depth=0: {e}")
                    # Fallback: try with default settings
                    self._ontology = pronto.Ontology(self.obo_url)
            
            logger.info(f"Loaded {len(self._ontology)} terms from Cell Ontology")
        except Exception as e:
            logger.error(f"Failed to load Cell Ontology: {e}")
            raise RuntimeError(f"Could not load Cell Ontology: {e}") from e

    def _load_from_url(self, url: str) -> pronto.Ontology:
        """
        Download OBO file from URL and preprocess to fix syntax errors.
        
        Fixes malformed xref entries with unescaped colons in URLs.
        """
        logger.info(f"Downloading Cell Ontology from {url}")
        response = httpx.get(url, timeout=60.0)
        response.raise_for_status()
        
        content = response.text
        
        # Fix malformed xref entries: replace \: with %3A in xref URLs
        # Pattern: xref: http://...\:... should become xref: http://...%3A...
        content = re.sub(
            r'(xref:\s+http[^\s]*?)\\(:)',
            r'\1%3A',
            content
        )
        
        # Remove import statements that reference external ontologies (like BFO)
        # These cause errors when the external ontology isn't available
        content = re.sub(r'^import:\s+.*$', '', content, flags=re.MULTILINE)
        
        # Write to temporary file and load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Try loading with import_depth=0 to avoid loading external imports (like BFO)
            ontology = pronto.Ontology(temp_path, import_depth=0)
            return ontology
        except Exception as e:
            logger.warning(f"Error loading ontology with import_depth=0: {e}")
            # Fallback: try with default import_depth but catch KeyError for missing terms
            try:
                ontology = pronto.Ontology(temp_path)
                return ontology
            except KeyError as ke:
                # Missing external term reference - try import_depth=0 again with timeout
                logger.warning(f"Missing external term reference: {ke}. Retrying with import_depth=0 and timeout.")
                ontology = pronto.Ontology(temp_path, import_depth=0, timeout=10)
                return ontology
        finally:
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

    def search_terms(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search for cell type terms matching query.

        Searches term names, synonyms, and definitions for matches.

        Args:
            query: Search query (case-insensitive)
            limit: Maximum number of results

        Returns:
            List of term dicts with id, name, and definition
        """
        # Try to load ontology if not already loaded
        if not self._ontology and not self._load_error:
            try:
                self._load_ontology()
            except Exception:
                pass
        
        if not self._ontology:
            return []

        query_lower = query.lower()
        results = []

        for term in self._ontology:
            if len(results) >= limit:
                break

            try:
                # Check name
                name_match = query_lower in term.name.lower() if term.name else False

                # Check synonyms
                synonym_match = any(
                    query_lower in syn.desc.lower() for syn in term.synonyms
                ) if term.synonyms else False

                # Check definition
                def_match = (
                    query_lower in term.definition.lower()
                    if term.definition
                    else False
                )

                if name_match or synonym_match or def_match:
                    term_dict = {
                        "id": term.id,
                        "name": term.name or "",
                        "definition": term.definition or "",
                    }
                    results.append(term_dict)
            except (KeyError, AttributeError) as e:
                # Skip terms with missing references
                logger.debug(f"Skipping term {term.id} due to missing reference: {e}")
                continue

        # Sort by relevance (exact name matches first, then by name length)
        results.sort(
            key=lambda x: (
                0 if query_lower in x["name"].lower() else 1,
                len(x["name"]),
            )
        )

        return results[:limit]

    def get_term(self, term_id: str) -> dict | None:
        """
        Get term by ID.

        Args:
            term_id: Cell Ontology term ID (e.g., "CL:0000236" or "CL:0000236")

        Returns:
            Term dict with id, name, and definition, or None if not found
        """
        if not self._ontology:
            return None

        # Normalize term ID (handle with or without CL: prefix)
        if not term_id.startswith("CL:"):
            term_id = f"CL:{term_id}"

        try:
            term = self._ontology[term_id]
            return {
                "id": term.id,
                "name": term.name or "",
                "definition": term.definition or "",
            }
        except KeyError:
            return None
