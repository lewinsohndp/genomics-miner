"""Cell Ontology (CL) utilities for cell type term lookup."""

import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import pronto

logger = logging.getLogger(__name__)

# Cell Ontology OBO file URLs
# cl-base.obo is simpler and lacks complex logical axioms that cause parsing issues
CL_BASE_OBO_URL = "https://raw.githubusercontent.com/obophenotype/cell-ontology/master/cl-base.obo"
CL_OBO_URL = "https://raw.githubusercontent.com/obophenotype/cell-ontology/master/cl.obo"

# OLS (Ontology Lookup Service) API for fallback
OLS_API_BASE = "https://www.ebi.ac.uk/ols4/api"


class CellOntology:
    """Cell Ontology term lookup and autocomplete."""

    def __init__(self, obo_url: Optional[str] = None):
        """
        Initialize Cell Ontology.

        Args:
            obo_url: Optional URL or path to Cell Ontology OBO file.
                     Defaults to base Cell Ontology URL (simpler, more compatible).
        """
        self.obo_url = obo_url or CL_BASE_OBO_URL
        self._ontology: Optional[pronto.Ontology] = None
        self._load_error: Optional[str] = None
        self._use_ols_fallback = False
        try:
            self._load_ontology()
        except Exception as e:
            logger.warning(f"Failed to load Cell Ontology during init: {e}. Will use OLS API fallback.")
            self._load_error = str(e)
            self._use_ols_fallback = True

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

    def _preprocess_obo_content(self, content: str) -> str:
        """
        Preprocess OBO content to remove problematic constructs.
        
        Removes:
        - intersection_of lines (cause cardinality validation errors)
        - union_of lines (same issue)
        - BFO term references (external ontology not available)
        - import statements
        - Malformed xref entries
        """
        lines = content.split('\n')
        processed_lines = []
        skip_until_stanza = False
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Check if we're starting a new stanza
            if line.startswith('[Term]') or line.startswith('[Typedef]') or line.startswith('[Instance]'):
                skip_until_stanza = False
                
                # Check if this is a BFO term definition by looking ahead
                for j in range(i + 1, min(i + 10, len(lines))):
                    next_line = lines[j].strip()
                    if not next_line:
                        continue
                    if next_line.startswith('id: BFO:'):
                        skip_until_stanza = True
                        break
                    elif next_line.startswith('id:'):
                        break
                
                if skip_until_stanza:
                    # Skip this stanza entirely
                    i += 1
                    while i < len(lines) and not (lines[i].startswith('[Term]') or lines[i].startswith('[Typedef]') or lines[i].startswith('[Instance]')):
                        i += 1
                    continue
                
                processed_lines.append(line)
                i += 1
                continue
            
            # If we're skipping a BFO term, skip this line
            if skip_until_stanza:
                i += 1
                continue
            
            # Skip ALL intersection_of and union_of lines - they cause cardinality validation errors
            # We don't need them for simple term lookup and search
            if line.startswith('intersection_of:') or line.startswith('union_of:'):
                i += 1
                continue
            
            # Skip lines that reference BFO terms
            if 'BFO:' in line:
                i += 1
                continue
            
            # Skip import statements
            if line.startswith('import:'):
                i += 1
                continue
            
            # Fix malformed xref entries: replace \: with %3A in xref URLs
            if line.startswith('xref:'):
                line = re.sub(r'\\([^\w\s])', r'\1', line)
            
            processed_lines.append(line)
            i += 1
        
        return '\n'.join(processed_lines)

    def _load_from_url(self, url: str) -> pronto.Ontology:
        """
        Download OBO file from URL and preprocess to fix syntax errors.
        """
        logger.info(f"Downloading Cell Ontology from {url}")
        response = httpx.get(url, timeout=120.0)
        response.raise_for_status()
        
        content = response.text
        content = self._preprocess_obo_content(content)
        
        # Write to temporary file and load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Load with import_depth=0 to avoid loading external imports
            ontology = pronto.Ontology(temp_path, import_depth=0)
            return ontology
        finally:
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

    def _search_via_ols(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search for terms using the OLS (Ontology Lookup Service) API.
        
        This is a fallback when local ontology parsing fails.
        """
        try:
            url = f"{OLS_API_BASE}/search"
            params = {
                "q": query,
                "ontology": "cl",
                "rows": limit,
                "local": "true",
            }
            response = httpx.get(url, params=params, timeout=30.0)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            for doc in data.get("response", {}).get("docs", []):
                obo_id = doc.get("obo_id", "")
                if obo_id.startswith("CL:"):
                    results.append({
                        "id": obo_id,
                        "name": doc.get("label", ""),
                        "definition": doc.get("description", [""])[0] if doc.get("description") else "",
                    })
            
            return results[:limit]
        except Exception as e:
            logger.warning(f"OLS API search failed: {e}")
            return []

    def _get_term_via_ols(self, term_id: str) -> dict | None:
        """
        Get a term by ID using the OLS API.
        
        This is a fallback when local ontology parsing fails.
        """
        try:
            # Normalize term ID
            if not term_id.startswith("CL:"):
                term_id = f"CL:{term_id}"
            
            # OLS uses double-encoded IRIs
            iri = f"http://purl.obolibrary.org/obo/{term_id.replace(':', '_')}"
            encoded_iri = httpx.URL(iri).raw_path.decode()
            
            url = f"{OLS_API_BASE}/ontologies/cl/terms"
            params = {"iri": iri}
            response = httpx.get(url, params=params, timeout=30.0)
            response.raise_for_status()
            
            data = response.json()
            terms = data.get("_embedded", {}).get("terms", [])
            
            if terms:
                term = terms[0]
                return {
                    "id": term.get("obo_id", term_id),
                    "name": term.get("label", ""),
                    "definition": term.get("description", [""])[0] if term.get("description") else "",
                }
            return None
        except Exception as e:
            logger.warning(f"OLS API term lookup failed for {term_id}: {e}")
            return None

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
        # Try to load ontology if not already loaded and we haven't failed before
        if not self._ontology and not self._use_ols_fallback:
            try:
                self._load_ontology()
            except Exception:
                self._use_ols_fallback = True
        
        # Use OLS API if local ontology isn't available
        if self._use_ols_fallback or not self._ontology:
            return self._search_via_ols(query, limit)

        query_lower = query.lower()
        results = []

        # Iterate over terms - terms() is a method that returns an iterable
        for term in self._ontology.terms():
            if len(results) >= limit:
                break

            try:
                # Only include CL terms (filter out imported terms)
                if not term.id.startswith("CL:"):
                    continue
                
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
                logger.debug(f"Skipping term {term.id if hasattr(term, 'id') else 'unknown'} due to missing reference: {e}")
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
            term_id: Cell Ontology term ID (e.g., "CL:0000236" or "0000236")

        Returns:
            Term dict with id, name, and definition, or None if not found
        """
        # Try to load ontology if not already loaded and we haven't failed before
        if not self._ontology and not self._use_ols_fallback:
            try:
                self._load_ontology()
            except Exception:
                self._use_ols_fallback = True
        
        # Use OLS API if local ontology isn't available
        if self._use_ols_fallback or not self._ontology:
            return self._get_term_via_ols(term_id)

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
