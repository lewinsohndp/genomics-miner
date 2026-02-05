"""UBERON ontology utilities for tissue/organ term lookup."""

import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import pronto

logger = logging.getLogger(__name__)

# UBERON OBO file URL
UBERON_OBO_URL = "https://raw.githubusercontent.com/obophenotype/uberon/master/uberon.obo"


class Uberon:
    """UBERON tissue/organ term lookup and autocomplete."""

    def __init__(self, obo_url: Optional[str] = None):
        """
        Initialize UBERON ontology.

        Args:
            obo_url: Optional URL or path to UBERON OBO file.
                     Defaults to official UBERON URL.
        """
        self.obo_url = obo_url or UBERON_OBO_URL
        self._ontology: Optional[pronto.Ontology] = None
        self._load_error: Optional[str] = None
        try:
            self._load_ontology()
        except Exception as e:
            logger.warning(f"Failed to load UBERON ontology during init: {e}. Will attempt lazy loading.")
            self._load_error = str(e)

    def _load_ontology(self) -> None:
        """Load the UBERON ontology from OBO file."""
        try:
            logger.info(f"Loading UBERON ontology from {self.obo_url}")
            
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
            
            logger.info(f"Loaded {len(self._ontology)} terms from UBERON")
        except Exception as e:
            logger.error(f"Failed to load UBERON ontology: {e}")
            raise RuntimeError(f"Could not load UBERON ontology: {e}") from e

    def _load_from_url(self, url: str) -> pronto.Ontology:
        """
        Download OBO file from URL and preprocess to fix syntax errors.
        
        Fixes malformed xref entries with unescaped colons and backslash-escaped characters in URLs.
        """
        logger.info(f"Downloading UBERON ontology from {url}")
        response = httpx.get(url, timeout=60.0)
        response.raise_for_status()
        
        content = response.text
        lines = content.split('\n')
        processed_lines = []
        skip_until_stanza = False
        
        # Process line by line to fix malformed xref URLs and remove COB term references
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Check if we're starting a new stanza
            if line.startswith('[Term]') or line.startswith('[Typedef]') or line.startswith('[Instance]'):
                skip_until_stanza = False
                
                # Check if this is a COB term definition by looking ahead
                for j in range(i + 1, min(i + 10, len(lines))):
                    next_line = lines[j].strip()
                    if not next_line:
                        continue
                    if next_line.startswith('id: COB:'):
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
            
            # If we're skipping a COB term, skip this line
            if skip_until_stanza:
                i += 1
                continue
            
            # Process non-COB term lines
            processed_line = line
            
            # Remove ALL lines that reference COB terms (they cause KeyError)
            # COB terms are referenced but not defined in the file
            if 'COB:' in processed_line:
                i += 1
                continue  # Skip this line
            
            # Fix malformed xref entries with backslash-escaped characters
            if processed_line.startswith('xref:'):
                # Remove backslash escapes before commas, colons, and other punctuation in URLs
                # Pattern: xref: http://...\,... should become xref: http://...,...
                # This fixes the syntax error at line 413178: xref: http://...\,%20...
                # Replace \ followed by any non-word, non-space character with just that character
                processed_line = re.sub(r'\\([^\w\s])', r'\1', processed_line)
            
            processed_lines.append(processed_line)
            i += 1
        
        content = '\n'.join(processed_lines)
        
        # Remove import statements that reference external ontologies
        # These cause errors when the external ontology isn't available
        content = re.sub(r'^import:\s+.*$', '', content, flags=re.MULTILINE)
        
        # Write to temporary file and load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Try loading with import_depth=0 to avoid loading external imports
            ontology = pronto.Ontology(temp_path, import_depth=0)
            return ontology
        except Exception as e:
            logger.warning(f"Error loading ontology with import_depth=0: {e}")
            # Fallback: try with default import_depth but catch KeyError for missing terms
            try:
                ontology = pronto.Ontology(temp_path)
                return ontology
            except (KeyError, ValueError) as ke:
                # Missing external term reference or parsing error
                logger.warning(f"Error loading ontology: {ke}. Attempting to remove COB references.")
                # Remove COB term references and problematic lines
                lines_fixed = []
                
                i = 0
                while i < len(processed_lines):
                    line = processed_lines[i]
                    
                    # Check for COB term stanzas
                    if line.startswith('[Term]') or line.startswith('[Typedef]') or line.startswith('[Instance]'):
                        # Look ahead to check if this is a COB term
                        is_cob_term = False
                        for j in range(i + 1, min(i + 10, len(processed_lines))):
                            next_line = processed_lines[j].strip()
                            if not next_line:
                                continue
                            if next_line.startswith('id: COB:'):
                                is_cob_term = True
                                break
                            elif next_line.startswith('id:'):
                                break
                        
                        if is_cob_term:
                            # Skip until next stanza
                            i += 1
                            while i < len(processed_lines) and not (processed_lines[i].startswith('[Term]') or processed_lines[i].startswith('[Typedef]') or processed_lines[i].startswith('[Instance]')):
                                i += 1
                            continue
                    
                    # Remove ALL lines that reference COB terms
                    if 'COB:' in line:
                        i += 1
                        continue
                    
                    # Skip problematic xref lines if needed
                    if line.startswith('xref:'):
                        try:
                            if re.match(r'xref:\s+[^\s]+', line):
                                lines_fixed.append(line)
                        except Exception:
                            logger.debug(f"Skipping problematic xref line: {line[:100]}")
                    else:
                        lines_fixed.append(line)
                    
                    i += 1
                
                content_fixed = '\n'.join(lines_fixed)
                with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f2:
                    f2.write(content_fixed)
                    temp_path2 = f2.name
                try:
                    ontology = pronto.Ontology(temp_path2, import_depth=0)
                    Path(temp_path2).unlink(missing_ok=True)
                    return ontology
                except Exception:
                    Path(temp_path2).unlink(missing_ok=True)
                    raise
        finally:
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

    def search_terms(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search for tissue/organ terms matching query.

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

        # Iterate over terms - terms() is a method that returns an iterable
        for term in self._ontology.terms():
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
                    # Only include UBERON terms (filter out imported terms from other ontologies)
                    if term.id.startswith("UBERON:"):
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
            term_id: UBERON term ID (e.g., "UBERON:0002048" or "0002048")

        Returns:
            Term dict with id, name, and definition, or None if not found
        """
        if not self._ontology:
            return None

        # Normalize term ID (handle with or without UBERON: prefix)
        if not term_id.startswith("UBERON:"):
            term_id = f"UBERON:{term_id}"

        try:
            term = self._ontology[term_id]
            return {
                "id": term.id,
                "name": term.name or "",
                "definition": term.definition or "",
            }
        except KeyError:
            return None
