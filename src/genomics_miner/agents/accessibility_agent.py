"""Accessibility screener agent for checking data availability."""

import asyncio
import re
from typing import Any

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources import (
    ArrayExpressSource,
    CELLxGENESource,
    GEOSource,
    HCASource,
    PubMedSource,
    SingleCellPortalSource,
)


class AccessibilityAgent:
    """Screens datasets for data availability and accessibility."""

    def __init__(self):
        """Initialize accessibility agent with configured LLM and source instances."""
        self.llm = LLMProvider(
            provider=settings.screen_llm_provider,
            model=settings.screen_llm_model,
        )
        # Create source instances for accessibility checking
        self._sources = {
            "geo": GEOSource() if settings.enable_geo else None,
            "cellxgene": CELLxGENESource() if settings.enable_cellxgene else None,
            "hca": HCASource() if settings.enable_hca else None,
            "scp": SingleCellPortalSource() if settings.enable_scp else None,
            "arrayexpress": ArrayExpressSource() if settings.enable_arrayexpress else None,
            "pubmed": PubMedSource(),  # Always available for PubMed-sourced datasets
        }

    async def screen(self, datasets: list[DatasetMetadata]) -> list[DatasetMetadata]:
        """
        Screen datasets for accessibility.

        For each dataset:
        1. Calls the appropriate source's check_accessibility method
        2. Uses LLM to interpret ambiguous metadata if needed
        3. Updates the dataset's accessibility field
        4. Filters out inaccessible datasets

        Args:
            datasets: List of datasets to screen

        Returns:
            List of accessible datasets with updated accessibility information
        """
        if not datasets:
            return []

        # Check accessibility for all datasets in parallel
        tasks = [self._check_dataset_accessibility(dataset) for dataset in datasets]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        accessible_datasets = []
        for dataset, result in zip(datasets, results):
            if isinstance(result, Exception):
                # If checking failed, mark as inaccessible
                dataset.accessibility = AccessibilityInfo(
                    is_available=False,
                    formats=[],
                    requires_auth=False,
                    notes=f"Error checking accessibility: {str(result)}",
                )
                continue

            if result is None:
                # Source not available or dataset source unknown
                dataset.accessibility = AccessibilityInfo(
                    is_available=False,
                    formats=[],
                    requires_auth=False,
                    notes="Source not available or unknown source",
                )
                continue

            accessibility_info = result

            # Use LLM to interpret ambiguous metadata if needed
            if self._needs_llm_interpretation(accessibility_info, dataset):
                accessibility_info = await self._interpret_with_llm(
                    accessibility_info, dataset
                )

            dataset.accessibility = accessibility_info

            # Only include accessible datasets
            if accessibility_info.is_available:
                accessible_datasets.append(dataset)

        return accessible_datasets

    async def _check_dataset_accessibility(
        self, dataset: DatasetMetadata
    ) -> AccessibilityInfo | None:
        """
        Check accessibility for a single dataset using its source.

        For PubMed-sourced datasets, detects the actual source from the dataset_id
        (e.g., GSE -> GEO, E-MTAB -> ArrayExpress) and routes to the appropriate source.

        Args:
            dataset: Dataset to check

        Returns:
            AccessibilityInfo or None if source not available
        """
        source_name = dataset.source.lower()

        # Special handling for PubMed-sourced datasets
        # They may reference GEO, SRA, or ArrayExpress datasets
        if source_name == "pubmed":
            actual_source = self._detect_actual_source(dataset.dataset_id)
            if actual_source:
                source_name = actual_source
            else:
                # Fall back to PubMed source if we can't detect
                source = self._sources.get("pubmed")
                if source:
                    try:
                        return await source.check_accessibility(dataset.dataset_id)
                    except Exception as e:
                        return AccessibilityInfo(
                            is_available=False,
                            formats=[],
                            requires_auth=False,
                            notes=f"Error checking accessibility: {str(e)}",
                        )
                return None

        # Map source names to source instances
        source = self._sources.get(source_name)
        if source is None:
            return None

        try:
            accessibility_info = await source.check_accessibility(dataset.dataset_id)
            return accessibility_info
        except Exception as e:
            # Return inaccessible info on error
            return AccessibilityInfo(
                is_available=False,
                formats=[],
                requires_auth=False,
                notes=f"Error checking accessibility: {str(e)}",
            )

    def _detect_actual_source(self, dataset_id: str) -> str | None:
        """
        Detect the actual data source from a dataset ID.

        Args:
            dataset_id: Dataset identifier

        Returns:
            Source name (geo, arrayexpress, etc.) or None if unknown
        """
        # GEO accessions: GSE, GDS, GSM, GPL
        if re.match(r"^(GSE|GDS|GSM|GPL)\d+$", dataset_id, re.IGNORECASE):
            return "geo"

        # ArrayExpress accessions: E-MTAB-, E-GEOD-, E-MEXP-
        if re.match(r"^E-(MTAB|GEOD|MEXP)-\d+$", dataset_id, re.IGNORECASE):
            return "arrayexpress"

        # SRA accessions: SRP, SRR, SRS, SRX
        # Note: SRA doesn't have a dedicated source connector yet
        if re.match(r"^SR[PXRXS]\d+$", dataset_id, re.IGNORECASE):
            return None  # SRA not yet implemented

        return None

    def _needs_llm_interpretation(
        self, accessibility_info: AccessibilityInfo, dataset: DatasetMetadata
    ) -> bool:
        """
        Determine if LLM interpretation is needed for ambiguous accessibility info.

        Args:
            accessibility_info: Current accessibility information
            dataset: Dataset metadata

        Returns:
            True if LLM interpretation would be helpful
        """
        # Use LLM if:
        # 1. Availability is unclear (e.g., notes mention restrictions but is_available=True)
        # 2. No formats listed but dataset seems available
        # 3. Notes contain ambiguous language about access restrictions
        if not accessibility_info.is_available:
            return False

        ambiguous_keywords = [
            "may require",
            "possibly",
            "might",
            "contact",
            "request",
            "restricted",
            "controlled",
            "dbgap",
            "embargo",
        ]

        notes_lower = accessibility_info.notes.lower()
        has_ambiguous_notes = any(
            keyword in notes_lower for keyword in ambiguous_keywords
        )

        # If formats are missing but dataset claims to be available, might need interpretation
        missing_formats = (
            not accessibility_info.formats
            and accessibility_info.is_available
            and not has_ambiguous_notes
        )

        return has_ambiguous_notes or missing_formats

    async def _interpret_with_llm(
        self, accessibility_info: AccessibilityInfo, dataset: DatasetMetadata
    ) -> AccessibilityInfo:
        """
        Use LLM to interpret ambiguous accessibility metadata.

        Args:
            accessibility_info: Current accessibility information
            dataset: Dataset metadata

        Returns:
            Updated accessibility information with LLM interpretation
        """
        prompt = f"""You are analyzing accessibility information for a genomics dataset.

Dataset Information:
- ID: {dataset.dataset_id}
- Source: {dataset.source}
- Title: {dataset.title}
- Description: {dataset.description[:500] if dataset.description else "N/A"}
- URL: {dataset.url}

Current Accessibility Information:
- Available: {accessibility_info.is_available}
- Formats: {', '.join(accessibility_info.formats) if accessibility_info.formats else 'None listed'}
- Requires Auth: {accessibility_info.requires_auth}
- Notes: {accessibility_info.notes}

Please analyze this information and determine:
1. Is the dataset actually available for download? (true/false)
2. What data formats are likely available? (comma-separated list, e.g., "h5ad,10x,csv")
3. Does it require authentication or have access restrictions? (true/false)
4. Any additional notes about accessibility

Respond in JSON format:
{{
    "is_available": true/false,
    "formats": ["format1", "format2"],
    "requires_auth": true/false,
    "notes": "your interpretation"
}}"""

        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert in genomics data repositories and accessibility. Analyze dataset accessibility information and provide clear, accurate assessments.",
                },
                {"role": "user", "content": prompt},
            ]

            response = await self.llm.acomplete(messages, temperature=0.1)

            # Try to parse JSON from response
            import json

            # Extract JSON from response (might be wrapped in markdown code blocks)
            # Try to find JSON object (handle nested braces)
            json_start = response.find("{")
            if json_start != -1:
                # Find matching closing brace
                brace_count = 0
                json_end = json_start
                for i, char in enumerate(response[json_start:], start=json_start):
                    if char == "{":
                        brace_count += 1
                    elif char == "}":
                        brace_count -= 1
                        if brace_count == 0:
                            json_end = i + 1
                            break
                
                if json_end > json_start:
                    json_str = response[json_start:json_end]
                    try:
                        parsed = json.loads(json_str)
                        return AccessibilityInfo(
                            is_available=parsed.get("is_available", accessibility_info.is_available),
                            formats=parsed.get("formats", accessibility_info.formats),
                            requires_auth=parsed.get("requires_auth", accessibility_info.requires_auth),
                            notes=parsed.get("notes", accessibility_info.notes),
                        )
                    except json.JSONDecodeError:
                        pass  # Fall through to error handling
            
            # If JSON parsing fails, return original with updated notes
            return AccessibilityInfo(
                is_available=accessibility_info.is_available,
                formats=accessibility_info.formats,
                requires_auth=accessibility_info.requires_auth,
                notes=f"{accessibility_info.notes} (LLM interpretation: {response[:200]})",
            )

        except Exception as e:
            # If LLM interpretation fails, return original info
            return AccessibilityInfo(
                is_available=accessibility_info.is_available,
                formats=accessibility_info.formats,
                requires_auth=accessibility_info.requires_auth,
                notes=f"{accessibility_info.notes} (LLM interpretation failed: {str(e)})",
            )
