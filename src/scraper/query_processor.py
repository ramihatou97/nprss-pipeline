"""
Query Processor for Phase 2 Image Acquisition

Converts Phase 1 image_queries into SearchTask objects with:
- Optimal source routing based on query type
- Priority ordering (PMC → Radiopaedia → Web Search)
- Query enhancement for better results
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from .metadata import SearchTask
from src.core.models import GenerationResult

logger = logging.getLogger(__name__)


# =============================================================================
# Query Enhancement Rules
# =============================================================================

# View type to source priority mapping
VIEW_TYPE_SOURCE_PRIORITY = {
    "surgical field": ["google", "pmc", "radiopaedia"],       # Web has best surgical photos
    "instrument closeup": ["google", "bing"],                  # Product images
    "anatomy diagram": ["pmc", "radiopaedia", "google"],      # Academic sources
    "orientation overview": ["pmc", "radiopaedia", "google"],
    "intraoperative photo": ["google", "pmc"],                # Web has best OR photos
    "cadaver dissection": ["pmc", "radiopaedia"],             # Academic only
}

# Structure-based source recommendations
STRUCTURE_SOURCES = {
    # Cranial structures → academic sources
    "skull base": ["pmc", "radiopaedia"],
    "cranial nerve": ["pmc", "radiopaedia"],
    "dura": ["pmc", "radiopaedia"],
    "cerebral": ["pmc", "radiopaedia"],
    "ventricular": ["pmc", "radiopaedia"],

    # Spine → mix of academic and web
    "cervical": ["pmc", "radiopaedia", "google"],
    "thoracic": ["pmc", "radiopaedia", "google"],
    "lumbar": ["pmc", "radiopaedia", "google"],
    "disc": ["pmc", "google"],

    # Instruments → web
    "retractor": ["google", "bing"],
    "drill": ["google", "bing"],
    "microscope": ["google", "bing"],
    "forceps": ["google", "bing"],
}

# Query enhancers for medical image search
QUERY_ENHANCERS = {
    "pmc": " open access figure",
    "radiopaedia": " radiology anatomy",
    "google": " neurosurgery OR surgical anatomy",
    "bing": " medical image",
}


# =============================================================================
# Query Processor
# =============================================================================

class QueryProcessor:
    """
    Convert Phase 1 image queries to Phase 2 SearchTasks.

    Responsibilities:
    - Parse GenerationResult.image_queries
    - Determine optimal source routing per query
    - Enhance queries for each source type
    - Generate unique task IDs for tracking

    Usage:
        processor = QueryProcessor()
        tasks = processor.process(phase1_result)
        # or
        tasks = processor.process_queries(image_queries_list)
    """

    def __init__(
        self,
        default_sources: Optional[List[str]] = None,
        enhance_queries: bool = True
    ):
        """
        Initialize processor.

        Args:
            default_sources: Default source priority if not determined by content
            enhance_queries: Whether to add search enhancers
        """
        self.default_sources = default_sources or ["pmc", "radiopaedia", "google"]
        self.enhance_queries = enhance_queries

    def process(self, result: GenerationResult) -> List[SearchTask]:
        """
        Process GenerationResult from Phase 1.

        Args:
            result: GenerationResult with image_queries and procedure

        Returns:
            List of SearchTask objects ready for acquisition
        """
        if not result.image_queries:
            logger.warning("No image queries in GenerationResult")
            return []

        procedure_title = ""
        if result.procedure:
            procedure_title = result.procedure.title
        elif result.procedure_json:
            proc = result.procedure_json.get("procedure", result.procedure_json)
            procedure_title = proc.get("title", "")

        return self.process_queries(
            result.image_queries,
            procedure_context=procedure_title
        )

    def process_queries(
        self,
        queries: List[Dict[str, Any]],
        procedure_context: str = ""
    ) -> List[SearchTask]:
        """
        Process raw image_queries list.

        Args:
            queries: List of query dicts from generate_search_queries()
            procedure_context: Optional procedure title for context

        Returns:
            List of SearchTask objects
        """
        tasks = []

        for i, query in enumerate(queries):
            try:
                task = self._create_task(query, i, procedure_context)
                tasks.append(task)
            except Exception as e:
                logger.error(f"Failed to process query {i}: {e}")
                continue

        logger.info(f"Processed {len(tasks)} search tasks from {len(queries)} queries")

        # Log source distribution
        source_counts = {}
        for task in tasks:
            primary = task.source_priority[0] if task.source_priority else "unknown"
            source_counts[primary] = source_counts.get(primary, 0) + 1

        logger.debug(f"Primary source distribution: {source_counts}")

        return tasks

    def _create_task(
        self,
        query: Dict[str, Any],
        index: int,
        procedure_context: str
    ) -> SearchTask:
        """
        Create SearchTask from single query dict.

        Args:
            query: Query dict from Phase 1
            index: Index for unique ID generation
            procedure_context: Procedure title for context

        Returns:
            SearchTask object
        """
        # Extract fields
        query_id = query.get("id", f"query_{index}")
        step_id = query.get("step_id")
        step_name = query.get("step_name", "")
        query_type = query.get("type", "step")

        primary_query = query.get("primary_query", "")
        fallback_query = query.get("fallback_query", "")
        view_type = query.get("view_type", "surgical field")
        structures = query.get("structures", [])

        # Generate unique task ID
        task_id = f"{index}_{query_id}"

        # Determine source priority
        source_priority = self._determine_sources(
            view_type=view_type,
            structures=structures,
            query_type=query_type
        )

        # Enhance queries if enabled
        if self.enhance_queries and procedure_context:
            primary_query = self._enhance_primary_query(
                primary_query,
                procedure_context,
                structures
            )
            fallback_query = self._enhance_fallback_query(
                fallback_query,
                procedure_context
            )

        return SearchTask(
            id=task_id,
            query_id=query_id,
            step_id=step_id,
            step_name=step_name,
            primary_query=primary_query,
            fallback_query=fallback_query,
            view_type=view_type,
            structures=structures,
            source_priority=source_priority
        )

    def _determine_sources(
        self,
        view_type: str,
        structures: List[str],
        query_type: str
    ) -> List[str]:
        """
        Determine optimal source priority based on content.

        Args:
            view_type: Type of image needed
            structures: Anatomical structures
            query_type: "phase_overview", "step", or "danger_zone"

        Returns:
            Ordered list of source types
        """
        # Start with view type priority
        sources = VIEW_TYPE_SOURCE_PRIORITY.get(
            view_type,
            self.default_sources.copy()
        ).copy()

        # Adjust based on query type
        if query_type == "danger_zone":
            # Danger zones need diagrams → academic sources
            if "pmc" not in sources[:2]:
                sources.insert(0, "pmc")
            if "radiopaedia" not in sources[:2]:
                sources.insert(1, "radiopaedia")

        # Adjust based on structures
        structure_text = " ".join(structures).lower()
        for keyword, preferred_sources in STRUCTURE_SOURCES.items():
            if keyword in structure_text:
                # Boost preferred sources
                for src in reversed(preferred_sources):
                    if src in sources:
                        sources.remove(src)
                    sources.insert(0, src)
                break

        # Deduplicate while preserving order
        seen = set()
        unique_sources = []
        for src in sources:
            if src not in seen:
                seen.add(src)
                unique_sources.append(src)

        return unique_sources[:4]  # Limit to top 4 sources

    def _enhance_primary_query(
        self,
        query: str,
        procedure_context: str,
        structures: List[str]
    ) -> str:
        """
        Enhance primary query for BiomedCLIP matching.

        Adds procedure context and structure details for better embedding.

        Args:
            query: Original query
            procedure_context: Procedure title
            structures: Anatomical structures

        Returns:
            Enhanced query string
        """
        if not query:
            # Build from context if empty
            parts = []
            if procedure_context:
                parts.append(procedure_context)
            if structures:
                parts.append(", ".join(structures[:3]))
            return " ".join(parts) if parts else "neurosurgical anatomy"

        # Add context if not already present
        query_lower = query.lower()
        enhancements = []

        # Add procedure context if relevant terms missing
        if procedure_context:
            context_words = procedure_context.lower().split()
            if not any(word in query_lower for word in context_words[:3]):
                enhancements.append(procedure_context.split()[0])

        if enhancements:
            return f"{query} ({', '.join(enhancements)})"

        return query

    def _enhance_fallback_query(
        self,
        query: str,
        procedure_context: str
    ) -> str:
        """
        Enhance fallback query for web search.

        Ensures query has medical context for better results.

        Args:
            query: Original fallback query
            procedure_context: Procedure title

        Returns:
            Enhanced query string
        """
        if not query:
            return f"{procedure_context} surgical anatomy" if procedure_context else "neurosurgical anatomy"

        # Add "neurosurgery" if no medical context
        medical_terms = ["neuro", "surg", "anatomy", "medical", "brain", "spine", "cranial"]
        query_lower = query.lower()

        if not any(term in query_lower for term in medical_terms):
            return f"{query} neurosurgery"

        return query


# =============================================================================
# Convenience Functions
# =============================================================================

def process_phase1_result(result: GenerationResult) -> List[SearchTask]:
    """
    Convenience function to process Phase 1 result.

    Args:
        result: GenerationResult from Phase 1

    Returns:
        List of SearchTask objects for Phase 2
    """
    processor = QueryProcessor()
    return processor.process(result)


def process_image_queries(queries: List[Dict]) -> List[SearchTask]:
    """
    Convenience function to process raw image queries.

    Args:
        queries: List of query dicts

    Returns:
        List of SearchTask objects
    """
    processor = QueryProcessor()
    return processor.process_queries(queries)


def get_task_summary(tasks: List[SearchTask]) -> Dict[str, Any]:
    """
    Generate summary statistics for search tasks.

    Args:
        tasks: List of SearchTask objects

    Returns:
        Summary dict with counts and distributions
    """
    if not tasks:
        return {"total": 0}

    # View type distribution
    view_types = {}
    for task in tasks:
        vt = task.view_type
        view_types[vt] = view_types.get(vt, 0) + 1

    # Primary source distribution
    primary_sources = {}
    for task in tasks:
        src = task.source_priority[0] if task.source_priority else "unknown"
        primary_sources[src] = primary_sources.get(src, 0) + 1

    # Structure frequency
    structure_counts = {}
    for task in tasks:
        for struct in task.structures:
            structure_counts[struct] = structure_counts.get(struct, 0) + 1

    # Top structures
    top_structures = sorted(
        structure_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    return {
        "total": len(tasks),
        "view_type_distribution": view_types,
        "primary_source_distribution": primary_sources,
        "unique_structures": len(structure_counts),
        "top_structures": dict(top_structures)
    }
