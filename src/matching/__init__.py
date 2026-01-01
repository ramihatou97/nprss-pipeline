"""
Phase 3: Semantic Image Matching Module

This module provides ontology-first semantic matching for neurosurgical images.

Architecture:
1. Ontology-based landmark matching with BiomedCLIP fallback (95% accuracy)
2. Tiered verification: Reject → BiomedCLIP → VLM → Accept
3. Procedure-specific weight adjustment
4. Global diversity constraints

Key Components:
- MatchOrchestrator: Main entry point for Phase 1→3 matching pipeline
- ImpeccableMatcherV3: Production matcher with tiered verification
- SemanticLandmarkMatcher: Ontology-based landmark matching
- VisualVerifier: BiomedCLIP (~50ms) and VLM (~3s) verification

Usage:
    from src.matching import MatchOrchestrator, MatchReport

    orchestrator = MatchOrchestrator(
        library_path="~/neurosurg_library",
        procedure_type="pterional"
    )

    report: MatchReport = await orchestrator.match_procedure(phase1_result)

    # Access matches for Phase 4 document builder
    for step_id, matches in report.matches_by_step.items():
        for match in matches:
            print(f"{step_id}: {match.image_path} (score: {match.total_score:.2f})")
"""

# =============================================================================
# V1/V2 Matcher (Original - kept for backwards compatibility)
# =============================================================================
from .impeccable_matcher import (
    ImpeccableMatcher,
    MatchedImage,
    MatchResult as MatchResultV1,  # Renamed to avoid conflict
    MatchScore,
    match_images_for_visual,
)

# =============================================================================
# V3 Matcher (Production - Ontology-First with Tiered Verification)
# =============================================================================
from .impeccable_matcher_v3 import (
    ImpeccableMatcherV3,
    MatchScoreV3,
)

# =============================================================================
# Semantic Matchers
# =============================================================================
from .landmark_semantic_matcher import (
    SemanticLandmarkMatcher,
    LandmarkMatchResult,
    NEUROSURGICAL_ONTOLOGY,
)

# =============================================================================
# Ontology Expansion
# =============================================================================
from .ontology_expansion import (
    ABBREVIATION_MAP,
    LITERATURE_SYNONYMS,
    SKULL_BASE_SUBREGIONS,
    SKULL_BASE_TRIANGLES,
    normalize_term,
    find_synonyms,
    get_skull_base_region,
    are_related_structures,
)

# =============================================================================
# Enhancements (Instruments, Danger Zones, Procedure Weights)
# =============================================================================
from .impeccable_enhancements import (
    SemanticInstrumentMatcher,
    DangerZoneRegistry,
    DangerZoneDefinition,
    DangerZoneSeverity,
    ProcedureWeightAdjuster,
    ProcedureWeightProfile,
    PROCEDURE_WEIGHT_PROFILES,
)

# =============================================================================
# Visual Verification (Tiered BiomedCLIP → VLM)
# =============================================================================
from .visual_verifier import (
    VisualVerifier,
    VerificationResult,
    MockVLMClient,
)

# =============================================================================
# Orchestration Layer (Phase 1→3 Pipeline)
# =============================================================================
from .orchestrator import (
    MatchOrchestrator,
    match_procedure,
    match_procedure_sync,
)

# =============================================================================
# Schemas (Phase 4 Handoff)
# =============================================================================
from .schemas import (
    AnchorContext,
    LandmarkMatchDetail,
    MatchResult,
    MatchReport,
    MatchingConfig,
)


__all__ = [
    # V1/V2 (Backwards Compatibility)
    "ImpeccableMatcher",
    "MatchedImage",
    "MatchResultV1",
    "MatchScore",
    "match_images_for_visual",

    # V3 Production Matcher
    "ImpeccableMatcherV3",
    "MatchScoreV3",

    # Semantic Matchers
    "SemanticLandmarkMatcher",
    "LandmarkMatchResult",
    "NEUROSURGICAL_ONTOLOGY",

    # Ontology Expansion
    "ABBREVIATION_MAP",
    "LITERATURE_SYNONYMS",
    "SKULL_BASE_SUBREGIONS",
    "SKULL_BASE_TRIANGLES",
    "normalize_term",
    "find_synonyms",
    "get_skull_base_region",
    "are_related_structures",

    # Enhancements
    "SemanticInstrumentMatcher",
    "DangerZoneRegistry",
    "DangerZoneDefinition",
    "DangerZoneSeverity",
    "ProcedureWeightAdjuster",
    "ProcedureWeightProfile",
    "PROCEDURE_WEIGHT_PROFILES",

    # Visual Verification
    "VisualVerifier",
    "VerificationResult",
    "MockVLMClient",

    # Orchestration
    "MatchOrchestrator",
    "match_procedure",
    "match_procedure_sync",

    # Schemas (Phase 4 Handoff)
    "AnchorContext",
    "LandmarkMatchDetail",
    "MatchResult",
    "MatchReport",
    "MatchingConfig",
]
