"""
Phase 3 Matching Schemas

Defines output schemas for Phase 4 handoff:
- MatchResult: Single anchor → image match
- MatchReport: Full procedure matching report
- AnchorContext: Extracted anchor with step context
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class AnchorContext:
    """
    Image anchor extracted from Phase 1 with full context.

    Carries all information needed for matching:
    - The anchor itself (structure, view_type, context)
    - Parent step context (visual_target, instruments, danger_zones)
    - Phase context (phase_id, surgical stage)
    """
    # Anchor identity
    anchor_id: str              # e.g., "1.3.2" (phase.step.anchor)
    step_id: str                # e.g., "1.3"
    phase_id: str               # e.g., "1"

    # From image_anchor
    structure: str              # Primary anatomical structure
    view_type: Optional[str] = None     # "intraoperative", "anatomical", etc.
    context: Optional[str] = None       # Additional context

    # From parent step
    visual_target: Optional[str] = None      # Full visual description
    visual_landmarks: List[str] = field(default_factory=list)  # Extracted landmarks
    instrument: Optional[str] = None         # Current instrument
    danger_zone_refs: List[str] = field(default_factory=list)  # [DZ-01], etc.

    # From parent phase
    phase_name: Optional[str] = None    # "Exposure", "Core Procedure", etc.
    surgical_stage: Optional[str] = None  # Normalized stage for matching


@dataclass
class LandmarkMatchDetail:
    """Detail of individual landmark matching."""
    target_landmark: str
    matched_landmark: Optional[str] = None
    match_type: str = "none"  # "exact", "synonym", "related", "semantic", "none"
    similarity_score: float = 0.0
    canonical_entity: Optional[str] = None


@dataclass
class MatchResult:
    """
    Single anchor → image match result.

    Used by Phase 4 document builder to:
    - Insert image at correct location
    - Generate caption with attribution
    - Track provenance
    """
    # Identity
    anchor_id: str              # Links back to Phase 1 anchor
    step_id: str                # For organizing in document
    phase_id: str               # For phase-level grouping

    # Matched image
    matched_image_id: str       # From Phase 2 library
    image_path: str             # Local file path for embedding

    # Scores
    total_score: float          # Weighted aggregate
    semantic_similarity: float  # BiomedCLIP embedding similarity
    landmark_overlap: float     # Ontology-based landmark matching

    # Verification audit trail
    verification_method: str = "none"   # "none", "biomedclip", "vlm"
    verification_target: Optional[str] = None
    verification_boost: float = 0.0
    vlm_confidence: Optional[str] = None  # "clear", "partial", "absent", "uncertain"

    # Detailed matching info
    landmark_details: List[LandmarkMatchDetail] = field(default_factory=list)

    # For document builder
    attribution: str = ""       # e.g., "From Rhoton's Cranial Anatomy"
    license: str = ""           # e.g., "CC-BY-4.0"
    source_type: str = ""       # "pmc", "radiopaedia", "textbook"
    source_url: Optional[str] = None

    # Caption generation
    alt_text: str = ""          # Accessibility text
    caption: Optional[str] = None  # Pre-generated caption

    # Quality
    image_quality: float = 0.0
    resolution: Optional[tuple] = None

    # Alternative matches (for manual review)
    alternatives: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class MatchReport:
    """
    Complete matching report for Phase 4 document assembly.

    Provides:
    - All matches organized by step
    - Coverage metrics
    - Verification statistics
    - Warnings for review
    """
    # Procedure identity
    procedure_name: str
    procedure_type: Optional[str] = None  # "pterional", "far_lateral", etc.
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Library info
    library_path: str = ""

    # Coverage metrics
    total_anchors: int = 0
    matched_anchors: int = 0
    unmatched_anchors: List[str] = field(default_factory=list)  # anchor_ids

    # Results - multiple access patterns for Phase 4
    matches: List[MatchResult] = field(default_factory=list)
    matches_by_step: Dict[str, List[MatchResult]] = field(default_factory=dict)
    matches_by_phase: Dict[str, List[MatchResult]] = field(default_factory=dict)

    # Quality metrics
    avg_similarity: float = 0.0
    min_similarity: float = 0.0
    max_similarity: float = 0.0

    # Coverage by phase
    coverage_by_phase: Dict[str, float] = field(default_factory=dict)

    # Verification statistics
    verification_stats: Dict[str, int] = field(default_factory=lambda: {
        "none": 0,
        "biomedclip": 0,
        "vlm": 0
    })

    # Warnings for review
    low_confidence_matches: List[str] = field(default_factory=list)  # anchor_ids with score < 0.6
    duplicate_image_usage: Dict[str, List[str]] = field(default_factory=dict)  # image_id → [anchor_ids]
    missing_mandatory_structures: List[str] = field(default_factory=list)

    # Timing
    matching_duration_seconds: float = 0.0

    def summary(self) -> str:
        """Human-readable summary."""
        coverage = (self.matched_anchors / self.total_anchors * 100) if self.total_anchors > 0 else 0
        return (
            f"Matched {self.matched_anchors}/{self.total_anchors} anchors "
            f"({coverage:.1f}% coverage)\n"
            f"Avg similarity: {self.avg_similarity:.2f}\n"
            f"Verification: {self.verification_stats}\n"
            f"Warnings: {len(self.low_confidence_matches)} low-confidence, "
            f"{len(self.duplicate_image_usage)} duplicate-usage"
        )

    def get_matches_for_step(self, step_id: str) -> List[MatchResult]:
        """Get all matches for a specific step."""
        return self.matches_by_step.get(step_id, [])

    def get_unmatched_steps(self) -> List[str]:
        """Get step IDs that have unmatched anchors."""
        unmatched_steps = set()
        for anchor_id in self.unmatched_anchors:
            # anchor_id format: "phase.step.anchor"
            parts = anchor_id.rsplit(".", 1)
            if len(parts) >= 1:
                unmatched_steps.add(parts[0])
        return sorted(unmatched_steps)


@dataclass
class MatchingConfig:
    """Configuration for matching orchestrator."""
    # Thresholds
    min_similarity: float = 0.30        # Lowered for Google Images (was 0.55)
    high_confidence: float = 0.70       # Above this, accept without verification

    # Limits
    max_per_anchor: int = 3             # Max images per anchor
    max_image_reuse: int = 3            # Max times same image can be used

    # Verification
    enable_biomedclip: bool = True
    enable_vlm: bool = False            # Off by default (slow + requires API)
    vlm_for_critical_only: bool = True  # Only use VLM for mandatory structures

    # Library filtering
    min_quality_score: float = 0.3      # Lowered for Google Images (was 0.5)
    preferred_sources: List[str] = field(default_factory=lambda: [
        "rhoton", "atlas", "textbook", "pmc", "google", "web"
    ])

    # Performance
    batch_size: int = 50                # Process anchors in batches
    cache_embeddings: bool = True
