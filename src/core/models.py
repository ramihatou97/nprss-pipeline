"""
Data Models for Neurosurgical Procedure Generation

These structures are optimized for:
- BiomedCLIP image matching (ImageAnchor.description)
- Playwright scraping (ImageAnchor.search_query)
- python-docx assembly (Step fields map to document sections)
"""

from dataclasses import dataclass, field
from typing import Optional, Literal, Any
import json


# =============================================================================
# Image Anchor (for BiomedCLIP matching)
# =============================================================================

@dataclass
class ImageAnchor:
    """
    Visual description for image matching.

    Attributes:
        view_type: Type of image needed
        structures_visible: List of anatomical structures in frame
        description: Natural language for BiomedCLIP embedding
        search_query: Fallback query for web scraper
    """
    view_type: Literal[
        "surgical field",
        "instrument closeup",
        "anatomy diagram",
        "orientation overview",
        "intraoperative photo",
        "cadaver dissection"
    ]
    structures_visible: list[str]
    description: str          # Rich text for BiomedCLIP
    search_query: str         # Concise query for scraper

    def to_dict(self) -> dict:
        return {
            "view_type": self.view_type,
            "structures_visible": self.structures_visible,
            "description": self.description,
            "search_query": self.search_query
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ImageAnchor":
        return cls(
            view_type=data.get("view_type", "surgical field"),
            structures_visible=data.get("structures_visible", []),
            description=data.get("description", ""),
            search_query=data.get("search_query", "")
        )


# =============================================================================
# Danger Zone
# =============================================================================

@dataclass
class DangerZone:
    """
    Structure at risk during procedure.

    Attributes:
        id: Unique identifier (DZ-01, DZ-02, etc.)
        structure: Anatomical name
        location: Relationship to surgical corridor
        distance: Distance from landmark in mm (if known)
        consequence: What happens if injured
        avoidance: How to prevent injury
        image_anchor: Optional diagram/image of danger zone
    """
    id: str
    structure: str
    location: str
    distance: Optional[str]
    consequence: str
    avoidance: str
    image_anchor: Optional[ImageAnchor] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "structure": self.structure,
            "location": self.location,
            "distance": self.distance,
            "consequence": self.consequence,
            "avoidance": self.avoidance,
            "image_anchor": self.image_anchor.to_dict() if self.image_anchor else None
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DangerZone":
        anchor_data = data.get("image_anchor")
        anchor = ImageAnchor.from_dict(anchor_data) if anchor_data else None
        return cls(
            id=data.get("id", ""),
            structure=data.get("structure", ""),
            location=data.get("location", ""),
            distance=data.get("distance"),
            consequence=data.get("consequence", ""),
            avoidance=data.get("avoidance", ""),
            image_anchor=anchor
        )


# =============================================================================
# Step (Single surgical step with 7-element coverage)
# =============================================================================

@dataclass
class Step:
    """
    Single surgical step with 7-element coverage.

    The 7 Elements:
    1. Maneuver (action + instrument + endpoint)
    2. Spatial (measurements, trajectory, depth)
    3. Visual (what surgeon sees)
    4. Tactile (what surgeon feels)
    5. Auditory (what surgeon hears)
    6. Safety (danger zones, bailout)
    7. Pearl (expert tip)

    Attributes:
        id: Step identifier (e.g., "2.3")
        name: Concise step name
        maneuver: Action description with instrument and endpoint
        instrument: Primary tool used
        spatial: Measurements, trajectory, depth
        visual_target: What surgeon sees (CRITICAL for image matching)
        tactile_cue: What surgeon feels
        auditory_cue: What surgeon hears
        danger_zones: List of DZ-IDs referenced
        pearl: Expert tip
        bailout: Rescue maneuver if complication
        image_anchors: Images for this step
    """
    id: str
    name: str
    maneuver: str
    instrument: Optional[str]
    spatial: Optional[str]
    visual_target: str                    # CRITICAL for BiomedCLIP
    tactile_cue: Optional[str] = None
    auditory_cue: Optional[str] = None
    danger_zones: list[str] = field(default_factory=list)
    pearl: Optional[str] = None
    bailout: Optional[str] = None
    image_anchors: list[ImageAnchor] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "maneuver": self.maneuver,
            "instrument": self.instrument,
            "spatial": self.spatial,
            "visual_target": self.visual_target,
            "tactile_cue": self.tactile_cue,
            "auditory_cue": self.auditory_cue,
            "danger_zones": self.danger_zones,
            "pearl": self.pearl,
            "bailout": self.bailout,
            "image_anchors": [ia.to_dict() for ia in self.image_anchors]
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Step":
        anchors_data = data.get("image_anchors", [])
        anchors = [ImageAnchor.from_dict(a) for a in anchors_data]
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            maneuver=data.get("maneuver", ""),
            instrument=data.get("instrument"),
            spatial=data.get("spatial"),
            visual_target=data.get("visual_target", ""),
            tactile_cue=data.get("tactile_cue"),
            auditory_cue=data.get("auditory_cue"),
            danger_zones=data.get("danger_zones", []),
            pearl=data.get("pearl"),
            bailout=data.get("bailout"),
            image_anchors=anchors
        )


# =============================================================================
# Phase (Surgical phase containing multiple steps)
# =============================================================================

@dataclass
class Phase:
    """
    Surgical phase containing multiple steps.

    Attributes:
        number: Phase number (1, 2, 3...)
        name: Phase name (e.g., "Positioning & Setup")
        overview: Brief description
        steps: List of steps in this phase
        phase_image: Overview image for phase
    """
    number: int
    name: str
    overview: str
    steps: list[Step] = field(default_factory=list)
    phase_image: Optional[ImageAnchor] = None

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "name": self.name,
            "overview": self.overview,
            "phase_image": self.phase_image.to_dict() if self.phase_image else None,
            "steps": [s.to_dict() for s in self.steps]
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Phase":
        steps_data = data.get("steps", [])
        steps = [Step.from_dict(s) for s in steps_data]
        phase_img_data = data.get("phase_image")
        phase_img = ImageAnchor.from_dict(phase_img_data) if phase_img_data else None
        return cls(
            number=data.get("number", 0),
            name=data.get("name", ""),
            overview=data.get("overview", ""),
            steps=steps,
            phase_image=phase_img
        )


# =============================================================================
# Procedure (Complete surgical procedure documentation)
# =============================================================================

@dataclass
class Procedure:
    """
    Complete surgical procedure documentation.

    Attributes:
        title: Full procedure name
        indication: When to use this approach
        patient_selection: Ideal candidates
        phases: List of surgical phases
        danger_zones: All danger zones (referenced by ID in steps)
        measurements: Key measurements table
        references: Literature citations
    """
    title: str
    indication: str
    patient_selection: str
    phases: list[Phase] = field(default_factory=list)
    danger_zones: list[DangerZone] = field(default_factory=list)
    measurements: dict[str, str] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "indication": self.indication,
            "patient_selection": self.patient_selection,
            "phases": [p.to_dict() for p in self.phases],
            "danger_zones": [dz.to_dict() for dz in self.danger_zones],
            "measurements": self.measurements,
            "references": self.references
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps({"procedure": self.to_dict()}, indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> "Procedure":
        # Handle nested "procedure" key if present
        if "procedure" in data:
            data = data["procedure"]

        phases_data = data.get("phases", [])
        phases = [Phase.from_dict(p) for p in phases_data]

        dz_data = data.get("danger_zones", [])
        danger_zones = [DangerZone.from_dict(dz) for dz in dz_data]

        return cls(
            title=data.get("title", ""),
            indication=data.get("indication", ""),
            patient_selection=data.get("patient_selection", ""),
            phases=phases,
            danger_zones=danger_zones,
            measurements=data.get("measurements", {}),
            references=data.get("references", [])
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Procedure":
        data = json.loads(json_str)
        return cls.from_dict(data)

    # Convenience properties
    @property
    def total_steps(self) -> int:
        return sum(len(p.steps) for p in self.phases)

    @property
    def total_image_anchors(self) -> int:
        count = 0
        for phase in self.phases:
            if phase.phase_image:
                count += 1
            for step in phase.steps:
                count += len(step.image_anchors)
        # Danger zone images
        for dz in self.danger_zones:
            if dz.image_anchor:
                count += 1
        return count

    def get_danger_zone(self, dz_id: str) -> Optional[DangerZone]:
        """Get danger zone by ID"""
        for dz in self.danger_zones:
            if dz.id == dz_id:
                return dz
        return None

    def get_all_steps(self) -> list[Step]:
        """Flatten all steps from all phases"""
        steps = []
        for phase in self.phases:
            steps.extend(phase.steps)
        return steps

    def summary(self) -> dict[str, Any]:
        """Generate procedure summary"""
        return {
            "title": self.title,
            "indication": self.indication,
            "phases": len(self.phases),
            "steps": self.total_steps,
            "image_anchors": self.total_image_anchors,
            "danger_zones": len(self.danger_zones),
            "measurements": len(self.measurements),
            "references": len(self.references)
        }


# =============================================================================
# Procedure Request (Input for generation)
# =============================================================================

@dataclass
class ProcedureRequest:
    """
    Request for procedure generation.

    Attributes:
        topic: Procedure name (e.g., "Pterional Craniotomy for MCA Aneurysm")
        region_hint: Anatomical region hint (optional)
        complexity: Procedure complexity level
        custom_phases: Override default phase structure
        include_variations: Include technique variations
        target_level: Target audience expertise
    """
    topic: str
    region_hint: Optional[str] = None
    complexity: Literal["standard", "complex", "revision"] = "standard"
    custom_phases: Optional[list[str]] = None
    include_variations: bool = False
    target_level: Literal["resident", "fellow", "attending"] = "attending"

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "region_hint": self.region_hint,
            "complexity": self.complexity,
            "custom_phases": self.custom_phases,
            "include_variations": self.include_variations,
            "target_level": self.target_level
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProcedureRequest":
        return cls(
            topic=data.get("topic", ""),
            region_hint=data.get("region_hint"),
            complexity=data.get("complexity", "standard"),
            custom_phases=data.get("custom_phases"),
            include_variations=data.get("include_variations", False),
            target_level=data.get("target_level", "attending")
        )


# =============================================================================
# Generation Result
# =============================================================================

@dataclass
class GenerationResult:
    """
    Result from procedure generation.

    Attributes:
        procedure: Parsed Procedure object
        procedure_json: Raw JSON dict
        image_queries: Extracted queries for Phase 2
        metrics: Quality metrics
        warnings: Validation warnings (non-blocking)
        raw_outputs: Raw outputs from each stage
        timestamps: Timing information
        cached: Whether result was from cache
    """
    procedure: Optional[Procedure]
    procedure_json: dict
    image_queries: list[dict]
    metrics: dict
    warnings: list[str] = field(default_factory=list)
    raw_outputs: dict = field(default_factory=dict)
    timestamps: dict = field(default_factory=dict)
    cached: bool = False

    def to_dict(self) -> dict:
        return {
            "procedure_json": self.procedure_json,
            "image_queries": self.image_queries,
            "metrics": self.metrics,
            "warnings": self.warnings,
            "timestamps": self.timestamps,
            "cached": self.cached
        }
