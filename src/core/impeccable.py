"""
Impeccable 7-Element Data Models

Defines the complete structure for Impeccable surgical procedures
with the 7-element format for each substep:

1. Measurements
2. Trajectory
3. Instruments
4. THE MANEUVER
5. Bailout Protocol
6. Danger Zones
7. Visual Description
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


# =============================================================================
# ENUMS
# =============================================================================

class DangerZoneSeverity(Enum):
    """Severity levels for danger zones."""
    CRITICAL = "critical"      # Life-threatening if violated
    HIGH = "high"              # Major morbidity risk
    MODERATE = "moderate"      # Significant complication risk
    LOW = "low"                # Minor complication risk


class InstrumentType(Enum):
    """Categories of surgical instruments."""
    CUTTING = "cutting"
    DISSECTING = "dissecting"
    RETRACTING = "retracting"
    GRASPING = "grasping"
    CAUTERY = "cautery"
    SUCTION = "suction"
    DRILLING = "drilling"
    MICROSCOPE = "microscope"
    NAVIGATION = "navigation"
    MONITORING = "monitoring"
    OTHER = "other"


# =============================================================================
# COMPONENT MODELS
# =============================================================================

@dataclass
class Measurement:
    """Quantitative measurement with reference."""
    description: str           # What is being measured
    value: str                 # Numeric value with units
    reference: str             # Anatomical reference point
    tolerance: Optional[str] = None  # Acceptable range
    
    def __str__(self):
        return f"{self.description}: {self.value} (ref: {self.reference})"


@dataclass
class Trajectory:
    """Surgical trajectory definition."""
    entry_point: str           # Starting anatomical point
    target_point: str          # Destination point
    angle: Optional[str] = None       # Approach angle
    depth: Optional[str] = None       # Expected depth
    corridor: Optional[str] = None    # Surgical corridor name
    
    def __str__(self):
        base = f"{self.entry_point} → {self.target_point}"
        if self.angle:
            base += f" @ {self.angle}"
        return base


@dataclass
class InstrumentSpec:
    """Instrument specification."""
    name: str                  # Instrument name
    type: str = "other"        # From InstrumentType
    settings: Optional[str] = None    # Power/settings
    notes: Optional[str] = None       # Usage notes
    
    def __str__(self):
        result = self.name
        if self.settings:
            result += f" ({self.settings})"
        return result


@dataclass
class TheManeuver:
    """
    THE MANEUVER - The core surgical action.
    
    Format: [ACTION] using [INSTRUMENT] with [TECHNIQUE]
    Endpoint: [COMPLETION CRITERIA]
    """
    action: str                # What to do
    instrument: str            # Primary instrument
    technique: str             # How to do it
    endpoint: Optional[str] = None    # Completion criteria
    force: Optional[str] = None       # Force/pressure guidance
    speed: Optional[str] = None       # Speed guidance
    
    def __str__(self):
        return f"{self.action} using {self.instrument} with {self.technique}"


@dataclass
class BailoutAction:
    """Single action in a bailout sequence."""
    step_number: int
    action: str
    instrument: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class BailoutProtocol:
    """
    Emergency response protocol.
    
    IF [trigger] THEN [actions] ABORT IF [abort_criteria]
    """
    trigger: str               # What triggers bailout
    actions: List[BailoutAction] = field(default_factory=list)
    abort_criteria: Optional[str] = None  # When to abort entirely
    escalation: Optional[str] = None      # When to escalate
    
    def __str__(self):
        return f"IF: {self.trigger} → {len(self.actions)} actions"


@dataclass
class VisualDescription:
    """
    Visual cues for intraoperative recognition.
    
    Helps match appropriate images and guides the surgeon.
    """
    expected_view: str         # What should be visible
    landmarks: List[str] = field(default_factory=list)      # Key structures
    color_cues: str = ""       # Color-based recognition
    warning_signs: List[str] = field(default_factory=list)  # Red flags
    
    def __str__(self):
        return self.expected_view[:50] + "..."


@dataclass
class DangerZone:
    """
    Critical anatomical region requiring careful attention.
    
    Cross-referenced by substeps that operate near this zone.
    """
    id: str                    # Unique identifier (e.g., "DZ1")
    name: str                  # Descriptive name
    location: str              # Anatomical location
    contents: List[str]        # Structures at risk
    consequence: str           # What happens if violated
    recognition: str           # How to identify it
    avoidance: str             # How to avoid injury
    severity: DangerZoneSeverity = DangerZoneSeverity.HIGH
    referenced_by: List[str] = field(default_factory=list)  # Substep numbers
    
    def __str__(self):
        return f"[{self.severity.value.upper()}] {self.name}: {self.location}"


# =============================================================================
# SUBSTEP - THE CORE UNIT
# =============================================================================

@dataclass
class ImpeccableSubstep:
    """
    Single surgical substep with full 7-element format.
    
    This is the atomic unit of the Impeccable system.
    """
    number: str                # e.g., "3.2.1"
    title: str                 # Descriptive title
    
    # THE 7 ELEMENTS
    measurements: List[Measurement] = field(default_factory=list)
    trajectory: Optional[Trajectory] = None
    instruments: List[InstrumentSpec] = field(default_factory=list)
    the_maneuver: Optional[TheManeuver] = None
    bailout: Optional[BailoutProtocol] = None
    danger_zone_refs: List[str] = field(default_factory=list)  # DZ IDs
    visual: Optional[VisualDescription] = None
    
    # Additional metadata
    tips: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duration_estimate: Optional[str] = None
    
    def has_all_elements(self) -> bool:
        """Check if all 7 elements are populated."""
        return all([
            len(self.measurements) > 0,
            self.trajectory is not None,
            len(self.instruments) > 0,
            self.the_maneuver is not None,
            self.bailout is not None,
            len(self.danger_zone_refs) > 0,
            self.visual is not None
        ])
    
    def element_count(self) -> int:
        """Count populated elements."""
        count = 0
        if self.measurements: count += 1
        if self.trajectory: count += 1
        if self.instruments: count += 1
        if self.the_maneuver: count += 1
        if self.bailout: count += 1
        if self.danger_zone_refs: count += 1
        if self.visual: count += 1
        return count


# =============================================================================
# STEP AND PHASE CONTAINERS
# =============================================================================

@dataclass
class ImpeccableStep:
    """
    Major surgical step containing multiple substeps.
    """
    number: str                # e.g., "3"
    title: str                 # Step title
    substeps: List[ImpeccableSubstep] = field(default_factory=list)
    
    # Step-level metadata
    duration_estimate: Optional[str] = None
    critical_notes: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)
    
    def get_substep(self, number: str) -> Optional[ImpeccableSubstep]:
        """Get substep by number."""
        for ss in self.substeps:
            if ss.number == number:
                return ss
        return None


@dataclass
class ImpeccablePhase:
    """
    Surgical phase grouping related steps.
    
    Typical phases: Approach, Exposure, Core Procedure, Closure
    """
    name: str                  # Phase name
    steps: List[ImpeccableStep] = field(default_factory=list)
    overview: Optional[str] = None
    
    def get_step(self, number: str) -> Optional[ImpeccableStep]:
        """Get step by number."""
        for step in self.steps:
            if step.number == number:
                return step
        return None


# =============================================================================
# PROCEDURE - TOP LEVEL
# =============================================================================

@dataclass
class ImpeccableProcedure:
    """
    Complete surgical procedure in Impeccable format.
    
    Contains:
    - Procedure metadata
    - Danger Zone Registry
    - Phases → Steps → Substeps (with 7 elements each)
    """
    name: str                  # Procedure name
    indication: str            # Primary indication
    surgical_approach: str     # Approach name
    anatomical_region: str     # Primary region
    
    # Structure
    phases: List[ImpeccablePhase] = field(default_factory=list)
    danger_zones: List[DangerZone] = field(default_factory=list)
    
    # Metadata
    contraindications: List[str] = field(default_factory=list)
    equipment_checklist: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    
    # Optional
    positioning: Optional[str] = None
    anesthesia_notes: Optional[str] = None
    
    def get_all_substeps(self) -> List[ImpeccableSubstep]:
        """Flatten all substeps from all phases/steps."""
        substeps = []
        for phase in self.phases:
            for step in phase.steps:
                substeps.extend(step.substeps)
        return substeps
    
    def get_danger_zone(self, dz_id: str) -> Optional[DangerZone]:
        """Get danger zone by ID."""
        for dz in self.danger_zones:
            if dz.id == dz_id:
                return dz
        return None
    
    def element_completeness(self) -> float:
        """Calculate average element completeness across substeps."""
        substeps = self.get_all_substeps()
        if not substeps:
            return 0.0
        
        total_elements = sum(ss.element_count() for ss in substeps)
        max_elements = len(substeps) * 7
        
        return total_elements / max_elements if max_elements > 0 else 0.0
    
    def summary(self) -> Dict[str, Any]:
        """Generate procedure summary."""
        substeps = self.get_all_substeps()
        
        return {
            "name": self.name,
            "indication": self.indication,
            "approach": self.surgical_approach,
            "region": self.anatomical_region,
            "phases": len(self.phases),
            "steps": sum(len(p.steps) for p in self.phases),
            "substeps": len(substeps),
            "danger_zones": len(self.danger_zones),
            "element_completeness": f"{self.element_completeness():.0%}",
            "equipment_items": len(self.equipment_checklist),
            "references": len(self.references)
        }
    
    def __str__(self):
        return f"ImpeccableProcedure: {self.name} ({self.surgical_approach})"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_danger_zone(
    id: str,
    name: str,
    location: str,
    contents: List[str],
    consequence: str,
    recognition: str,
    avoidance: str,
    severity: str = "high"
) -> DangerZone:
    """Factory function for creating danger zones."""
    severity_enum = DangerZoneSeverity[severity.upper()]
    
    return DangerZone(
        id=id,
        name=name,
        location=location,
        contents=contents,
        consequence=consequence,
        recognition=recognition,
        avoidance=avoidance,
        severity=severity_enum
    )


def create_substep(
    number: str,
    title: str,
    maneuver_action: str,
    maneuver_instrument: str,
    maneuver_technique: str,
    expected_view: str = "",
    landmarks: List[str] = None
) -> ImpeccableSubstep:
    """Factory function for creating substeps with minimal required fields."""
    
    return ImpeccableSubstep(
        number=number,
        title=title,
        the_maneuver=TheManeuver(
            action=maneuver_action,
            instrument=maneuver_instrument,
            technique=maneuver_technique
        ),
        visual=VisualDescription(
            expected_view=expected_view,
            landmarks=landmarks or []
        ) if expected_view else None
    )
