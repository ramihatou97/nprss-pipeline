"""
Phase 1/3 → Phase 4 Adapter

Converts Phase 1 GenerationResult and Phase 3 MatchReport into
ImpeccableProcedure format expected by OptimalImpeccableBuilder.

Key conversions:
- Phase 1 Step (flat) → ImpeccableSubstep (7 structured elements)
- Phase 1 DangerZone → Phase 4 DangerZone (enhanced severity)
- Phase 3 MatchReport → image_assignments dict
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

# Phase 1 models
from src.core.models import (
    Procedure as Phase1Procedure,
    Phase as Phase1Phase,
    Step as Phase1Step,
    DangerZone as Phase1DangerZone,
    GenerationResult,
)

# Phase 3 models
from src.matching.schemas import MatchReport, MatchResult

# Phase 4 models
from src.document.models import (
    ImpeccableProcedure,
    ImpeccablePhase,
    ImpeccableStep,
    ImpeccableSubstep,
    DangerZone as Phase4DangerZone,
    DangerZoneSeverity,
    Measurement,
    Trajectory,
    InstrumentSpec,
    TheManeuver,
    BailoutProtocol,
    BailoutAction,
    VisualDescription,
)

logger = logging.getLogger(__name__)


# =============================================================================
# SEVERITY INFERENCE
# =============================================================================

# Keywords that suggest critical/high severity danger zones
CRITICAL_KEYWORDS = [
    "carotid", "vertebral artery", "basilar", "brainstem", "spinal cord",
    "optic nerve", "optic chiasm", "internal carotid", "ICA",
    "death", "fatal", "catastrophic", "massive hemorrhage"
]

HIGH_KEYWORDS = [
    "facial nerve", "cranial nerve", "CN VII", "venous sinus",
    "sigmoid sinus", "transverse sinus", "cavernous sinus",
    "CSF leak", "meningitis", "stroke", "paralysis", "blindness"
]

MODERATE_KEYWORDS = [
    "dura", "periosteum", "muscle", "temporalis", "infection",
    "cosmetic", "weakness", "numbness", "hearing loss"
]


def infer_severity(danger_zone: Phase1DangerZone) -> DangerZoneSeverity:
    """
    Infer danger zone severity from structure name and consequence.

    Phase 1 doesn't have explicit severity, so we infer from keywords.
    """
    text = f"{danger_zone.structure} {danger_zone.consequence}".lower()

    for kw in CRITICAL_KEYWORDS:
        if kw.lower() in text:
            return DangerZoneSeverity.CRITICAL

    for kw in HIGH_KEYWORDS:
        if kw.lower() in text:
            return DangerZoneSeverity.HIGH

    for kw in MODERATE_KEYWORDS:
        if kw.lower() in text:
            return DangerZoneSeverity.MODERATE

    return DangerZoneSeverity.LOW


# =============================================================================
# MEASUREMENT PARSING
# =============================================================================

# Pattern to extract measurements from spatial descriptions
MEASUREMENT_PATTERN = re.compile(
    r'(\d+(?:\.\d+)?)\s*(mm|cm|degrees?|°)',
    re.IGNORECASE
)

TRAJECTORY_KEYWORDS = [
    "from", "to", "toward", "away from", "angle", "trajectory",
    "approach", "entry", "target", "corridor"
]


def parse_measurements(spatial: Optional[str]) -> List[Measurement]:
    """
    Extract quantitative measurements from spatial description.

    Example input: "15mm lateral to midline, 45 degrees from sagittal"
    Returns: [Measurement("distance from midline", "15mm", "midline"), ...]
    """
    if not spatial:
        return []

    measurements = []
    matches = MEASUREMENT_PATTERN.findall(spatial)

    for value, unit in matches:
        # Try to extract context around the measurement
        full_value = f"{value}{unit}"

        # Find the measurement in context
        idx = spatial.lower().find(value)
        if idx > 0:
            # Get surrounding context
            start = max(0, idx - 50)
            end = min(len(spatial), idx + len(value) + len(unit) + 30)
            context = spatial[start:end]

            measurements.append(Measurement(
                description=context.strip(),
                value=full_value,
                reference="anatomical landmark",  # Generic; could be improved
                tolerance=None
            ))

    # If no pattern matches, create a general measurement from the whole string
    if not measurements and spatial.strip():
        measurements.append(Measurement(
            description=spatial,
            value="see description",
            reference="surgical field"
        ))

    return measurements


def parse_trajectory(spatial: Optional[str]) -> Optional[Trajectory]:
    """
    Extract trajectory information from spatial description.

    Looks for entry point, target point, angle, and corridor.
    """
    if not spatial:
        return None

    spatial_lower = spatial.lower()

    # Check if this looks like a trajectory description
    has_trajectory_keywords = any(kw in spatial_lower for kw in TRAJECTORY_KEYWORDS)

    if not has_trajectory_keywords:
        return None

    # Extract angle if present
    angle_match = re.search(r'(\d+)\s*(degrees?|°)', spatial, re.IGNORECASE)
    angle = f"{angle_match.group(1)} degrees" if angle_match else None

    # Try to extract entry/target from "from X to Y" pattern
    from_to_match = re.search(
        r'from\s+([^,]+?)\s+(?:to|toward)\s+([^,\.]+)',
        spatial,
        re.IGNORECASE
    )

    if from_to_match:
        return Trajectory(
            entry_point=from_to_match.group(1).strip(),
            target_point=from_to_match.group(2).strip(),
            angle=angle,
            depth=None,
            corridor=None
        )

    # Fallback: create minimal trajectory
    return Trajectory(
        entry_point="surgical approach",
        target_point="target structure",
        angle=angle,
        depth=None,
        corridor=spatial[:100] if len(spatial) > 100 else spatial
    )


# =============================================================================
# INSTRUMENT PARSING
# =============================================================================

INSTRUMENT_TYPES = {
    "scalpel": "cutting",
    "knife": "cutting",
    "scissor": "cutting",
    "dissector": "dissecting",
    "penfield": "dissecting",
    "curette": "dissecting",
    "retractor": "retracting",
    "speculum": "retracting",
    "forceps": "grasping",
    "pickup": "grasping",
    "bayonet": "grasping",
    "bipolar": "cautery",
    "monopolar": "cautery",
    "bovie": "cautery",
    "suction": "suction",
    "frazier": "suction",
    "drill": "drilling",
    "burr": "drilling",
    "craniotome": "drilling",
    "microscope": "microscope",
    "navigation": "navigation",
    "neuromonitor": "monitoring",
    "ssep": "monitoring",
    "mep": "monitoring",
}


def parse_instrument(instrument: Optional[str]) -> Optional[InstrumentSpec]:
    """
    Parse instrument string into InstrumentSpec.

    Attempts to categorize by type and extract any settings.
    """
    if not instrument:
        return None

    instrument_lower = instrument.lower()

    # Determine instrument type
    instr_type = "other"
    for keyword, category in INSTRUMENT_TYPES.items():
        if keyword in instrument_lower:
            instr_type = category
            break

    # Extract settings (power levels, sizes, etc.)
    settings_match = re.search(
        r'(\d+\s*(?:w|watts?|mm|fr|french|mA))',
        instrument,
        re.IGNORECASE
    )
    settings = settings_match.group(1) if settings_match else None

    return InstrumentSpec(
        name=instrument,
        type=instr_type,
        settings=settings,
        notes=None
    )


# =============================================================================
# MANEUVER PARSING
# =============================================================================

def parse_maneuver(
    maneuver: str,
    instrument: Optional[str]
) -> TheManeuver:
    """
    Parse maneuver description into structured TheManeuver.

    Tries to extract action, technique, and endpoint.
    """
    # Default values
    action = maneuver
    technique = "standard technique"
    endpoint = None

    # Look for "until" or "endpoint" markers
    until_match = re.search(
        r'(.+?)\s+until\s+(.+)',
        maneuver,
        re.IGNORECASE
    )
    if until_match:
        action = until_match.group(1).strip()
        endpoint = until_match.group(2).strip()

    # Look for technique descriptions with "using" or "with"
    technique_match = re.search(
        r'(?:using|with)\s+([^,\.]+)',
        maneuver,
        re.IGNORECASE
    )
    if technique_match:
        technique = technique_match.group(1).strip()

    return TheManeuver(
        action=action,
        instrument=instrument or "appropriate instrument",
        technique=technique,
        endpoint=endpoint,
        force=None,
        speed=None
    )


# =============================================================================
# BAILOUT PARSING
# =============================================================================

def parse_bailout(bailout: Optional[str]) -> Optional[BailoutProtocol]:
    """
    Parse bailout string into structured BailoutProtocol.

    Tries to identify trigger and action steps.
    """
    if not bailout:
        return None

    # Look for "if...then" pattern
    if_then_match = re.search(
        r'if\s+(.+?)\s*[,:]?\s*(?:then\s+)?(.+)',
        bailout,
        re.IGNORECASE
    )

    if if_then_match:
        trigger = if_then_match.group(1).strip()
        action_text = if_then_match.group(2).strip()
    else:
        trigger = "complication occurs"
        action_text = bailout

    # Split action text into steps
    action_parts = re.split(r'[,;]\s*(?:then\s+)?', action_text)
    actions = [
        BailoutAction(
            step_number=i + 1,
            action=part.strip(),
            instrument=None,
            notes=None
        )
        for i, part in enumerate(action_parts)
        if part.strip()
    ]

    return BailoutProtocol(
        trigger=trigger,
        actions=actions,
        abort_criteria=None,
        escalation=None
    )


# =============================================================================
# VISUAL PARSING
# =============================================================================

# Visual landmark keywords to extract
VISUAL_LANDMARKS = [
    "nerve", "artery", "vein", "dura", "bone", "muscle", "fascia",
    "cortex", "sulcus", "gyrus", "fissure", "cistern", "foramen",
    "sinus", "membrane", "arachnoid", "pia", "tumor", "lesion"
]


def parse_visual(visual_target: str) -> VisualDescription:
    """
    Parse visual target description into VisualDescription.

    Extracts landmarks and identifies warning signs.
    """
    visual_lower = visual_target.lower()

    # Extract landmarks
    landmarks = []
    for keyword in VISUAL_LANDMARKS:
        if keyword in visual_lower:
            # Find the full phrase around the keyword
            pattern = rf'\b\w*\s*{keyword}\b'
            matches = re.findall(pattern, visual_target, re.IGNORECASE)
            landmarks.extend([m.strip() for m in matches])

    # De-duplicate while preserving order
    seen = set()
    unique_landmarks = []
    for lm in landmarks:
        if lm.lower() not in seen:
            seen.add(lm.lower())
            unique_landmarks.append(lm)

    # Extract color cues
    color_keywords = [
        "white", "gray", "pink", "red", "blue", "yellow", "pale",
        "pearly", "glistening", "translucent", "opaque"
    ]
    colors = [c for c in color_keywords if c in visual_lower]
    color_cues = ", ".join(colors) if colors else ""

    # Identify warning signs
    warning_keywords = [
        "bleeding", "pulsation", "swelling", "discoloration",
        "edema", "herniation", "thinning", "erosion"
    ]
    warnings = [w for w in warning_keywords if w in visual_lower]

    return VisualDescription(
        expected_view=visual_target,
        landmarks=unique_landmarks[:10],  # Limit to 10
        color_cues=color_cues,
        warning_signs=warnings
    )


# =============================================================================
# MAIN ADAPTER CLASS
# =============================================================================

@dataclass
class AdapterResult:
    """Result of adapting Phase 1/3 outputs to Phase 4 format."""
    procedure: ImpeccableProcedure
    image_assignments: Dict[str, List[Any]]  # substep_number -> List[MatchResult]
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


class Phase1ToImpeccableAdapter:
    """
    Converts Phase 1 GenerationResult + Phase 3 MatchReport
    to ImpeccableProcedure + image_assignments.
    """

    def __init__(self):
        self.warnings: List[str] = []

    def adapt(
        self,
        generation_result: GenerationResult,
        match_report: Optional[MatchReport] = None
    ) -> AdapterResult:
        """
        Convert Phase 1/3 outputs to Phase 4 format.

        Args:
            generation_result: Phase 1 output
            match_report: Phase 3 output (optional)

        Returns:
            AdapterResult with ImpeccableProcedure and image_assignments
        """
        self.warnings = []

        procedure = generation_result.procedure
        if not procedure:
            raise ValueError("GenerationResult has no procedure")

        # Convert danger zones first (they're referenced by substeps)
        phase4_danger_zones = self._convert_danger_zones(procedure.danger_zones)

        # Create danger zone ID mapping
        dz_id_map = {dz.id: dz for dz in phase4_danger_zones}

        # Convert phases and steps
        phase4_phases = []
        image_assignments: Dict[str, List[Any]] = {}

        for phase in procedure.phases:
            phase4_phase, phase_assignments = self._convert_phase(
                phase,
                dz_id_map,
                match_report
            )
            phase4_phases.append(phase4_phase)
            image_assignments.update(phase_assignments)

        # Build ImpeccableProcedure
        impeccable = ImpeccableProcedure(
            name=procedure.title,
            indication=procedure.indication,
            surgical_approach=self._infer_approach(procedure.title),
            anatomical_region=self._infer_region(procedure.title),
            phases=phase4_phases,
            danger_zones=phase4_danger_zones,
            contraindications=[],  # Not in Phase 1
            equipment_checklist=self._extract_equipment(procedure),
            references=procedure.references,
            complications=[],  # Not in Phase 1
            positioning=None,  # Not in Phase 1
            anesthesia_notes=None,  # Not in Phase 1
        )

        # Calculate stats
        total_substeps = len(impeccable.get_all_substeps())
        total_elements = sum(
            ss.element_count() for ss in impeccable.get_all_substeps()
        )

        stats = {
            "phases": len(phase4_phases),
            "steps": sum(len(p.steps) for p in phase4_phases),
            "substeps": total_substeps,
            "danger_zones": len(phase4_danger_zones),
            "images_assigned": sum(len(v) for v in image_assignments.values()),
            "element_completeness": f"{impeccable.element_completeness():.0%}",
            "avg_elements_per_substep": total_elements / total_substeps if total_substeps else 0,
        }

        return AdapterResult(
            procedure=impeccable,
            image_assignments=image_assignments,
            warnings=self.warnings,
            stats=stats
        )

    def _convert_danger_zones(
        self,
        phase1_zones: List[Phase1DangerZone]
    ) -> List[Phase4DangerZone]:
        """Convert Phase 1 danger zones to Phase 4 format."""
        result = []

        for dz in phase1_zones:
            severity = infer_severity(dz)

            # Extract contents from structure (Phase 1 uses single structure)
            contents = [dz.structure]

            phase4_dz = Phase4DangerZone(
                id=dz.id,
                name=dz.structure,
                location=dz.location,
                contents=contents,
                consequence=dz.consequence,
                recognition=f"Located at {dz.location}",  # Synthesized
                avoidance=dz.avoidance,
                severity=severity,
                referenced_by=[],  # Will be populated during step conversion
            )
            result.append(phase4_dz)

        return result

    def _convert_phase(
        self,
        phase: Phase1Phase,
        dz_map: Dict[str, Phase4DangerZone],
        match_report: Optional[MatchReport]
    ) -> Tuple[ImpeccablePhase, Dict[str, List[Any]]]:
        """Convert a Phase 1 phase to Phase 4 format."""

        phase4_steps = []
        image_assignments: Dict[str, List[Any]] = {}

        for step in phase.steps:
            phase4_step, step_assignments = self._convert_step(
                step,
                phase.number,
                dz_map,
                match_report
            )
            phase4_steps.append(phase4_step)
            image_assignments.update(step_assignments)

        return ImpeccablePhase(
            name=phase.name,
            steps=phase4_steps,
            overview=phase.overview
        ), image_assignments

    def _convert_step(
        self,
        step: Phase1Step,
        phase_number: int,
        dz_map: Dict[str, Phase4DangerZone],
        match_report: Optional[MatchReport]
    ) -> Tuple[ImpeccableStep, Dict[str, List[Any]]]:
        """
        Convert a Phase 1 step to Phase 4 ImpeccableStep with substeps.

        Phase 1 has flat steps; Phase 4 expects steps containing substeps.
        We create one substep per Phase 1 step.
        """
        image_assignments: Dict[str, List[Any]] = {}

        # Generate substep number (e.g., step "2.3" becomes substep "2.3.1")
        substep_number = f"{step.id}.1"

        # Parse 7 elements from Phase 1 step
        measurements = parse_measurements(step.spatial)
        trajectory = parse_trajectory(step.spatial)

        instruments = []
        if step.instrument:
            instr = parse_instrument(step.instrument)
            if instr:
                instruments.append(instr)

        the_maneuver = parse_maneuver(step.maneuver, step.instrument)
        bailout = parse_bailout(step.bailout)
        visual = parse_visual(step.visual_target)

        # Process danger zone references
        danger_zone_refs = step.danger_zones or []
        for dz_ref in danger_zone_refs:
            # Handle both string IDs and dict references
            if isinstance(dz_ref, dict):
                dz_id = dz_ref.get("id") or dz_ref.get("danger_zone_id", "")
            else:
                dz_id = dz_ref
            if dz_id and dz_id in dz_map:
                # Update the danger zone's referenced_by list
                if substep_number not in dz_map[dz_id].referenced_by:
                    dz_map[dz_id].referenced_by.append(substep_number)

        # Create substep
        substep = ImpeccableSubstep(
            number=substep_number,
            title=step.name,
            measurements=measurements,
            trajectory=trajectory,
            instruments=instruments,
            the_maneuver=the_maneuver,
            bailout=bailout,
            danger_zone_refs=danger_zone_refs,
            visual=visual,
            tips=[step.pearl] if step.pearl else [],
            warnings=[],
            duration_estimate=None
        )

        # Handle image assignments
        if match_report:
            # Phase 3 keys by step_id (e.g., "1.3")
            matches = match_report.matches_by_step.get(step.id, [])
            if matches:
                image_assignments[substep_number] = matches

        # Create the parent step
        phase4_step = ImpeccableStep(
            number=step.id,
            title=step.name,
            substeps=[substep],
            duration_estimate=None,
            critical_notes=[],
            prerequisites=[]
        )

        return phase4_step, image_assignments

    def _infer_approach(self, title: str) -> str:
        """Infer surgical approach from procedure title."""
        title_lower = title.lower()

        approaches = {
            "pterional": "pterional",
            "orbitozygomatic": "orbitozygomatic",
            "far lateral": "far lateral",
            "retrosigmoid": "retrosigmoid",
            "translabyrinthine": "translabyrinthine",
            "transpetrosal": "transpetrosal",
            "subfrontal": "subfrontal",
            "interhemispheric": "interhemispheric",
            "transcallosal": "transcallosal",
            "transsphenoidal": "transsphenoidal",
            "endoscopic endonasal": "endoscopic endonasal",
            "endonasal": "endonasal",
            "suboccipital": "suboccipital",
            "posterior fossa": "posterior fossa",
            "acdf": "anterior cervical",
            "anterior cervical": "anterior cervical",
            "posterior cervical": "posterior cervical",
            "laminectomy": "posterior approach",
            "laminoplasty": "posterior approach",
        }

        for keyword, approach in approaches.items():
            if keyword in title_lower:
                return approach

        return "standard craniotomy"

    def _infer_region(self, title: str) -> str:
        """Infer anatomical region from procedure title."""
        title_lower = title.lower()

        regions = {
            "frontal": "frontal",
            "temporal": "temporal",
            "parietal": "parietal",
            "occipital": "occipital",
            "skull base": "skull base",
            "posterior fossa": "posterior fossa",
            "cerebellopontine": "cerebellopontine angle",
            "cpa": "cerebellopontine angle",
            "sellar": "sellar region",
            "pituitary": "sellar region",
            "cavernous": "cavernous sinus",
            "cervical": "cervical spine",
            "thoracic": "thoracic spine",
            "lumbar": "lumbar spine",
            "sacral": "sacral spine",
            "aneurysm": "cerebrovascular",
            "avm": "cerebrovascular",
            "mca": "middle cerebral artery territory",
            "aca": "anterior cerebral artery territory",
            "pca": "posterior cerebral artery territory",
        }

        for keyword, region in regions.items():
            if keyword in title_lower:
                return region

        return "intracranial"

    def _extract_equipment(self, procedure: Phase1Procedure) -> List[str]:
        """Extract unique equipment list from all steps."""
        equipment = set()

        for phase in procedure.phases:
            for step in phase.steps:
                if step.instrument:
                    equipment.add(step.instrument)

        return sorted(equipment)


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

def adapt_for_document_builder(
    generation_result: GenerationResult,
    match_report: Optional[MatchReport] = None
) -> Tuple[ImpeccableProcedure, Dict[str, List[Any]]]:
    """
    Convenience function to adapt Phase 1/3 outputs for document builder.

    Args:
        generation_result: Phase 1 output
        match_report: Phase 3 output (optional)

    Returns:
        Tuple of (ImpeccableProcedure, image_assignments)
    """
    adapter = Phase1ToImpeccableAdapter()
    result = adapter.adapt(generation_result, match_report)

    if result.warnings:
        logger.warning(f"Adapter warnings: {result.warnings}")

    logger.info(f"Adaptation stats: {result.stats}")

    return result.procedure, result.image_assignments
