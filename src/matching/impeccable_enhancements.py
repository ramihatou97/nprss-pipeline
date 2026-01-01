"""
Impeccable Matcher Enhancements

Three additional refinements for Phase 3 image matching:

1. INSTRUMENT SEMANTIC MATCHING
   - Matches instrument synonyms (bipolar ↔ Malis bipolar ↔ microbipolar)
   - Recognizes instrument categories (suction includes Frazier, 7 French, etc.)
   - Handles brand names (CUSA ↔ Cavitron ↔ ultrasonic aspirator)

2. DANGER ZONE REGISTRY
   - Pre-defined danger zones by surgical approach
   - Anatomical boundaries for each zone
   - Structures at risk with severity levels
   - Image matching boost for danger zone visibility

3. PROCEDURE-SPECIFIC WEIGHTING
   - Adjusts landmark importance by approach type
   - Pterional: emphasizes sylvian, MCA, optic structures
   - Skull base: emphasizes cranial nerves, cavernous sinus
   - Posterior fossa: emphasizes CPA, brainstem, vertebral

Usage:
    from impeccable_enhancements import (
        SemanticInstrumentMatcher,
        DangerZoneRegistry,
        ProcedureWeightAdjuster
    )
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from enum import Enum


# =============================================================================
# PART 1: INSTRUMENT SEMANTIC MATCHING
# =============================================================================

class InstrumentCategory(Enum):
    """Surgical instrument categories."""
    RETRACTOR = "retractor"
    DISSECTOR = "dissector"
    BIPOLAR = "bipolar"
    SUCTION = "suction"
    SCISSORS = "scissors"
    CLIP = "clip"
    DRILL = "drill"
    ULTRASONIC = "ultrasonic"
    ENDOSCOPE = "endoscope"
    NAVIGATION = "navigation"
    HEMOSTATIC = "hemostatic"
    MICROSCOPE = "microscope"
    MONOPOLAR = "monopolar"
    LASER = "laser"
    NEEDLE = "needle"


# Instrument ontology: category → (canonical_name, synonyms)
INSTRUMENT_ONTOLOGY: Dict[str, Dict] = {
    # Retractors
    "brain retractor": {
        "category": InstrumentCategory.RETRACTOR,
        "synonyms": ["self-retaining retractor", "Leyla retractor", "Greenberg retractor",
                    "malleable retractor", "brain spatula", "ribbon retractor",
                    "Yasargil retractor", "tapered spatula", "flexible retractor"],
    },
    "fishhook retractor": {
        "category": InstrumentCategory.RETRACTOR,
        "synonyms": ["fish hook", "skin hook", "dural hook"],
    },
    
    # Bipolar
    "bipolar forceps": {
        "category": InstrumentCategory.BIPOLAR,
        "synonyms": ["bipolar", "Malis bipolar", "bipolar coagulator", "microbipolar",
                    "jeweler bipolar", "bayonet bipolar", "non-stick bipolar",
                    "irrigating bipolar", "bipolar cautery"],
    },
    
    # Dissectors
    "microdissector": {
        "category": InstrumentCategory.DISSECTOR,
        "synonyms": ["micro dissector", "Rhoton dissector", "Rhoton #3", "Rhoton #6",
                    "nerve hook", "aneurysm hook", "blunt dissector", "ball dissector",
                    "micro hook", "dura separator", "Penfield dissector", "Penfield #1",
                    "Penfield #4", "cottonoid dissector"],
    },
    "Penfield dissector": {
        "category": InstrumentCategory.DISSECTOR,
        "synonyms": ["Penfield #1", "Penfield #2", "Penfield #3", "Penfield #4",
                    "Penfield #5", "dura elevator"],
    },
    
    # Suction
    "suction": {
        "category": InstrumentCategory.SUCTION,
        "synonyms": ["Frazier suction", "suction tip", "microsuction",
                    "9 French", "7 French", "5 French", "3 French",
                    "Fukushima suction", "variable suction", "sucker"],
    },
    
    # Scissors
    "microscissors": {
        "category": InstrumentCategory.SCISSORS,
        "synonyms": ["micro scissors", "arachnoid scissors", "Yasargil scissors",
                    "Jacobson scissors", "spring scissors", "curved microscissors",
                    "straight microscissors", "tenotomy scissors"],
    },
    
    # Clips
    "aneurysm clip": {
        "category": InstrumentCategory.CLIP,
        "synonyms": ["temporary clip", "permanent clip", "Sugita clip",
                    "Yasargil clip", "fenestrated clip", "curved clip",
                    "straight clip", "bayonet clip", "mini clip", "standard clip",
                    "booster clip", "tandem clip"],
    },
    "clip applier": {
        "category": InstrumentCategory.CLIP,
        "synonyms": ["clip applicator", "clip holder", "Yasargil applier",
                    "Sugita applier"],
    },
    
    # Drills
    "high-speed drill": {
        "category": InstrumentCategory.DRILL,
        "synonyms": ["craniotome", "Midas Rex", "Anspach", "Stryker drill",
                    "diamond burr", "cutting burr", "match head burr", "round burr",
                    "acorn burr", "fluted burr", "pneumatic drill", "electric drill",
                    "M8 drill", "Legend drill"],
    },
    
    # Ultrasonic
    "ultrasonic aspirator": {
        "category": InstrumentCategory.ULTRASONIC,
        "synonyms": ["CUSA", "Cavitron", "Sonopet", "ultrasonic dissector",
                    "Söring", "Integra CUSA", "Selector"],
    },
    
    # Endoscopes
    "endoscope": {
        "category": InstrumentCategory.ENDOSCOPE,
        "synonyms": ["rigid endoscope", "flexible endoscope", "neuroendoscope",
                    "0 degree scope", "30 degree scope", "45 degree scope", 
                    "70 degree scope", "Hopkins rod", "ventriculoscope",
                    "angled endoscope", "4mm scope", "2.7mm scope"],
    },
    
    # Navigation
    "navigation system": {
        "category": InstrumentCategory.NAVIGATION,
        "synonyms": ["neuronavigation", "StealthStation", "BrainLab", "Medtronic navigation",
                    "image guidance", "frameless stereotaxy", "O-arm", "Airo",
                    "intraoperative CT", "iCT", "navigation probe", "pointer"],
    },
    
    # Microscope
    "operating microscope": {
        "category": InstrumentCategory.MICROSCOPE,
        "synonyms": ["surgical microscope", "Zeiss microscope", "Pentero", "Kinevo",
                    "Leica microscope", "OPMI", "microscope", "scope"],
    },
    
    # Hemostatic
    "hemostatic agent": {
        "category": InstrumentCategory.HEMOSTATIC,
        "synonyms": ["Surgicel", "Gelfoam", "FloSeal", "Tisseel", "fibrin glue",
                    "oxidized cellulose", "thrombin", "bone wax", "Avitene",
                    "Surgiflow", "hemostatic matrix", "Evicel"],
    },
    
    # Monopolar
    "monopolar cautery": {
        "category": InstrumentCategory.MONOPOLAR,
        "synonyms": ["Bovie", "electrocautery", "monopolar", "cutting cautery",
                    "coag", "ESU", "diathermy"],
    },
    
    # Needles
    "suture needle": {
        "category": InstrumentCategory.NEEDLE,
        "synonyms": ["needle", "needle holder", "micro needle holder", "Castroviejo",
                    "4-0 suture", "5-0 suture", "6-0 suture", "7-0 suture",
                    "Prolene", "Vicryl", "Nurolon", "silk suture"],
    },
}

# Build reverse lookup
_INSTRUMENT_LOOKUP: Dict[str, str] = {}
for canonical, info in INSTRUMENT_ONTOLOGY.items():
    _INSTRUMENT_LOOKUP[canonical.lower()] = canonical
    for syn in info["synonyms"]:
        _INSTRUMENT_LOOKUP[syn.lower()] = canonical


class SemanticInstrumentMatcher:
    """
    Semantic matching for surgical instruments.
    
    Handles synonyms, brand names, and category-level matching.
    """
    
    SYNONYM_SCORE = 0.95
    CATEGORY_SCORE = 0.70
    PARTIAL_SCORE = 0.50
    
    def __init__(self):
        self.ontology = INSTRUMENT_ONTOLOGY
        self.lookup = _INSTRUMENT_LOOKUP
    
    def get_canonical(self, instrument: str) -> Optional[str]:
        """Get canonical name for an instrument."""
        return self.lookup.get(instrument.lower().strip())
    
    def get_category(self, instrument: str) -> Optional[InstrumentCategory]:
        """Get category for an instrument."""
        canonical = self.get_canonical(instrument)
        if canonical and canonical in self.ontology:
            return self.ontology[canonical]["category"]
        return None
    
    def is_synonym(self, inst1: str, inst2: str) -> bool:
        """Check if two instruments are synonyms."""
        canon1 = self.get_canonical(inst1)
        canon2 = self.get_canonical(inst2)
        
        if canon1 and canon2:
            return canon1 == canon2
        return False
    
    def is_same_category(self, inst1: str, inst2: str) -> bool:
        """Check if two instruments are in the same category."""
        cat1 = self.get_category(inst1)
        cat2 = self.get_category(inst2)
        
        if cat1 and cat2:
            return cat1 == cat2
        return False
    
    def compute_similarity(self, target: str, candidate: str) -> float:
        """
        Compute similarity between two instrument terms.
        
        Returns:
            0.95 for synonyms
            0.70 for same category
            0.50 for partial string match
            0.00 for no match
        """
        t_lower = target.lower().strip()
        c_lower = candidate.lower().strip()
        
        # Exact match
        if t_lower == c_lower:
            return 1.0
        
        # Synonym match
        if self.is_synonym(target, candidate):
            return self.SYNONYM_SCORE
        
        # Same category
        if self.is_same_category(target, candidate):
            return self.CATEGORY_SCORE
        
        # Partial string match (one contains the other)
        if t_lower in c_lower or c_lower in t_lower:
            return self.PARTIAL_SCORE
        
        return 0.0
    
    def compute_instrument_visibility(
        self,
        target_instruments: List[str],
        image_description: str
    ) -> float:
        """
        Compute instrument visibility score for an image.
        
        Replaces lexical word-split matching with semantic matching.
        
        Args:
            target_instruments: Instruments needed for substep
            image_description: Image caption/description text
            
        Returns:
            Score 0.0 to 1.0
        """
        if not target_instruments or not image_description:
            return 0.0
        
        desc_lower = image_description.lower()
        
        # Extract potential instrument mentions from description
        desc_instruments = self._extract_instruments(desc_lower)
        
        if not desc_instruments:
            # Fallback to word matching
            total_score = 0.0
            for inst in target_instruments:
                inst_words = inst.lower().split()
                matches = sum(1 for w in inst_words if w in desc_lower)
                if inst_words:
                    total_score += matches / len(inst_words)
            return min(1.0, total_score / len(target_instruments))
        
        # Semantic matching
        total_score = 0.0
        for target in target_instruments:
            best_match = 0.0
            for candidate in desc_instruments:
                sim = self.compute_similarity(target, candidate)
                best_match = max(best_match, sim)
            total_score += best_match
        
        return total_score / len(target_instruments)
    
    def _extract_instruments(self, text: str) -> List[str]:
        """Extract instrument mentions from text."""
        found = []
        for canonical in self.ontology.keys():
            if canonical.lower() in text:
                found.append(canonical)
            else:
                for syn in self.ontology[canonical]["synonyms"]:
                    if syn.lower() in text:
                        found.append(canonical)
                        break
        return found


# =============================================================================
# PART 2: DANGER ZONE REGISTRY
# =============================================================================

class DangerZoneSeverity(Enum):
    """Severity levels for danger zones."""
    CRITICAL = "critical"      # Life-threatening if violated
    HIGH = "high"              # Major morbidity risk
    MODERATE = "moderate"      # Significant complication risk
    LOW = "low"                # Minor complication risk


@dataclass
class DangerZoneDefinition:
    """Pre-defined danger zone with anatomical boundaries."""
    id: str
    name: str
    anatomical_location: str
    boundaries: List[str]           # Anatomical boundaries
    structures_at_risk: List[str]   # What can be injured
    injury_consequence: str
    recognition_landmarks: List[str]  # How to identify
    avoidance_technique: str
    severity: DangerZoneSeverity
    relevant_approaches: List[str]  # Which approaches encounter this


# Pre-defined danger zones organized by region
DANGER_ZONE_REGISTRY: Dict[str, DangerZoneDefinition] = {
    # ==========================================================================
    # ANTERIOR CIRCULATION / PTERIONAL
    # ==========================================================================
    "DZ_LENTICULOSTRIATE": DangerZoneDefinition(
        id="DZ_LENTICULOSTRIATE",
        name="Lenticulostriate Artery Zone",
        anatomical_location="Medial M1 segment, posterosuperior surface",
        boundaries=["M1 segment superiorly", "anterior perforated substance inferiorly",
                   "limen insulae laterally", "optic tract medially"],
        structures_at_risk=["lenticulostriate arteries", "medial lenticulostriate",
                           "lateral lenticulostriate", "recurrent artery of Heubner"],
        injury_consequence="Contralateral hemiparesis, internal capsule stroke",
        recognition_landmarks=["M1 segment", "anterior perforated substance",
                              "small perforating vessels on M1 superior surface"],
        avoidance_technique="Dissect on lateral/inferior M1 surface, never retract superiorly",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["pterional", "orbitozygomatic", "frontotemporal"],
    ),
    
    "DZ_OPTIC_APPARATUS": DangerZoneDefinition(
        id="DZ_OPTIC_APPARATUS",
        name="Optic Nerve/Chiasm Zone",
        anatomical_location="Suprasellar cistern, optic canal to chiasm",
        boundaries=["anterior clinoid anterolaterally", "tuberculum sellae anteriorly",
                   "pituitary stalk posteriorly", "ICA laterally"],
        structures_at_risk=["optic nerve", "optic chiasm", "ophthalmic artery",
                           "superior hypophyseal artery"],
        injury_consequence="Visual field deficit, blindness",
        recognition_landmarks=["optic nerve white color", "chiasm X-shape",
                              "falciform ligament", "optic canal"],
        avoidance_technique="Sharp dissection only, no cautery near optic structures",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["pterional", "subfrontal", "orbitozygomatic", 
                            "transsphenoidal", "extended transsphenoidal"],
    ),
    
    "DZ_ACHA": DangerZoneDefinition(
        id="DZ_ACHA",
        name="Anterior Choroidal Artery Zone",
        anatomical_location="Posterior ICA, proximal to PCoA origin",
        boundaries=["ICA bifurcation proximally", "choroidal fissure distally",
                   "uncus medially", "temporal horn laterally"],
        structures_at_risk=["anterior choroidal artery", "choroidal branches",
                           "optic tract"],
        injury_consequence="Hemiplegia, hemianopia, hemisensory loss (AChA syndrome)",
        recognition_landmarks=["small artery arising posterior to PCoA",
                              "courses along optic tract", "enters choroidal fissure"],
        avoidance_technique="Identify before ICA manipulation, preserve all branches",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["pterional", "orbitozygomatic"],
    ),
    
    # ==========================================================================
    # SKULL BASE / CAVERNOUS
    # ==========================================================================
    "DZ_CAVERNOUS_ICA": DangerZoneDefinition(
        id="DZ_CAVERNOUS_ICA",
        name="Cavernous ICA Zone",
        anatomical_location="Cavernous sinus, lateral sellar compartment",
        boundaries=["anterior clinoid anteriorly", "petrous apex posteriorly",
                   "sella medially", "V1/V2 laterally"],
        structures_at_risk=["cavernous ICA", "CN III", "CN IV", "CN VI",
                           "V1", "V2", "sympathetic plexus"],
        injury_consequence="Massive hemorrhage, cranial nerve palsy, Horner syndrome",
        recognition_landmarks=["ICA pulsation through dura", "CN VI below ICA",
                              "triangular configuration of lateral wall nerves"],
        avoidance_technique="Identify ICA position before dural opening, use Doppler",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["transsphenoidal", "extended transsphenoidal",
                            "transcavernous", "middle fossa"],
    ),
    
    "DZ_ABDUCENS": DangerZoneDefinition(
        id="DZ_ABDUCENS",
        name="Abducens Nerve Zone",
        anatomical_location="Dorello's canal to cavernous sinus",
        boundaries=["petrous apex posteriorly", "posterior clinoid anteriorly",
                   "clivus medially", "ICA laterally"],
        structures_at_risk=["CN VI", "inferior petrosal sinus"],
        injury_consequence="Lateral rectus palsy, diplopia",
        recognition_landmarks=["Dorello's canal", "Gruber's ligament",
                              "petrous apex", "nerve courses below ICA"],
        avoidance_technique="Identify petrosphenoid ligament, preserve inferior petrosal sinus",
        severity=DangerZoneSeverity.HIGH,
        relevant_approaches=["petrosal", "transpetrosal", "extended transsphenoidal",
                            "far lateral"],
    ),
    
    # ==========================================================================
    # POSTERIOR FOSSA / CPA
    # ==========================================================================
    "DZ_FACIAL_NERVE_CPA": DangerZoneDefinition(
        id="DZ_FACIAL_NERVE_CPA",
        name="Facial Nerve CPA Zone",
        anatomical_location="CPA cistern, IAM to brainstem",
        boundaries=["porus acusticus laterally", "brainstem medially",
                   "tentorium superiorly", "lower cranial nerves inferiorly"],
        structures_at_risk=["facial nerve", "nervus intermedius", 
                           "vestibulocochlear nerve", "labyrinthine artery"],
        injury_consequence="Facial paralysis (House-Brackmann), hearing loss",
        recognition_landmarks=["CN VII anterior to CN VIII", "facial nerve tumor indent",
                              "nerve of origin at brainstem"],
        avoidance_technique="Early identification at brainstem, sharp dissection only",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["retrosigmoid", "translabyrinthine", "middle fossa"],
    ),
    
    "DZ_PICA_LOOP": DangerZoneDefinition(
        id="DZ_PICA_LOOP",
        name="PICA Tonsillomedullary Zone",
        anatomical_location="Foramen magnum, around cerebellar tonsil",
        boundaries=["foramen magnum anteriorly", "tonsil medially",
                   "vertebral artery laterally", "lower medulla superiorly"],
        structures_at_risk=["PICA", "vertebral artery", "lower cranial nerves (IX-XII)",
                           "posterior spinal artery"],
        injury_consequence="Lateral medullary syndrome, aspiration, cardiovascular instability",
        recognition_landmarks=["PICA loop around tonsil", "vertebral artery V4",
                              "rootlets of CN XI", "olive landmark"],
        avoidance_technique="Follow PICA course, preserve all branches to brainstem",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["far lateral", "suboccipital", "transcondylar"],
    ),
    
    "DZ_BASILAR_PERFORATORS": DangerZoneDefinition(
        id="DZ_BASILAR_PERFORATORS",
        name="Basilar Perforator Zone",
        anatomical_location="Posterior surface of basilar artery",
        boundaries=["basilar bifurcation superiorly", "vertebrobasilar junction inferiorly",
                   "pontine surface posteriorly", "P1 segments laterally"],
        structures_at_risk=["pontine perforators", "thalamoperforators", 
                           "posterior thalamoperforating arteries"],
        injury_consequence="Brainstem stroke, locked-in syndrome, death",
        recognition_landmarks=["small perforators on basilar posterior surface",
                              "origin near P1 junction", "enter interpeduncular fossa"],
        avoidance_technique="Work anterior to basilar, never rotate/retract posteriorly",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["orbitozygomatic", "subtemporal", "petrosal"],
    ),
    
    # ==========================================================================
    # SUPRATENTORIAL - MIDLINE
    # ==========================================================================
    "DZ_PERICALLOSAL": DangerZoneDefinition(
        id="DZ_PERICALLOSAL",
        name="Pericallosal Artery Zone",
        anatomical_location="Interhemispheric fissure, along corpus callosum",
        boundaries=["genu anteriorly", "splenium posteriorly",
                   "cingulate gyrus laterally", "corpus callosum inferiorly"],
        structures_at_risk=["pericallosal artery", "callosomarginal artery",
                           "callosal branches"],
        injury_consequence="ACA territory stroke, SMA syndrome, leg weakness",
        recognition_landmarks=["paired pericallosal arteries", "cingulate sulcus",
                              "corpus callosum white matter"],
        avoidance_technique="Stay in interhemispheric plane, identify vessels early",
        severity=DangerZoneSeverity.HIGH,
        relevant_approaches=["interhemispheric", "transcallosal", "anterior interhemispheric"],
    ),
    
    "DZ_BRIDGING_VEINS": DangerZoneDefinition(
        id="DZ_BRIDGING_VEINS",
        name="Parasagittal Bridging Vein Zone",
        anatomical_location="Cortical surface to superior sagittal sinus",
        boundaries=["1-3 cm from midline laterally", "SSS medially",
                   "motor cortex region centrally"],
        structures_at_risk=["bridging veins", "vein of Trolard", "cortical veins",
                           "superior sagittal sinus"],
        injury_consequence="Venous infarction, hemorrhage, venous hypertension",
        recognition_landmarks=["blue venous structures", "entry point to SSS",
                              "cortical venous pattern"],
        avoidance_technique="Preserve all bridging veins, no retraction beyond vein tolerance",
        severity=DangerZoneSeverity.HIGH,
        relevant_approaches=["interhemispheric", "parasagittal", "convexity"],
    ),
    
    "DZ_VEIN_LABBE": DangerZoneDefinition(
        id="DZ_VEIN_LABBE",
        name="Vein of Labbé Zone",
        anatomical_location="Temporal lobe surface to transverse sinus",
        boundaries=["temporal lobe superiorly", "transverse sinus inferiorly",
                   "sylvian fissure anteriorly", "occipital lobe posteriorly"],
        structures_at_risk=["vein of Labbé", "inferior anastomotic vein",
                           "temporal cortical veins"],
        injury_consequence="Temporal lobe venous infarction, hemorrhage, aphasia (dominant)",
        recognition_landmarks=["large vein crossing temporal surface",
                              "drainage to transverse-sigmoid junction"],
        avoidance_technique="Identify early, limit temporal retraction, no sacrifice",
        severity=DangerZoneSeverity.CRITICAL,
        relevant_approaches=["subtemporal", "transsylvian", "orbitozygomatic"],
    ),
}


class DangerZoneRegistry:
    """
    Registry for querying danger zones by approach or anatomical region.
    """
    
    def __init__(self):
        self.zones = DANGER_ZONE_REGISTRY
    
    def get_zones_for_approach(self, approach: str) -> List[DangerZoneDefinition]:
        """Get all danger zones relevant to a surgical approach."""
        approach_lower = approach.lower()
        return [
            zone for zone in self.zones.values()
            if any(approach_lower in a.lower() for a in zone.relevant_approaches)
        ]
    
    def get_zone_by_id(self, zone_id: str) -> Optional[DangerZoneDefinition]:
        """Get a specific danger zone by ID."""
        return self.zones.get(zone_id)
    
    def get_zones_near_structure(self, structure: str) -> List[DangerZoneDefinition]:
        """Find danger zones that include a structure in their boundaries or at-risk list."""
        struct_lower = structure.lower()
        matching = []
        for zone in self.zones.values():
            all_structures = (
                zone.boundaries + 
                zone.structures_at_risk + 
                zone.recognition_landmarks
            )
            if any(struct_lower in s.lower() or s.lower() in struct_lower 
                   for s in all_structures):
                matching.append(zone)
        return matching
    
    def compute_danger_zone_relevance(
        self,
        image_landmarks: List[str],
        procedure_danger_zones: List[str]
    ) -> float:
        """
        Compute how relevant an image is to the procedure's danger zones.
        
        Uses semantic matching on landmarks vs danger zone structures.
        
        Args:
            image_landmarks: Landmarks visible in image
            procedure_danger_zones: DZ IDs referenced by current substep
            
        Returns:
            Relevance score 0.0 to 1.0
        """
        if not procedure_danger_zones:
            return 0.0
        
        total_score = 0.0
        
        for dz_id in procedure_danger_zones:
            zone = self.get_zone_by_id(dz_id)
            if not zone:
                continue
            
            # Check if any image landmarks match zone structures
            zone_structures = (
                zone.boundaries + 
                zone.structures_at_risk + 
                zone.recognition_landmarks
            )
            
            matched = False
            for img_landmark in image_landmarks:
                for zone_struct in zone_structures:
                    if (img_landmark.lower() in zone_struct.lower() or 
                        zone_struct.lower() in img_landmark.lower()):
                        matched = True
                        break
                if matched:
                    break
            
            if matched:
                # Weight by severity
                severity_weights = {
                    DangerZoneSeverity.CRITICAL: 1.0,
                    DangerZoneSeverity.HIGH: 0.8,
                    DangerZoneSeverity.MODERATE: 0.6,
                    DangerZoneSeverity.LOW: 0.4,
                }
                total_score += severity_weights.get(zone.severity, 0.5)
        
        return min(1.0, total_score / len(procedure_danger_zones))


# =============================================================================
# PART 3: PROCEDURE-SPECIFIC WEIGHTING
# =============================================================================

@dataclass
class ProcedureWeightProfile:
    """Weight adjustments for a specific procedure type."""
    procedure_type: str
    landmark_weight_boost: float = 0.0      # Add to landmark_overlap weight
    semantic_weight_boost: float = 0.0      # Add to semantic_similarity weight
    danger_zone_weight_boost: float = 0.0   # Add to danger_zone weight
    phase_weight_boost: float = 0.0         # Add to phase_relevance weight
    
    # Critical landmarks for this procedure (boost matching)
    critical_landmarks: List[str] = field(default_factory=list)
    # Must-show structures
    mandatory_structures: List[str] = field(default_factory=list)


PROCEDURE_WEIGHT_PROFILES: Dict[str, ProcedureWeightProfile] = {
    # Pterional / MCA Aneurysm
    "pterional": ProcedureWeightProfile(
        procedure_type="pterional",
        landmark_weight_boost=0.05,
        danger_zone_weight_boost=0.03,
        critical_landmarks=["sylvian fissure", "MCA", "M1", "M2", "ICA",
                           "optic nerve", "anterior clinoid", "temporal lobe"],
        mandatory_structures=["sylvian fissure", "MCA bifurcation"],
    ),
    
    # Transsphenoidal / Pituitary
    "transsphenoidal": ProcedureWeightProfile(
        procedure_type="transsphenoidal",
        landmark_weight_boost=0.05,
        semantic_weight_boost=0.03,
        critical_landmarks=["sella", "sphenoid sinus", "pituitary", "cavernous sinus",
                           "optic chiasm", "ICA", "clivus", "tuberculum"],
        mandatory_structures=["sella turcica", "pituitary gland"],
    ),
    
    # Retrosigmoid / CPA
    "retrosigmoid": ProcedureWeightProfile(
        procedure_type="retrosigmoid",
        landmark_weight_boost=0.05,
        danger_zone_weight_boost=0.05,
        critical_landmarks=["CPA", "facial nerve", "vestibulocochlear nerve", "IAM",
                           "trigeminal nerve", "AICA", "sigmoid sinus", "petrosal vein"],
        mandatory_structures=["cerebellopontine angle", "CN VII", "CN VIII"],
    ),
    
    # Far Lateral / Foramen Magnum
    "far_lateral": ProcedureWeightProfile(
        procedure_type="far_lateral",
        landmark_weight_boost=0.05,
        danger_zone_weight_boost=0.05,
        critical_landmarks=["foramen magnum", "vertebral artery", "PICA", "occipital condyle",
                           "hypoglossal canal", "lower cranial nerves", "C1 lateral mass"],
        mandatory_structures=["vertebral artery", "foramen magnum"],
    ),
    
    # Orbitozygomatic / Basilar
    "orbitozygomatic": ProcedureWeightProfile(
        procedure_type="orbitozygomatic",
        landmark_weight_boost=0.03,
        danger_zone_weight_boost=0.05,
        phase_weight_boost=0.02,
        critical_landmarks=["basilar apex", "PCA", "SCA", "oculomotor nerve", 
                           "tentorial edge", "posterior clinoid", "interpeduncular cistern"],
        mandatory_structures=["basilar artery", "oculomotor nerve"],
    ),
    
    # Interhemispheric / ACA/Corpus Callosum
    "interhemispheric": ProcedureWeightProfile(
        procedure_type="interhemispheric",
        landmark_weight_boost=0.03,
        danger_zone_weight_boost=0.05,
        critical_landmarks=["interhemispheric fissure", "falx", "pericallosal artery",
                           "callosomarginal artery", "corpus callosum", "cingulate gyrus",
                           "bridging veins", "SSS"],
        mandatory_structures=["interhemispheric fissure", "pericallosal artery"],
    ),
    
    # Subtemporal / Middle Fossa
    "subtemporal": ProcedureWeightProfile(
        procedure_type="subtemporal",
        landmark_weight_boost=0.03,
        danger_zone_weight_boost=0.05,
        critical_landmarks=["temporal lobe", "tentorial edge", "vein of Labbe",
                           "PCA", "SCA", "trochlear nerve", "ambient cistern"],
        mandatory_structures=["temporal lobe", "tentorial edge"],
    ),
}


class ProcedureWeightAdjuster:
    """
    Adjusts matching weights based on procedure type.
    """
    
    def __init__(self):
        self.profiles = PROCEDURE_WEIGHT_PROFILES
    
    def get_profile(self, procedure_type: str) -> Optional[ProcedureWeightProfile]:
        """Get weight profile for a procedure type."""
        # Try exact match
        if procedure_type.lower() in self.profiles:
            return self.profiles[procedure_type.lower()]
        
        # Try partial match
        for key, profile in self.profiles.items():
            if key in procedure_type.lower() or procedure_type.lower() in key:
                return profile
        
        return None
    
    def adjust_weights(
        self,
        base_weights: Dict[str, float],
        procedure_type: str
    ) -> Dict[str, float]:
        """
        Adjust base weights for a specific procedure type.
        
        Args:
            base_weights: Default matching weights
            procedure_type: Type of surgical procedure
            
        Returns:
            Adjusted weights (normalized to sum to 1.0)
        """
        profile = self.get_profile(procedure_type)
        
        if not profile:
            return base_weights
        
        adjusted = base_weights.copy()
        
        # Apply boosts
        if "landmark_overlap" in adjusted:
            adjusted["landmark_overlap"] += profile.landmark_weight_boost
        if "semantic_similarity" in adjusted:
            adjusted["semantic_similarity"] += profile.semantic_weight_boost
        if "danger_zone_relevance" in adjusted:
            adjusted["danger_zone_relevance"] += profile.danger_zone_weight_boost
        if "phase_relevance" in adjusted:
            adjusted["phase_relevance"] += profile.phase_weight_boost
        
        # Normalize to 1.0
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}
        
        return adjusted
    
    def get_landmark_priority(
        self,
        landmarks: List[str],
        procedure_type: str
    ) -> List[Tuple[str, float]]:
        """
        Prioritize landmarks by importance to the procedure.
        
        Returns list of (landmark, priority_score) tuples.
        """
        profile = self.get_profile(procedure_type)
        
        if not profile:
            return [(lm, 1.0) for lm in landmarks]
        
        prioritized = []
        for landmark in landmarks:
            lm_lower = landmark.lower()
            
            # Check if mandatory
            is_mandatory = any(
                lm_lower in m.lower() or m.lower() in lm_lower
                for m in profile.mandatory_structures
            )
            
            # Check if critical
            is_critical = any(
                lm_lower in c.lower() or c.lower() in lm_lower
                for c in profile.critical_landmarks
            )
            
            if is_mandatory:
                priority = 1.5  # 50% boost
            elif is_critical:
                priority = 1.2  # 20% boost
            else:
                priority = 1.0
            
            prioritized.append((landmark, priority))
        
        return prioritized


# =============================================================================
# INTEGRATION HELPER
# =============================================================================

def create_enhanced_scorer(
    procedure_type: Optional[str] = None
) -> Tuple[SemanticInstrumentMatcher, DangerZoneRegistry, ProcedureWeightAdjuster]:
    """
    Factory function to create all enhancement components.
    
    Usage:
        instrument_matcher, dz_registry, weight_adjuster = create_enhanced_scorer("pterional")
    """
    return (
        SemanticInstrumentMatcher(),
        DangerZoneRegistry(),
        ProcedureWeightAdjuster(),
    )


# =============================================================================
# CLI TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("IMPECCABLE MATCHER ENHANCEMENTS - TEST SUITE")
    print("=" * 70)
    
    # Test 1: Instrument Matching
    print("\n[1] INSTRUMENT SEMANTIC MATCHING")
    print("-" * 50)
    
    inst_matcher = SemanticInstrumentMatcher()
    
    test_pairs = [
        ("bipolar forceps", "Malis bipolar"),
        ("CUSA", "ultrasonic aspirator"),
        ("Frazier suction", "7 French"),
        ("aneurysm clip", "Sugita clip"),
        ("microscissors", "Yasargil scissors"),
    ]
    
    for t1, t2 in test_pairs:
        sim = inst_matcher.compute_similarity(t1, t2)
        print(f"  {t1:20} ↔ {t2:20} : {sim:.2f}")
    
    # Test 2: Danger Zone Registry
    print("\n[2] DANGER ZONE REGISTRY")
    print("-" * 50)
    
    dz_registry = DangerZoneRegistry()
    
    approaches = ["pterional", "retrosigmoid", "far lateral"]
    for approach in approaches:
        zones = dz_registry.get_zones_for_approach(approach)
        print(f"\n  {approach.upper()} approach danger zones:")
        for z in zones:
            print(f"    - [{z.severity.value:8}] {z.name}")
    
    # Test 3: Procedure Weight Adjustment
    print("\n[3] PROCEDURE-SPECIFIC WEIGHTING")
    print("-" * 50)
    
    base_weights = {
        "semantic_similarity": 0.22,
        "landmark_overlap": 0.17,
        "danger_zone_relevance": 0.13,
        "source_credibility": 0.13,
        "image_quality": 0.10,
        "instrument_visibility": 0.08,
        "is_3d_bonus": 0.05,
        "phase_relevance": 0.12,
    }
    
    adjuster = ProcedureWeightAdjuster()
    
    for proc in ["pterional", "retrosigmoid", "transsphenoidal"]:
        adjusted = adjuster.adjust_weights(base_weights, proc)
        print(f"\n  {proc.upper()}:")
        print(f"    landmark_overlap: {base_weights['landmark_overlap']:.2f} → {adjusted['landmark_overlap']:.2f}")
        print(f"    danger_zone:      {base_weights['danger_zone_relevance']:.2f} → {adjusted['danger_zone_relevance']:.2f}")
