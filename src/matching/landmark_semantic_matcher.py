"""
Semantic Landmark Matcher for Neurosurgical Image Matching

Replaces lexical landmark overlap with embedding-based semantic similarity.
Handles anatomical synonyms, related structures, and hierarchical relationships.

Key Features:
1. Curated neurosurgical anatomy ontology with synonyms
2. BiomedCLIP text embeddings for semantic similarity
3. Hierarchical scoring (same structure > related > distant)
4. Pre-computed embeddings for fast matching
5. Extended ontology from Master Index (2,632 terms) and patterns_expansion.yaml

Usage:
    matcher = SemanticLandmarkMatcher(indexer)
    
    # One-time: build ontology embeddings
    await matcher.build_ontology_index()
    
    # Per-substep: compute semantic overlap
    score = matcher.compute_landmark_similarity(
        target_landmarks=["sylvian fissure", "MCA bifurcation"],
        image_landmarks=["lateral sulcus", "middle cerebral artery"]
    )
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from pathlib import Path
import json

import numpy as np

# Import expanded ontology
try:
    from ontology_expansion import (
        ABBREVIATION_MAP, 
        LITERATURE_SYNONYMS,
        SKULL_BASE_SUBREGIONS,
        SKULL_BASE_TRIANGLES,
        INSTRUMENT_SYNONYMS,
        normalize_term,
        find_synonyms as find_expanded_synonyms,
        are_related_structures as expanded_are_related,
    )
    EXPANDED_ONTOLOGY_AVAILABLE = True
except ImportError:
    EXPANDED_ONTOLOGY_AVAILABLE = False
    ABBREVIATION_MAP = {}
    LITERATURE_SYNONYMS = {}

logger = logging.getLogger(__name__)


# =============================================================================
# NEUROSURGICAL ANATOMY ONTOLOGY
# =============================================================================

@dataclass
class AnatomicalEntity:
    """Single anatomical structure with synonyms and relationships."""
    canonical_name: str
    synonyms: List[str] = field(default_factory=list)
    abbreviations: List[str] = field(default_factory=list)
    related_structures: List[str] = field(default_factory=list)  # Nearby/associated
    parent_region: Optional[str] = None  # Hierarchical parent
    clinical_variants: List[str] = field(default_factory=list)  # e.g., "aneurysmal MCA"
    
    def all_terms(self) -> List[str]:
        """Return all searchable terms for this entity."""
        terms = [self.canonical_name]
        terms.extend(self.synonyms)
        terms.extend(self.abbreviations)
        terms.extend(self.clinical_variants)
        return terms


# Comprehensive neurosurgical anatomy ontology
# Organized by surgical corridor and region

NEUROSURGICAL_ONTOLOGY: Dict[str, AnatomicalEntity] = {}

def _build_ontology():
    """Build the neurosurgical anatomy ontology."""
    
    entities = [
        # =========================================================================
        # CEREBRAL FISSURES AND SULCI
        # =========================================================================
        AnatomicalEntity(
            canonical_name="sylvian fissure",
            synonyms=["lateral sulcus", "lateral fissure", "sylvian cistern", 
                      "insular cistern", "fissure of Sylvius"],
            abbreviations=["SF"],
            related_structures=["insula", "MCA", "temporal operculum", "frontal operculum",
                               "pars opercularis", "pars triangularis"],
            parent_region="lateral cerebral surface",
        ),
        AnatomicalEntity(
            canonical_name="central sulcus",
            synonyms=["rolandic fissure", "fissure of Rolando", "central fissure"],
            abbreviations=["CS"],
            related_structures=["precentral gyrus", "postcentral gyrus", "motor cortex",
                               "sensory cortex", "hand knob"],
            parent_region="cerebral convexity",
        ),
        AnatomicalEntity(
            canonical_name="interhemispheric fissure",
            synonyms=["longitudinal fissure", "sagittal fissure", "midline fissure",
                      "interhemispheric cistern", "callosal cistern"],
            abbreviations=["IHF"],
            related_structures=["corpus callosum", "falx cerebri", "pericallosal artery",
                               "cingulate gyrus", "ACA"],
            parent_region="midline structures",
        ),
        AnatomicalEntity(
            canonical_name="calcarine sulcus",
            synonyms=["calcarine fissure", "calcarine cortex"],
            related_structures=["visual cortex", "primary visual area", "cuneus", 
                               "lingual gyrus", "PCA"],
            parent_region="occipital lobe",
        ),
        
        # =========================================================================
        # VASCULAR - ANTERIOR CIRCULATION
        # =========================================================================
        AnatomicalEntity(
            canonical_name="middle cerebral artery",
            synonyms=["MCA trunk", "M1 segment", "sphenoidal segment"],
            abbreviations=["MCA", "M1", "M2", "M3", "M4"],
            related_structures=["sylvian fissure", "lenticulostriate arteries", 
                               "insula", "temporal branches", "frontal branches"],
            parent_region="anterior circulation",
            clinical_variants=["MCA aneurysm", "MCA bifurcation aneurysm", 
                              "MCA trifurcation", "early bifurcation"],
        ),
        AnatomicalEntity(
            canonical_name="MCA bifurcation",
            synonyms=["middle cerebral artery bifurcation", "M1-M2 junction",
                      "MCA division", "MCA genu"],
            abbreviations=["MCA bif"],
            related_structures=["M1 segment", "M2 trunks", "sylvian fissure",
                               "temporal M2", "frontal M2"],
            parent_region="middle cerebral artery",
            clinical_variants=["MCA bifurcation aneurysm", "wide-neck MCA aneurysm"],
        ),
        AnatomicalEntity(
            canonical_name="anterior cerebral artery",
            synonyms=["ACA", "A1 segment", "A2 segment", "pericallosal artery"],
            abbreviations=["ACA", "A1", "A2", "A3"],
            related_structures=["anterior communicating artery", "recurrent artery of Heubner",
                               "gyrus rectus", "interhemispheric fissure"],
            parent_region="anterior circulation",
            clinical_variants=["ACoA aneurysm", "DACA aneurysm", "A1 hypoplasia"],
        ),
        AnatomicalEntity(
            canonical_name="anterior communicating artery",
            synonyms=["ACoA", "anterior communicating artery complex", "ACoA complex"],
            abbreviations=["ACoA", "ACom"],
            related_structures=["A1 segment", "A2 segment", "gyrus rectus", 
                               "lamina terminalis", "optic chiasm"],
            parent_region="anterior circulation",
            clinical_variants=["ACoA aneurysm", "ruptured ACoA"],
        ),
        AnatomicalEntity(
            canonical_name="internal carotid artery",
            synonyms=["ICA", "supraclinoid ICA", "cavernous ICA", "petrous ICA"],
            abbreviations=["ICA"],
            related_structures=["ophthalmic artery", "posterior communicating artery",
                               "anterior choroidal artery", "cavernous sinus", "clinoid process"],
            parent_region="anterior circulation",
            clinical_variants=["ICA aneurysm", "paraclinoid aneurysm", "cavernous ICA aneurysm"],
        ),
        AnatomicalEntity(
            canonical_name="posterior communicating artery",
            synonyms=["PCoA", "PComm"],
            abbreviations=["PCoA", "PCom", "PComA"],
            related_structures=["ICA", "PCA", "oculomotor nerve", "uncus",
                               "anterior choroidal artery"],
            parent_region="circle of Willis",
            clinical_variants=["PCoA aneurysm", "fetal PCA"],
        ),
        AnatomicalEntity(
            canonical_name="lenticulostriate arteries",
            synonyms=["lateral lenticulostriate", "medial lenticulostriate",
                      "striate arteries", "perforating arteries"],
            abbreviations=["LSA"],
            related_structures=["M1 segment", "basal ganglia", "internal capsule",
                               "putamen", "caudate nucleus"],
            parent_region="middle cerebral artery",
        ),
        
        # =========================================================================
        # VASCULAR - POSTERIOR CIRCULATION
        # =========================================================================
        AnatomicalEntity(
            canonical_name="basilar artery",
            synonyms=["BA", "basilar trunk"],
            abbreviations=["BA"],
            related_structures=["vertebral artery", "SCA", "AICA", "PCA",
                               "pontine perforators", "clivus"],
            parent_region="posterior circulation",
            clinical_variants=["basilar tip aneurysm", "basilar trunk aneurysm"],
        ),
        AnatomicalEntity(
            canonical_name="posterior cerebral artery",
            synonyms=["PCA", "P1 segment", "P2 segment"],
            abbreviations=["PCA", "P1", "P2", "P3"],
            related_structures=["posterior communicating artery", "basilar tip",
                               "temporal branches", "occipital branches", "thalamoperforators"],
            parent_region="posterior circulation",
            clinical_variants=["PCA aneurysm", "fetal PCA"],
        ),
        AnatomicalEntity(
            canonical_name="superior cerebellar artery",
            synonyms=["SCA"],
            abbreviations=["SCA"],
            related_structures=["basilar artery", "trochlear nerve", "tentorial edge",
                               "cerebellar hemisphere", "superior vermis"],
            parent_region="posterior circulation",
            clinical_variants=["SCA aneurysm"],
        ),
        AnatomicalEntity(
            canonical_name="posterior inferior cerebellar artery",
            synonyms=["PICA"],
            abbreviations=["PICA"],
            related_structures=["vertebral artery", "lower cranial nerves", 
                               "cerebellar tonsil", "foramen magnum"],
            parent_region="posterior circulation",
            clinical_variants=["PICA aneurysm", "VA-PICA aneurysm"],
        ),
        
        # =========================================================================
        # SKULL BASE - ANTERIOR
        # =========================================================================
        AnatomicalEntity(
            canonical_name="anterior clinoid process",
            synonyms=["ACP", "anterior clinoid", "clinoid process"],
            abbreviations=["ACP"],
            related_structures=["optic nerve", "optic strut", "ICA", 
                               "superior orbital fissure", "cavernous sinus"],
            parent_region="sphenoid bone",
        ),
        AnatomicalEntity(
            canonical_name="optic nerve",
            synonyms=["CN II", "second cranial nerve", "optic nerve sheath"],
            abbreviations=["ON", "CN II"],
            related_structures=["optic canal", "optic chiasm", "ophthalmic artery",
                               "anterior clinoid process", "falciform ligament"],
            parent_region="anterior visual pathway",
        ),
        AnatomicalEntity(
            canonical_name="optic chiasm",
            synonyms=["chiasm", "optic decussation"],
            related_structures=["optic nerve", "optic tract", "pituitary stalk",
                               "lamina terminalis", "ACoA complex"],
            parent_region="anterior visual pathway",
        ),
        AnatomicalEntity(
            canonical_name="planum sphenoidale",
            synonyms=["planum", "sphenoidal planum", "jugum sphenoidale"],
            related_structures=["tuberculum sellae", "cribriform plate", 
                               "olfactory groove", "chiasmatic sulcus"],
            parent_region="anterior skull base",
        ),
        AnatomicalEntity(
            canonical_name="tuberculum sellae",
            synonyms=["tuberculum", "sellar tubercle"],
            related_structures=["planum sphenoidale", "chiasmatic sulcus",
                               "optic chiasm", "pituitary gland"],
            parent_region="sella turcica",
        ),
        
        # =========================================================================
        # SKULL BASE - MIDDLE
        # =========================================================================
        AnatomicalEntity(
            canonical_name="cavernous sinus",
            synonyms=["CS", "parasellar region"],
            abbreviations=["CS"],
            related_structures=["ICA", "oculomotor nerve", "trochlear nerve",
                               "abducens nerve", "trigeminal ganglion", "V1", "V2"],
            parent_region="middle cranial fossa",
        ),
        AnatomicalEntity(
            canonical_name="superior orbital fissure",
            synonyms=["SOF"],
            abbreviations=["SOF"],
            related_structures=["oculomotor nerve", "trochlear nerve", "abducens nerve",
                               "ophthalmic nerve", "superior ophthalmic vein"],
            parent_region="orbital apex",
        ),
        AnatomicalEntity(
            canonical_name="foramen ovale",
            synonyms=["FO"],
            related_structures=["V3", "mandibular nerve", "middle meningeal artery",
                               "Meckel's cave", "trigeminal ganglion"],
            parent_region="middle cranial fossa",
        ),
        AnatomicalEntity(
            canonical_name="foramen rotundum",
            synonyms=["FR"],
            related_structures=["V2", "maxillary nerve", "pterygopalatine fossa"],
            parent_region="middle cranial fossa",
        ),
        
        # =========================================================================
        # SKULL BASE - POSTERIOR
        # =========================================================================
        AnatomicalEntity(
            canonical_name="foramen magnum",
            synonyms=["FM", "great foramen"],
            abbreviations=["FM"],
            related_structures=["vertebral artery", "spinal cord", "cerebellar tonsil",
                               "C1 lateral mass", "occipital condyle"],
            parent_region="posterior skull base",
        ),
        AnatomicalEntity(
            canonical_name="jugular foramen",
            synonyms=["JF"],
            abbreviations=["JF"],
            related_structures=["sigmoid sinus", "jugular bulb", "CN IX", "CN X", "CN XI",
                               "inferior petrosal sinus"],
            parent_region="posterior skull base",
        ),
        AnatomicalEntity(
            canonical_name="internal acoustic meatus",
            synonyms=["IAM", "internal auditory canal", "IAC", "porus acusticus"],
            abbreviations=["IAM", "IAC"],
            related_structures=["facial nerve", "vestibulocochlear nerve", 
                               "labyrinthine artery", "vestibule"],
            parent_region="petrous temporal bone",
        ),
        
        # =========================================================================
        # CRANIAL NERVES
        # =========================================================================
        AnatomicalEntity(
            canonical_name="oculomotor nerve",
            synonyms=["CN III", "third nerve", "third cranial nerve"],
            abbreviations=["CN III", "III"],
            related_structures=["posterior communicating artery", "interpeduncular cistern",
                               "cavernous sinus", "superior orbital fissure", "red nucleus"],
            parent_region="midbrain",
        ),
        AnatomicalEntity(
            canonical_name="trochlear nerve",
            synonyms=["CN IV", "fourth nerve", "fourth cranial nerve"],
            abbreviations=["CN IV", "IV"],
            related_structures=["superior cerebellar artery", "tentorial edge",
                               "cavernous sinus", "superior orbital fissure"],
            parent_region="midbrain",
        ),
        AnatomicalEntity(
            canonical_name="trigeminal nerve",
            synonyms=["CN V", "fifth nerve", "fifth cranial nerve"],
            abbreviations=["CN V", "V"],
            related_structures=["Meckel's cave", "trigeminal ganglion", "pons",
                               "V1", "V2", "V3"],
            parent_region="pons",
        ),
        AnatomicalEntity(
            canonical_name="abducens nerve",
            synonyms=["CN VI", "sixth nerve", "sixth cranial nerve"],
            abbreviations=["CN VI", "VI"],
            related_structures=["Dorello's canal", "cavernous sinus", "petrous apex",
                               "clivus", "lateral rectus"],
            parent_region="pontomedullary junction",
        ),
        AnatomicalEntity(
            canonical_name="facial nerve",
            synonyms=["CN VII", "seventh nerve", "seventh cranial nerve"],
            abbreviations=["CN VII", "VII"],
            related_structures=["internal acoustic meatus", "geniculate ganglion",
                               "vestibulocochlear nerve", "parotid gland"],
            parent_region="pontomedullary junction",
            clinical_variants=["facial nerve schwannoma", "Bell's palsy"],
        ),
        AnatomicalEntity(
            canonical_name="vestibulocochlear nerve",
            synonyms=["CN VIII", "eighth nerve", "acoustic nerve", "statoacoustic nerve"],
            abbreviations=["CN VIII", "VIII"],
            related_structures=["internal acoustic meatus", "cochlea", "vestibule",
                               "facial nerve", "CPA"],
            parent_region="pontomedullary junction",
            clinical_variants=["vestibular schwannoma", "acoustic neuroma"],
        ),
        
        # =========================================================================
        # DURAL STRUCTURES
        # =========================================================================
        AnatomicalEntity(
            canonical_name="falx cerebri",
            synonyms=["falx", "cerebral falx"],
            related_structures=["superior sagittal sinus", "inferior sagittal sinus",
                               "interhemispheric fissure", "crista galli"],
            parent_region="dural folds",
        ),
        AnatomicalEntity(
            canonical_name="tentorium cerebelli",
            synonyms=["tentorium", "tentorial incisura", "tentorial notch"],
            related_structures=["straight sinus", "transverse sinus", "tentorial edge",
                               "incisura", "midbrain", "PCA", "SCA"],
            parent_region="dural folds",
        ),
        AnatomicalEntity(
            canonical_name="tentorial edge",
            synonyms=["tentorial incisura", "free edge of tentorium", "incisural edge"],
            related_structures=["trochlear nerve", "PCA", "SCA", "oculomotor nerve",
                               "uncus", "ambient cistern"],
            parent_region="tentorium cerebelli",
        ),
        
        # =========================================================================
        # VENOUS SINUSES
        # =========================================================================
        AnatomicalEntity(
            canonical_name="superior sagittal sinus",
            synonyms=["SSS", "sagittal sinus"],
            abbreviations=["SSS"],
            related_structures=["falx cerebri", "arachnoid granulations",
                               "bridging veins", "parasagittal cortex"],
            parent_region="dural venous sinuses",
        ),
        AnatomicalEntity(
            canonical_name="transverse sinus",
            synonyms=["TS", "lateral sinus"],
            abbreviations=["TS"],
            related_structures=["sigmoid sinus", "torcular herophili", 
                               "tentorium", "asterion"],
            parent_region="dural venous sinuses",
        ),
        AnatomicalEntity(
            canonical_name="sigmoid sinus",
            synonyms=["SS"],
            abbreviations=["SS"],
            related_structures=["transverse sinus", "jugular bulb", "mastoid",
                               "jugular foramen"],
            parent_region="dural venous sinuses",
        ),
        AnatomicalEntity(
            canonical_name="vein of Labbé",
            synonyms=["inferior anastomotic vein", "Labbé vein", "Labbe vein"],
            related_structures=["transverse sinus", "temporal lobe", 
                               "superficial middle cerebral vein"],
            parent_region="cerebral veins",
        ),
        AnatomicalEntity(
            canonical_name="vein of Trolard",
            synonyms=["superior anastomotic vein", "Trolard vein"],
            related_structures=["superior sagittal sinus", "superficial middle cerebral vein",
                               "parietal cortex"],
            parent_region="cerebral veins",
        ),
        
        # =========================================================================
        # SURGICAL CORRIDORS - PTERIONAL
        # =========================================================================
        AnatomicalEntity(
            canonical_name="pterion",
            synonyms=["pterional region", "pterional point"],
            related_structures=["sphenoid wing", "frontal bone", "parietal bone",
                               "temporal bone", "MCA", "anterior temporal artery"],
            parent_region="lateral skull",
        ),
        AnatomicalEntity(
            canonical_name="sphenoid wing",
            synonyms=["greater wing of sphenoid", "lesser wing of sphenoid",
                      "sphenoid ridge", "sphenoidal ridge"],
            related_structures=["pterion", "sylvian fissure", "frontal lobe",
                               "temporal lobe", "superior orbital fissure"],
            parent_region="sphenoid bone",
        ),
        AnatomicalEntity(
            canonical_name="frontal operculum",
            synonyms=["frontal opercula", "opercular part"],
            related_structures=["sylvian fissure", "pars triangularis", "pars opercularis",
                               "Broca's area", "inferior frontal gyrus"],
            parent_region="frontal lobe",
        ),
        AnatomicalEntity(
            canonical_name="temporal operculum",
            synonyms=["temporal opercula"],
            related_structures=["sylvian fissure", "insula", "superior temporal gyrus",
                               "Heschl's gyrus", "transverse temporal gyrus"],
            parent_region="temporal lobe",
        ),
        AnatomicalEntity(
            canonical_name="insula",
            synonyms=["insular cortex", "island of Reil", "insular lobe"],
            related_structures=["sylvian fissure", "MCA", "limen insulae",
                               "extreme capsule", "claustrum"],
            parent_region="deep cerebral structures",
        ),
        
        # =========================================================================
        # SURGICAL CORRIDORS - INTERHEMISPHERIC
        # =========================================================================
        AnatomicalEntity(
            canonical_name="corpus callosum",
            synonyms=["CC", "callosal body"],
            abbreviations=["CC"],
            related_structures=["genu", "rostrum", "body", "splenium",
                               "pericallosal artery", "cingulate gyrus"],
            parent_region="midline structures",
        ),
        AnatomicalEntity(
            canonical_name="cingulate gyrus",
            synonyms=["cingulum", "cingulate cortex"],
            related_structures=["corpus callosum", "pericallosal artery",
                               "callosomarginal artery", "supplementary motor area"],
            parent_region="limbic lobe",
        ),
        AnatomicalEntity(
            canonical_name="lamina terminalis",
            synonyms=["terminal lamina", "lamina terminalis cistern"],
            related_structures=["anterior commissure", "optic chiasm", "ACoA",
                               "third ventricle", "hypothalamus"],
            parent_region="midline structures",
        ),
        
        # =========================================================================
        # SURGICAL CORRIDORS - POSTERIOR FOSSA
        # =========================================================================
        AnatomicalEntity(
            canonical_name="cerebellopontine angle",
            synonyms=["CPA", "CP angle", "cerebellopontine cistern"],
            abbreviations=["CPA"],
            related_structures=["facial nerve", "vestibulocochlear nerve", 
                               "trigeminal nerve", "AICA", "petrosal vein",
                               "flocculus", "choroid plexus"],
            parent_region="posterior fossa",
            clinical_variants=["CPA tumor", "vestibular schwannoma", "meningioma"],
        ),
        AnatomicalEntity(
            canonical_name="cerebellomedullary cistern",
            synonyms=["cisterna magna", "magna cistern"],
            related_structures=["foramen magnum", "cerebellar tonsil", "PICA",
                               "vertebral artery", "posterior arch of C1"],
            parent_region="posterior fossa",
        ),
        AnatomicalEntity(
            canonical_name="fourth ventricle",
            synonyms=["4th ventricle", "IV ventricle"],
            abbreviations=["4V"],
            related_structures=["cerebral aqueduct", "foramen of Magendie",
                               "foramen of Luschka", "floor of fourth ventricle",
                               "obex", "area postrema"],
            parent_region="posterior fossa",
        ),
        
        # =========================================================================
        # DEEP STRUCTURES
        # =========================================================================
        AnatomicalEntity(
            canonical_name="basal ganglia",
            synonyms=["striatum", "lentiform nucleus", "striatopallidal complex"],
            related_structures=["putamen", "globus pallidus", "caudate nucleus",
                               "internal capsule", "lenticulostriate arteries"],
            parent_region="deep gray matter",
        ),
        AnatomicalEntity(
            canonical_name="internal capsule",
            synonyms=["IC", "anterior limb", "posterior limb", "genu of IC"],
            abbreviations=["IC", "ALIC", "PLIC"],
            related_structures=["basal ganglia", "thalamus", "corona radiata",
                               "lenticulostriate arteries", "corticospinal tract"],
            parent_region="white matter tracts",
        ),
        AnatomicalEntity(
            canonical_name="thalamus",
            synonyms=["dorsal thalamus"],
            related_structures=["internal capsule", "third ventricle", 
                               "thalamoperforators", "pulvinar", "lateral geniculate"],
            parent_region="diencephalon",
        ),
        
        # =========================================================================
        # VENTRICULAR SYSTEM
        # =========================================================================
        AnatomicalEntity(
            canonical_name="lateral ventricle",
            synonyms=["LV", "frontal horn", "temporal horn", "atrium", "trigone"],
            abbreviations=["LV"],
            related_structures=["choroid plexus", "foramen of Monro", "septum pellucidum",
                               "corpus callosum", "caudate nucleus"],
            parent_region="ventricular system",
        ),
        AnatomicalEntity(
            canonical_name="third ventricle",
            synonyms=["3V", "third ventricle floor", "third ventricle roof"],
            abbreviations=["3V"],
            related_structures=["foramen of Monro", "cerebral aqueduct", "hypothalamus",
                               "thalamus", "pineal gland", "massa intermedia"],
            parent_region="ventricular system",
        ),
        AnatomicalEntity(
            canonical_name="foramen of Monro",
            synonyms=["interventricular foramen", "Monro foramen"],
            abbreviations=["FM"],
            related_structures=["lateral ventricle", "third ventricle", "fornix",
                               "thalamostriate vein", "septal vein", "choroid plexus"],
            parent_region="ventricular system",
        ),
        
        # =========================================================================
        # BRAINSTEM
        # =========================================================================
        AnatomicalEntity(
            canonical_name="midbrain",
            synonyms=["mesencephalon", "cerebral peduncle", "tectum", "tegmentum"],
            related_structures=["substantia nigra", "red nucleus", "cerebral aqueduct",
                               "superior colliculus", "inferior colliculus", "oculomotor nerve"],
            parent_region="brainstem",
        ),
        AnatomicalEntity(
            canonical_name="pons",
            synonyms=["pontine tegmentum", "basis pontis"],
            related_structures=["basilar artery", "middle cerebellar peduncle",
                               "trigeminal nerve", "abducens nerve", "facial nerve"],
            parent_region="brainstem",
        ),
        AnatomicalEntity(
            canonical_name="medulla oblongata",
            synonyms=["medulla", "bulb"],
            related_structures=["pyramid", "olive", "gracile tubercle", 
                               "hypoglossal nerve", "vagus nerve", "PICA"],
            parent_region="brainstem",
        ),
    ]
    
    # Build lookup dictionary
    for entity in entities:
        # Index by canonical name
        NEUROSURGICAL_ONTOLOGY[entity.canonical_name.lower()] = entity
        
        # Index by synonyms
        for synonym in entity.synonyms:
            NEUROSURGICAL_ONTOLOGY[synonym.lower()] = entity
        
        # Index by abbreviations
        for abbrev in entity.abbreviations:
            NEUROSURGICAL_ONTOLOGY[abbrev.lower()] = entity

# Initialize ontology at module load
_build_ontology()


# =============================================================================
# SEMANTIC LANDMARK MATCHER
# =============================================================================

@dataclass
class LandmarkMatchResult:
    """Result of semantic landmark matching."""
    target_landmark: str
    best_match: Optional[str] = None
    similarity_score: float = 0.0
    match_type: str = "none"  # "exact", "synonym", "semantic", "related", "none"
    canonical_entity: Optional[str] = None


class SemanticLandmarkMatcher:
    """
    Semantic landmark matching using BiomedCLIP embeddings.
    
    Matching hierarchy:
    1. Exact match (1.0)
    2. Known synonym (0.95)
    3. High semantic similarity > 0.85 (scaled) [requires BiomedCLIP]
    4. Related structure (0.6)
    5. Moderate semantic similarity 0.5-0.85 (scaled) [requires BiomedCLIP]
    6. No match (0.0)
    
    Can operate in ontology-only mode without embeddings for faster matching
    when synonym/related structure coverage is sufficient.
    """
    
    # Similarity thresholds
    HIGH_SIMILARITY_THRESHOLD = 0.85
    MODERATE_SIMILARITY_THRESHOLD = 0.50
    RELATED_STRUCTURE_SCORE = 0.60
    SYNONYM_SCORE = 0.95
    
    def __init__(
        self, 
        indexer=None, 
        cache_path: Optional[Path] = None,
        ontology_only: bool = False
    ):
        """
        Initialize semantic matcher.
        
        Args:
            indexer: BiomedCLIPIndexer instance (lazy loaded if None)
            cache_path: Path to cache ontology embeddings
            ontology_only: If True, skip embedding-based similarity (faster, less coverage)
        """
        self._indexer = indexer
        self.cache_path = cache_path or Path.home() / ".neurosurg_cache" / "landmark_embeddings.npz"
        self.ontology_only = ontology_only
        
        # Ontology embeddings: term -> embedding vector
        self._ontology_embeddings: Optional[Dict[str, np.ndarray]] = None
        self._embedding_matrix: Optional[np.ndarray] = None
        self._term_list: Optional[List[str]] = None
    
    @property
    def indexer(self):
        """Lazy load indexer."""
        if self._indexer is None:
            from biomedclip_indexer import BiomedCLIPIndexer
            self._indexer = BiomedCLIPIndexer()
        return self._indexer
    
    def _ensure_ontology_indexed(self):
        """Ensure ontology embeddings are computed."""
        if self._embedding_matrix is not None:
            return
        
        # Try loading from cache
        if self.cache_path.exists():
            try:
                data = np.load(self.cache_path, allow_pickle=True)
                self._term_list = list(data['terms'])
                self._embedding_matrix = data['embeddings']
                logger.info(f"Loaded {len(self._term_list)} landmark embeddings from cache")
                return
            except Exception as e:
                logger.warning(f"Failed to load cached embeddings: {e}")
        
        # Compute embeddings for all ontology terms
        logger.info("Computing ontology embeddings (one-time)...")
        
        # Collect unique canonical terms
        unique_terms = set()
        for entity in NEUROSURGICAL_ONTOLOGY.values():
            unique_terms.add(entity.canonical_name)
            unique_terms.update(entity.synonyms)
            unique_terms.update(entity.abbreviations)
            unique_terms.update(entity.related_structures)
        
        self._term_list = sorted(list(unique_terms))
        
        # Batch encode
        self._embedding_matrix = self.indexer.encode_text(self._term_list)
        
        # Cache for future use
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.cache_path,
            terms=np.array(self._term_list, dtype=object),
            embeddings=self._embedding_matrix
        )
        logger.info(f"Cached {len(self._term_list)} landmark embeddings")
    
    def _get_canonical_entity(self, term: str) -> Optional[AnatomicalEntity]:
        """Look up canonical entity for a term."""
        return NEUROSURGICAL_ONTOLOGY.get(term.lower())
    
    def _is_synonym(self, term1: str, term2: str) -> bool:
        """Check if two terms are synonyms via ontology."""
        t1_lower = term1.lower().strip()
        t2_lower = term2.lower().strip()
        
        # Direct match
        if t1_lower == t2_lower:
            return True
        
        # Check base ontology
        entity1 = self._get_canonical_entity(term1)
        entity2 = self._get_canonical_entity(term2)
        
        if entity1 is not None and entity2 is not None:
            # Same canonical entity = synonyms
            if entity1.canonical_name == entity2.canonical_name:
                return True
        
        # Check expanded ontology (abbreviations)
        if EXPANDED_ONTOLOGY_AVAILABLE:
            # Check if both map to same canonical form
            norm1 = normalize_term(term1)
            norm2 = normalize_term(term2)
            if norm1 == norm2:
                return True
            
            # Check abbreviation mappings
            t1_upper = term1.upper()
            t2_upper = term2.upper()
            
            if t1_upper in ABBREVIATION_MAP:
                if ABBREVIATION_MAP[t1_upper].lower() == t2_lower:
                    return True
            if t2_upper in ABBREVIATION_MAP:
                if ABBREVIATION_MAP[t2_upper].lower() == t1_lower:
                    return True
                    
            # Check literature synonyms
            for canonical, syns in LITERATURE_SYNONYMS.items():
                all_terms = {canonical.lower()} | {s.lower() for s in syns}
                if t1_lower in all_terms and t2_lower in all_terms:
                    return True
            
            # Check skull base triangles (these are true synonyms)
            for triangle, info in SKULL_BASE_TRIANGLES.items():
                all_terms = {triangle.lower()} | {s.lower() for s in info["synonyms"]}
                if t1_lower in all_terms and t2_lower in all_terms:
                    return True
        
        return False
    
    def _is_related(self, term1: str, term2: str) -> bool:
        """Check if two terms are related structures."""
        t1_lower = term1.lower().strip()
        t2_lower = term2.lower().strip()
        
        # Check base ontology
        entity1 = self._get_canonical_entity(term1)
        entity2 = self._get_canonical_entity(term2)
        
        if entity1 is not None and entity2 is not None:
            # Check if either is in the other's related structures
            for rel in entity1.related_structures:
                if rel.lower() == t2_lower or self._is_synonym(rel, term2):
                    return True
            
            for rel in entity2.related_structures:
                if rel.lower() == t1_lower or self._is_synonym(rel, term1):
                    return True
        
        # Check expanded ontology (skull base regions, triangles)
        if EXPANDED_ONTOLOGY_AVAILABLE:
            # Use expanded relationship check
            if expanded_are_related(term1, term2):
                return True
            
            # Check if in same skull base subregion
            for region_name, region in SKULL_BASE_SUBREGIONS.items():
                all_terms = [t.lower() for t in (
                    [region_name] + 
                    region.key_structures + 
                    region.key_foramina + 
                    region.critical_neurovascular
                )]
                
                t1_in = any(t1_lower in t or t in t1_lower for t in all_terms)
                t2_in = any(t2_lower in t or t in t2_lower for t in all_terms)
                
                if t1_in and t2_in:
                    return True
            
            # Check surgical triangles
            for triangle, info in SKULL_BASE_TRIANGLES.items():
                all_terms = [t.lower() for t in (
                    [triangle] + 
                    info["synonyms"] + 
                    info["boundaries"] + 
                    info["contents"]
                )]
                
                t1_in = any(t1_lower in t or t in t1_lower for t in all_terms)
                t2_in = any(t2_lower in t or t in t2_lower for t in all_terms)
                
                if t1_in and t2_in:
                    return True
        
        return False
    
    def compute_semantic_similarity(
        self, 
        term1: str, 
        term2: str
    ) -> float:
        """
        Compute semantic similarity between two anatomical terms.
        
        Args:
            term1: First anatomical term
            term2: Second anatomical term
            
        Returns:
            Similarity score 0.0 to 1.0
        """
        self._ensure_ontology_indexed()
        
        # Encode both terms
        emb1 = self.indexer.encode_text(term1)
        emb2 = self.indexer.encode_text(term2)
        
        # Cosine similarity
        similarity = float(np.dot(emb1, emb2) / (
            np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8
        ))
        
        return max(0.0, similarity)
    
    def match_landmark(
        self,
        target: str,
        candidates: List[str]
    ) -> LandmarkMatchResult:
        """
        Find best matching landmark from candidates.
        
        Uses hierarchy: exact > synonym > high semantic > related > moderate semantic
        
        Args:
            target: Target landmark to match
            candidates: List of candidate landmarks from image
            
        Returns:
            LandmarkMatchResult with best match details
        """
        target_lower = target.lower().strip()
        
        if not candidates:
            return LandmarkMatchResult(
                target_landmark=target,
                match_type="none"
            )
        
        best_result = LandmarkMatchResult(
            target_landmark=target,
            match_type="none"
        )
        
        for candidate in candidates:
            candidate_lower = candidate.lower().strip()
            
            # 1. Exact match
            if target_lower == candidate_lower:
                entity = self._get_canonical_entity(target)
                return LandmarkMatchResult(
                    target_landmark=target,
                    best_match=candidate,
                    similarity_score=1.0,
                    match_type="exact",
                    canonical_entity=entity.canonical_name if entity else None
                )
            
            # 2. Synonym match
            if self._is_synonym(target, candidate):
                entity = self._get_canonical_entity(target)
                if best_result.similarity_score < self.SYNONYM_SCORE:
                    best_result = LandmarkMatchResult(
                        target_landmark=target,
                        best_match=candidate,
                        similarity_score=self.SYNONYM_SCORE,
                        match_type="synonym",
                        canonical_entity=entity.canonical_name if entity else None
                    )
                continue
            
            # 3. Related structure
            if self._is_related(target, candidate):
                if best_result.similarity_score < self.RELATED_STRUCTURE_SCORE:
                    entity = self._get_canonical_entity(target)
                    best_result = LandmarkMatchResult(
                        target_landmark=target,
                        best_match=candidate,
                        similarity_score=self.RELATED_STRUCTURE_SCORE,
                        match_type="related",
                        canonical_entity=entity.canonical_name if entity else None
                    )
                continue
            
            # 4. Semantic similarity (skip if ontology_only mode)
            if self.ontology_only:
                continue
                
            semantic_sim = self.compute_semantic_similarity(target, candidate)
            
            if semantic_sim >= self.HIGH_SIMILARITY_THRESHOLD:
                # High semantic match - scale to 0.85-0.94
                scaled_score = 0.85 + (semantic_sim - 0.85) * 0.6
                if scaled_score > best_result.similarity_score:
                    best_result = LandmarkMatchResult(
                        target_landmark=target,
                        best_match=candidate,
                        similarity_score=scaled_score,
                        match_type="semantic",
                        canonical_entity=None
                    )
            elif semantic_sim >= self.MODERATE_SIMILARITY_THRESHOLD:
                # Moderate semantic match - scale to 0.3-0.6
                scaled_score = 0.3 + (semantic_sim - 0.5) * 0.85
                if scaled_score > best_result.similarity_score:
                    best_result = LandmarkMatchResult(
                        target_landmark=target,
                        best_match=candidate,
                        similarity_score=scaled_score,
                        match_type="semantic",
                        canonical_entity=None
                    )
        
        return best_result
    
    def compute_landmark_similarity(
        self,
        target_landmarks: List[str],
        image_landmarks: List[str],
        return_details: bool = False
    ) -> float | Tuple[float, List[LandmarkMatchResult]]:
        """
        Compute overall semantic landmark overlap score.
        
        For each target landmark, finds best match in image landmarks.
        Returns average of best matches.
        
        Args:
            target_landmarks: Landmarks required by substep
            image_landmarks: Landmarks visible in image
            return_details: If True, also return per-landmark results
            
        Returns:
            Overall similarity score (0.0 to 1.0)
            Optionally: List of individual match results
        """
        if not target_landmarks:
            return (1.0, []) if return_details else 1.0
        
        if not image_landmarks:
            empty_results = [
                LandmarkMatchResult(target_landmark=t, match_type="none")
                for t in target_landmarks
            ]
            return (0.0, empty_results) if return_details else 0.0
        
        match_results = []
        total_score = 0.0
        
        for target in target_landmarks:
            result = self.match_landmark(target, image_landmarks)
            match_results.append(result)
            total_score += result.similarity_score
        
        avg_score = total_score / len(target_landmarks)
        
        if return_details:
            return avg_score, match_results
        return avg_score
    
    def expand_landmarks(self, landmarks: List[str]) -> List[str]:
        """
        Expand landmarks to include synonyms and related terms.
        
        Useful for broadening search queries.
        
        Args:
            landmarks: Original landmark list
            
        Returns:
            Expanded list with synonyms and related terms
        """
        expanded = set(landmarks)
        
        for landmark in landmarks:
            entity = self._get_canonical_entity(landmark)
            if entity:
                expanded.add(entity.canonical_name)
                expanded.update(entity.synonyms[:3])  # Top 3 synonyms
                expanded.update(entity.related_structures[:2])  # Top 2 related
        
        return list(expanded)
    
    def get_canonical_form(self, landmark: str) -> str:
        """
        Get canonical name for a landmark.
        
        Args:
            landmark: Input landmark (may be synonym/abbreviation)
            
        Returns:
            Canonical name or original if not found
        """
        entity = self._get_canonical_entity(landmark)
        if entity:
            return entity.canonical_name
        return landmark


# =============================================================================
# INTEGRATION HELPER
# =============================================================================

def create_semantic_landmark_scorer(indexer=None):
    """
    Factory function to create scorer for integration with ImpeccableMatcher.
    
    Usage in ImpeccableMatcher._compute_score():
    
        semantic_matcher = create_semantic_landmark_scorer(self.indexer)
        
        # Replace lexical overlap:
        # OLD: score.landmark_overlap = matched / total
        # NEW:
        score.landmark_overlap = semantic_matcher.compute_landmark_similarity(
            target_landmarks=visual_landmarks,
            image_landmarks=image.landmarks
        )
    """
    return SemanticLandmarkMatcher(indexer=indexer)


# =============================================================================
# CLI FOR TESTING
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Use ontology-only mode for testing without BiomedCLIP
    matcher = SemanticLandmarkMatcher(ontology_only=True)
    
    # Test cases demonstrating synonym handling
    test_cases = [
        {
            "target": ["sylvian fissure", "MCA bifurcation", "optic nerve"],
            "image": ["lateral sulcus", "middle cerebral artery division", "CN II"]
        },
        {
            "target": ["anterior clinoid process", "cavernous sinus"],
            "image": ["ACP", "parasellar region", "ICA"]
        },
        {
            "target": ["cerebellopontine angle", "facial nerve"],
            "image": ["CPA", "CN VII", "AICA"]
        },
    ]
    
    print("Semantic Landmark Matching Test\n" + "=" * 50)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\nTest {i}:")
        print(f"  Target:  {case['target']}")
        print(f"  Image:   {case['image']}")
        
        score, details = matcher.compute_landmark_similarity(
            case["target"], 
            case["image"],
            return_details=True
        )
        
        print(f"  Score:   {score:.3f}")
        print("  Details:")
        for d in details:
            print(f"    - {d.target_landmark} -> {d.best_match} "
                  f"({d.match_type}, {d.similarity_score:.2f})")
