"""
Expanded Neurosurgical Ontology

Incorporates terms from:
1. Neurosurgical Master Index (2,632 terms from 60+ texts)
2. patterns_expansion.yaml (18 categories with normalizations)

Provides:
- Extended abbreviation mappings
- Skull base subregion classifications
- Procedure-specific terminology
- Device/instrument recognition
- Cross-reference synonyms from literature
"""

from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field


# =============================================================================
# ABBREVIATION MAPPINGS (from patterns_expansion.yaml)
# =============================================================================

ABBREVIATION_MAP: Dict[str, str] = {
    # Skull Base
    "IAC": "internal acoustic canal",
    "IAM": "internal acoustic meatus",
    "CPA": "cerebellopontine angle",
    "ACP": "anterior clinoid process",
    "CS": "cavernous sinus",
    "GSPN": "greater superficial petrosal nerve",
    "LSPN": "lesser superficial petrosal nerve",
    
    # Vascular - Arteries
    "ICA": "internal carotid artery",
    "MCA": "middle cerebral artery",
    "ACA": "anterior cerebral artery",
    "PCA": "posterior cerebral artery",
    "ACoA": "anterior communicating artery",
    "ACom": "anterior communicating artery",
    "PCoA": "posterior communicating artery",
    "PCom": "posterior communicating artery",
    "PComA": "posterior communicating artery",
    "AICA": "anterior inferior cerebellar artery",
    "PICA": "posterior inferior cerebellar artery",
    "SCA": "superior cerebellar artery",
    "BA": "basilar artery",
    "VA": "vertebral artery",
    "OA": "ophthalmic artery",
    "LSA": "lenticulostriate arteries",
    
    # Vertebral Artery Segments (Far Lateral specific)
    "V1": "prevertebral vertebral artery",
    "V2": "transverse vertebral artery", 
    "V3": "horizontal vertebral artery",      # Extradural, atlas segment
    "V4": "intradural vertebral artery",      # Intracranial segment
    
    # Vascular - Segments (MCA/ACA/PCA)
    "M1": "M1 segment",
    "M2": "M2 segment",
    "M3": "M3 segment",
    "M4": "M4 segment",
    "A1": "A1 segment",
    "A2": "A2 segment",
    "A3": "A3 segment",
    "P1": "P1 segment",
    "P2": "P2 segment",
    "P3": "P3 segment",
    
    # Vascular - Veins/Sinuses
    "SSS": "superior sagittal sinus",
    "ISS": "inferior sagittal sinus",
    "TS": "transverse sinus",
    "SS": "sigmoid sinus",
    "IPS": "inferior petrosal sinus",
    "SPS": "superior petrosal sinus",
    "SOV": "superior ophthalmic vein",
    "IOV": "inferior ophthalmic vein",
    "IJV": "internal jugular vein",
    
    # Cranial Nerves
    "CN I": "olfactory nerve",
    "CN II": "optic nerve",
    "CN III": "oculomotor nerve",
    "CN IV": "trochlear nerve",
    "CN V": "trigeminal nerve",
    "CN VI": "abducens nerve",
    "CN VII": "facial nerve",
    "CN VIII": "vestibulocochlear nerve",
    "CN IX": "glossopharyngeal nerve",
    "CN X": "vagus nerve",
    "CN XI": "accessory nerve",
    "CN XII": "hypoglossal nerve",
    "V1": "ophthalmic nerve",
    "V2": "maxillary nerve",
    "V3": "mandibular nerve",
    
    # Vascular Malformations
    "AVM": "arteriovenous malformation",
    "CCM": "cerebral cavernous malformation",
    "DVA": "developmental venous anomaly",
    "dAVF": "dural arteriovenous fistula",
    "CCF": "carotid-cavernous fistula",
    "VGAM": "vein of Galen aneurysmal malformation",
    "BBA": "blood blister-like aneurysm",
    
    # Endovascular
    "DSA": "digital subtraction angiography",
    "EVT": "endovascular thrombectomy",
    "BTO": "balloon test occlusion",
    "PVO": "parent vessel occlusion",
    "PED": "Pipeline embolization device",
    "FD": "flow diverter",
    "GDC": "Guglielmi detachable coil",
    "TAE": "transarterial embolization",
    "TVE": "transvenous embolization",
    "TICI": "thrombolysis in cerebral infarction",
    "mTICI": "modified TICI",
    
    # Critical Care / Physiology
    "ICP": "intracranial pressure",
    "CPP": "cerebral perfusion pressure",
    "CBF": "cerebral blood flow",
    "CVR": "cerebrovascular resistance",
    "CMRO2": "cerebral metabolic rate of oxygen",
    "OEF": "oxygen extraction fraction",
    "MAP": "mean arterial pressure",
    "TCD": "transcranial Doppler",
    "EEG": "electroencephalogram",
    "SSEP": "somatosensory evoked potential",
    "MEP": "motor evoked potential",
    "EMG": "electromyography",
    
    # Tumors
    "GBM": "glioblastoma",
    "IDH": "isocitrate dehydrogenase",
    "MGMT": "O6-methylguanine-DNA methyltransferase",
    "DMG": "diffuse midline glioma",
    "DIPG": "diffuse intrinsic pontine glioma",
    "JPA": "juvenile pilocytic astrocytoma",
    "PXA": "pleomorphic xanthoastrocytoma",
    "DNET": "dysembryoplastic neuroepithelial tumor",
    "SEGA": "subependymal giant cell astrocytoma",
    "ATRT": "atypical teratoid rhabdoid tumor",
    "PNET": "primitive neuroectodermal tumor",
    "PCNSL": "primary CNS lymphoma",
    "MPNST": "malignant peripheral nerve sheath tumor",
    "NFPA": "non-functioning pituitary adenoma",
    "RCC": "Rathke's cleft cyst",
    
    # Pain/Functional
    "TN": "trigeminal neuralgia",
    "GPN": "glossopharyngeal neuralgia",
    "PHN": "postherpetic neuralgia",
    "CRPS": "complex regional pain syndrome",
    "FBSS": "failed back surgery syndrome",
    "MVD": "microvascular decompression",
    "SCS": "spinal cord stimulation",
    "DBS": "deep brain stimulation",
    "DRG": "dorsal root ganglion",
    "DREZ": "dorsal root entry zone",
    "VNS": "vagus nerve stimulation",
    "RNS": "responsive neurostimulation",
    
    # Radiosurgery
    "SRS": "stereotactic radiosurgery",
    "GKRS": "Gamma Knife radiosurgery",
    "GK": "Gamma Knife",
    "SBRT": "stereotactic body radiation therapy",
    "IMRT": "intensity modulated radiation therapy",
    "WBRT": "whole brain radiation therapy",
    
    # Spine
    "ACDF": "anterior cervical discectomy and fusion",
    "ALIF": "anterior lumbar interbody fusion",
    "PLIF": "posterior lumbar interbody fusion",
    "TLIF": "transforaminal lumbar interbody fusion",
    "XLIF": "extreme lateral interbody fusion",
    "OLIF": "oblique lateral interbody fusion",
    "PSO": "pedicle subtraction osteotomy",
    "VCR": "vertebral column resection",
    "SVA": "sagittal vertical axis",
    "PI": "pelvic incidence",
    "LL": "lumbar lordosis",
    "TK": "thoracic kyphosis",
    "PJK": "proximal junctional kyphosis",
    
    # Pediatric
    "MMC": "myelomeningocele",
    "NTD": "neural tube defect",
    "TCS": "tethered cord syndrome",
    "SCM": "split cord malformation",
    "DWM": "Dandy-Walker malformation",
    "CM1": "Chiari I malformation",
    "CM2": "Chiari II malformation",
    "ETV": "endoscopic third ventriculostomy",
    "CPC": "choroid plexus cauterization",
    "VP": "ventriculoperitoneal",
    
    # Far Lateral / Craniocervical Junction
    "OC": "occipital condyle",
    "JT": "jugular tubercle",
    "HC": "hypoglossal canal",
    "C1": "atlas",
    "C2": "axis",
    "FM": "foramen magnum",
    "PCEV": "posterior condylar emissary vein",
    "LCN": "lower cranial nerves",
    "DL": "dentate ligament",
    
    # Devices
    "CUSA": "Cavitron ultrasonic surgical aspirator",
    "iMRI": "intraoperative MRI",
    "iCT": "intraoperative CT",
    "5-ALA": "5-aminolevulinic acid",
    "ICG": "indocyanine green",
}

# Reverse mapping for lookup
CANONICAL_FROM_ABBREVIATION = {v.lower(): v for v in ABBREVIATION_MAP.values()}
ABBREVIATION_FROM_CANONICAL = {v.lower(): k for k, v in ABBREVIATION_MAP.items()}


# =============================================================================
# CROSS-REFERENCES FROM MASTER INDEX (Synonyms)
# =============================================================================

LITERATURE_SYNONYMS: Dict[str, List[str]] = {
    # From Master Index cross-references
    "vestibular schwannoma": ["acoustic neuroma", "acoustic neurinoma", "VIII nerve tumor"],
    "hippocampal sclerosis": ["Ammon's horn sclerosis", "mesial temporal sclerosis", "MTS"],
    "Chiari malformation": ["Arnold-Chiari malformation", "hindbrain hernia"],
    "artery of Adamkiewicz": ["arteria radicularis magna", "great radicular artery"],
    "C1-C2 fusion": ["atlantoaxial fusion", "atlantoaxial arthrodesis"],
    
    # Surgical approaches
    "pterional approach": ["frontotemporal approach", "pterional craniotomy"],
    "retrosigmoid approach": ["retromastoid approach", "suboccipital lateral approach"],
    "far lateral approach": ["extreme lateral approach", "transcondylar approach", 
                            "supracondylar approach", "retrocondylar approach",
                            "extreme lateral transcondylar approach"],
    "orbitozygomatic approach": ["OZ approach", "orbitozygomatic craniotomy"],
    "supraorbital approach": ["eyebrow approach", "keyhole approach"],
    "transsphenoidal approach": ["endoscopic transsphenoidal", "TSA", "EEA",
                                 "endonasal approach", "transphenoidal"],
    
    # Anatomical
    "sylvian fissure": ["lateral sulcus", "lateral fissure", "fissure of Sylvius"],
    "central sulcus": ["rolandic fissure", "fissure of Rolando"],
    "tentorial incisura": ["tentorial notch", "incisura tentoria"],
    "foramen of Monro": ["interventricular foramen", "Monroe foramen"],
    "aqueduct of Sylvius": ["cerebral aqueduct", "mesencephalic aqueduct"],
    "optic chiasm": ["chiasm", "optic X", "chiasma opticum"],
    
    # Sellar/Pituitary (Transsphenoidal specific)
    "sella turcica": ["sella", "sellar floor", "pituitary fossa", "hypophyseal fossa"],
    "pituitary gland": ["hypophysis", "pituitary", "adenohypophysis", "neurohypophysis",
                       "adenoma", "pituitary tumor", "pituitary adenoma"],
    "pituitary adenoma": ["adenoma", "pituitary tumor", "sellar tumor", "macroadenoma", "microadenoma"],
    "sphenoid sinus": ["sphenoid", "sphenoidal sinus"],
    "tuberculum sellae": ["tuberculum", "sellar tubercle"],
    "diaphragma sellae": ["sellar diaphragm", "diaphragm"],
    "pituitary stalk": ["infundibulum", "stalk", "pituitary infundibulum"],
    
    # Petrous Region
    "petrous apex": ["petrous bone", "petrous pyramid", "petrous ICA", "petrous carotid"],
    "petrous ICA": ["petrous carotid", "petrous internal carotid"],
    
    # Vascular
    "MCA bifurcation": ["M1-M2 junction", "MCA genu", "MCA division"],
    "carotid terminus": ["ICA terminus", "carotid T", "carotid bifurcation"],
    "basilar apex": ["basilar tip", "basilar bifurcation"],
    "recurrent artery of Heubner": ["medial striate artery", "Heubner's artery"],
    
    # Clinical
    "subarachnoid hemorrhage": ["SAH", "aneurysmal SAH", "aSAH"],
    "intracerebral hemorrhage": ["ICH", "intraparenchymal hemorrhage", "IPH"],
    "subdural hematoma": ["SDH", "subdural hemorrhage"],
    "epidural hematoma": ["EDH", "extradural hematoma"],
    
    # Far Lateral / Craniocervical Junction specific
    "occipital condyle": ["condyle", "atlanto-occipital joint", "condylar fossa", "OC"],
    "sulcus arteriosus": ["vertebral groove", "groove for vertebral artery", 
                         "C1 groove", "vertebral artery groove", "retrocondylar groove"],
    "jugular tubercle": ["tuberculum jugulare", "lateral tubercle of occiput"],
    "condylar emissary vein": ["posterior condylar emissary vein", "PCEV", "emissary vein"],
    "C1 foramen": ["transverse foramen of atlas", "C1 transverse foramen", 
                   "foramen transversarium at C1"],
    "PICA tonsillomedullary segment": ["PICA caudal loop", "PICA loop", "tonsillar segment"],
    "vertebral artery dural penetration": ["dural ring", "VA dural entrance", 
                                           "proximal intradural VA"],
    "spinal accessory nerve": ["spinal root of XI", "accessory nerve spinal root", "CN XI spinal"],
    "dentate ligament": ["denticulate ligament", "ligamentum denticulatum"],
    "horizontal vertebral artery": ["V3 segment", "V3", "atlas segment of VA", 
                                    "suboccipital VA", "extradural VA"],
    "intradural vertebral artery": ["V4 segment", "V4", "intracranial VA"],
    "vertebral artery V3": ["V3", "horizontal VA", "atlas VA segment", "extradural vertebral"],
    "vertebral artery V4": ["V4", "intradural VA", "intracranial vertebral"],
    "C1 lateral mass": ["atlas lateral mass", "lateral mass of C1", "C1 articular mass"],
    "foramen magnum": ["FM", "great foramen", "occipital foramen"],
}


# =============================================================================
# SKULL BASE SUBREGIONS (from patterns_expansion.yaml)
# =============================================================================

@dataclass
class SkullBaseSubregion:
    """Detailed skull base anatomical subregion."""
    name: str
    parent_region: str  # anterior, middle, posterior
    key_structures: List[str] = field(default_factory=list)
    key_foramina: List[str] = field(default_factory=list)
    critical_neurovascular: List[str] = field(default_factory=list)
    surgical_approaches: List[str] = field(default_factory=list)


SKULL_BASE_SUBREGIONS: Dict[str, SkullBaseSubregion] = {
    # ANTERIOR SKULL BASE
    "olfactory groove": SkullBaseSubregion(
        name="olfactory groove",
        parent_region="anterior",
        key_structures=["cribriform plate", "crista galli", "fovea ethmoidalis", 
                       "olfactory bulb", "olfactory tract"],
        key_foramina=["cribriform foramina"],
        critical_neurovascular=["olfactory nerve", "anterior ethmoidal artery", 
                               "posterior ethmoidal artery"],
        surgical_approaches=["bifrontal craniotomy", "endoscopic endonasal"]
    ),
    "planum sphenoidale": SkullBaseSubregion(
        name="planum sphenoidale",
        parent_region="anterior",
        key_structures=["planum", "chiasmatic sulcus", "tuberculum sellae",
                       "limbus sphenoidale"],
        key_foramina=[],
        critical_neurovascular=["optic chiasm", "optic nerve", "ACoA complex"],
        surgical_approaches=["subfrontal approach", "extended transsphenoidal"]
    ),
    "sellar region": SkullBaseSubregion(
        name="sellar region",
        parent_region="anterior",
        key_structures=["sella turcica", "pituitary gland", "pituitary stalk",
                       "dorsum sellae", "posterior clinoid", "diaphragma sellae"],
        key_foramina=[],
        critical_neurovascular=["ICA", "cavernous sinus", "optic chiasm",
                               "superior hypophyseal artery", "inferior hypophyseal artery"],
        surgical_approaches=["transsphenoidal", "extended transsphenoidal", "transcranial"]
    ),
    
    # MIDDLE SKULL BASE
    "cavernous sinus": SkullBaseSubregion(
        name="cavernous sinus",
        parent_region="middle",
        key_structures=["cavernous sinus", "Meckel's cave", "trigeminal ganglion",
                       "lateral wall", "medial wall"],
        key_foramina=["superior orbital fissure", "foramen rotundum", "foramen ovale"],
        critical_neurovascular=["cavernous ICA", "CN III", "CN IV", "CN V1", 
                               "CN V2", "CN VI", "sympathetic plexus"],
        surgical_approaches=["frontotemporal", "orbitozygomatic", "Dolenc approach",
                            "endoscopic endonasal"]
    ),
    "middle fossa": SkullBaseSubregion(
        name="middle fossa",
        parent_region="middle",
        key_structures=["temporal squama", "tegmen tympani", "arcuate eminence",
                       "petrous apex", "sphenoid wing"],
        key_foramina=["foramen spinosum", "foramen lacerum"],
        critical_neurovascular=["MCA", "middle meningeal artery", "GSPN", "LSPN",
                               "trigeminal nerve"],
        surgical_approaches=["middle fossa approach", "anterior petrosectomy",
                            "Kawase approach"]
    ),
    "Meckel's cave": SkullBaseSubregion(
        name="Meckel's cave",
        parent_region="middle",
        key_structures=["Meckel's cave", "trigeminal ganglion", "trigeminal cistern"],
        key_foramina=["porus trigeminus"],
        critical_neurovascular=["trigeminal nerve", "V1", "V2", "V3"],
        surgical_approaches=["subtemporal", "percutaneous", "endoscopic"]
    ),
    
    # POSTERIOR SKULL BASE
    "cerebellopontine angle": SkullBaseSubregion(
        name="cerebellopontine angle",
        parent_region="posterior",
        key_structures=["CPA cistern", "flocculus", "choroid plexus",
                       "lateral recess", "pontomedullary junction"],
        key_foramina=["internal acoustic meatus"],
        critical_neurovascular=["facial nerve", "vestibulocochlear nerve", 
                               "AICA", "petrosal vein", "trigeminal nerve"],
        surgical_approaches=["retrosigmoid", "translabyrinthine", "middle fossa"]
    ),
    "foramen magnum": SkullBaseSubregion(
        name="foramen magnum",
        parent_region="posterior",
        key_structures=["foramen magnum", "occipital condyle", "jugular tubercle",
                       "basion", "opisthion", "C1 lateral mass"],
        key_foramina=["hypoglossal canal", "condylar canal"],
        critical_neurovascular=["vertebral artery", "PICA", "spinal accessory nerve",
                               "hypoglossal nerve", "lower cranial nerves"],
        surgical_approaches=["far lateral", "transcondylar", "midline suboccipital"]
    ),
    "jugular foramen": SkullBaseSubregion(
        name="jugular foramen",
        parent_region="posterior",
        key_structures=["pars nervosa", "pars vascularis", "jugular bulb",
                       "sigmoid sinus", "inferior petrosal sinus"],
        key_foramina=["jugular foramen"],
        critical_neurovascular=["CN IX", "CN X", "CN XI", "sigmoid sinus",
                               "jugular vein"],
        surgical_approaches=["infratemporal fossa", "juxtacondylar", "far lateral"]
    ),
    "petroclival": SkullBaseSubregion(
        name="petroclival",
        parent_region="posterior",
        key_structures=["clivus", "petrous apex", "petroclival synchondrosis",
                       "Dorello's canal"],
        key_foramina=["abducens canal"],
        critical_neurovascular=["basilar artery", "AICA", "SCA", "abducens nerve",
                               "trigeminal nerve"],
        surgical_approaches=["anterior petrosectomy", "posterior petrosectomy",
                            "combined petrosal", "endoscopic transclival"]
    ),
    
    # CRANIOCERVICAL JUNCTION - Far Lateral specific
    "craniocervical junction": SkullBaseSubregion(
        name="craniocervical junction",
        parent_region="posterior",
        key_structures=[
            "occipital condyle",
            "C1 lateral mass",
            "posterior arch of C1",
            "transverse process of C1",
            "sulcus arteriosus",
            "rectus capitis lateralis",
            "superior oblique muscle",
            "suboccipital triangle",
            "C2 vertebral body",
            "odontoid process"
        ],
        key_foramina=[
            "foramen magnum",
            "hypoglossal canal",
            "condylar canal",
            "C1 foramen",
            "vertebral artery canal"
        ],
        critical_neurovascular=[
            "vertebral artery V3",
            "vertebral artery V4",
            "PICA",
            "hypoglossal nerve",
            "spinal accessory nerve",
            "dentate ligament",
            "C1 nerve root",
            "C2 nerve root",
            "condylar emissary vein",
            "venous plexus of suboccipital triangle",
            "posterior spinal artery"
        ],
        surgical_approaches=[
            "far lateral",
            "transcondylar",
            "extreme lateral",
            "suboccipital",
            "retrocondylar"
        ]
    ),
}


# =============================================================================
# SURGICAL TRIANGLES (Skull Base)
# =============================================================================

SKULL_BASE_TRIANGLES: Dict[str, Dict] = {
    "Kawase triangle": {
        "synonyms": ["Kawase's triangle", "anterolateral triangle", "rhomboid area"],
        "boundaries": ["greater superficial petrosal nerve", "arcuate eminence", 
                      "petrous ridge", "V3"],
        "contents": ["petrous apex", "petrous ICA"],
        "approach": "anterior petrosectomy",
    },
    "Glasscock triangle": {
        "synonyms": ["posterolateral triangle"],
        "boundaries": ["greater superficial petrosal nerve", "mandibular nerve V3",
                      "middle meningeal artery"],
        "contents": ["horizontal petrous ICA", "eustachian tube"],
        "approach": "infratemporal fossa",
    },
    "Parkinson triangle": {
        "synonyms": ["Parkinson's triangle", "oculomotor trigone"],
        "boundaries": ["oculomotor nerve", "trochlear nerve", "dural fold"],
        "contents": ["posterior cavernous ICA"],
        "approach": "transcavernous",
    },
    "inferolateral triangle": {
        "synonyms": ["Mullan triangle"],
        "boundaries": ["V1", "V2", "lateral cavernous wall"],
        "contents": ["lateral cavernous ICA"],
        "approach": "transcavernous",
    },
    "Hakuba triangle": {
        "synonyms": ["anteromedial triangle"],
        "boundaries": ["oculomotor nerve", "V1", "dura"],
        "contents": ["anterior cavernous ICA", "meningohypophyseal trunk"],
        "approach": "transcavernous",
    },
}


# =============================================================================
# SURGICAL INSTRUMENT CATEGORIES
# =============================================================================

INSTRUMENT_SYNONYMS: Dict[str, List[str]] = {
    # Retractors
    "brain retractor": ["self-retaining retractor", "Leyla retractor", "Greenberg retractor",
                       "malleable retractor", "brain spatula"],
    "Yasargil retractor": ["self-retaining system", "Yasargil system"],
    
    # Dissectors
    "microdissector": ["micro dissector", "Rhoton dissector", "nerve hook",
                      "aneurysm hook", "blunt dissector"],
    "bipolar forceps": ["bipolar", "Malis bipolar", "bipolar coagulator",
                       "jeweler forceps", "microbipolar"],
    
    # Suction
    "suction": ["Frazier suction", "suction tip", "microsuction", 
               "9 French", "7 French", "5 French"],
    
    # Scissors
    "microscissors": ["micro scissors", "arachnoid scissors", "Yasargil scissors",
                     "Jacobson scissors"],
    
    # Clips
    "aneurysm clip": ["temporary clip", "permanent clip", "Sugita clip",
                    "Yasargil clip", "fenestrated clip", "curved clip",
                    "straight clip", "bayonet clip"],
    "clip applier": ["clip applicator", "clip holder"],
    
    # Drills
    "high-speed drill": ["craniotome", "Midas Rex", "Anspach", "Stryker drill",
                        "diamond burr", "cutting burr", "match head burr"],
    
    # Ultrasonic
    "ultrasonic aspirator": ["CUSA", "Cavitron", "Sonopet", "ultrasonic dissector"],
    
    # Endoscopes
    "endoscope": ["rigid endoscope", "flexible endoscope", "neuroendoscope",
                 "0 degree scope", "30 degree scope", "45 degree scope", "70 degree scope"],
    
    # Navigation
    "navigation system": ["neuronavigation", "StealthStation", "BrainLab",
                         "image guidance", "frameless stereotaxy"],
    
    # Hemostasis
    "hemostatic agent": ["Surgicel", "Gelfoam", "FloSeal", "Tisseel",
                        "oxidized cellulose", "thrombin", "bone wax"],
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def normalize_term(term: str) -> str:
    """Normalize a term to its canonical form."""
    term_lower = term.lower().strip()
    
    # Check abbreviation map
    if term.upper() in ABBREVIATION_MAP:
        return ABBREVIATION_MAP[term.upper()].lower()
    
    # Check if it's already canonical
    if term_lower in CANONICAL_FROM_ABBREVIATION:
        return term_lower
    
    return term_lower


def find_synonyms(term: str) -> List[str]:
    """Find all synonyms for a term."""
    term_lower = term.lower().strip()
    synonyms = set()
    
    # Check abbreviation mappings
    if term.upper() in ABBREVIATION_MAP:
        canonical = ABBREVIATION_MAP[term.upper()].lower()
        synonyms.add(canonical)
        # Find other abbreviations for same canonical
        for abbr, canon in ABBREVIATION_MAP.items():
            if canon.lower() == canonical:
                synonyms.add(abbr.lower())
    
    # Check literature synonyms
    for canonical, syns in LITERATURE_SYNONYMS.items():
        if term_lower == canonical.lower() or term_lower in [s.lower() for s in syns]:
            synonyms.add(canonical.lower())
            synonyms.update(s.lower() for s in syns)
    
    # Check skull base triangles
    for triangle, info in SKULL_BASE_TRIANGLES.items():
        if term_lower == triangle.lower() or term_lower in [s.lower() for s in info["synonyms"]]:
            synonyms.add(triangle.lower())
            synonyms.update(s.lower() for s in info["synonyms"])
    
    # Check instrument synonyms
    for instrument, syns in INSTRUMENT_SYNONYMS.items():
        if term_lower == instrument.lower() or term_lower in [s.lower() for s in syns]:
            synonyms.add(instrument.lower())
            synonyms.update(s.lower() for s in syns)
    
    synonyms.discard(term_lower)  # Remove self
    return list(synonyms)


def get_skull_base_region(structure: str) -> Optional[str]:
    """Determine which skull base region a structure belongs to."""
    struct_lower = structure.lower()
    
    for region_name, region in SKULL_BASE_SUBREGIONS.items():
        all_terms = (
            [region_name] + 
            region.key_structures + 
            region.key_foramina + 
            region.critical_neurovascular
        )
        for term in all_terms:
            if term.lower() in struct_lower or struct_lower in term.lower():
                return region.parent_region
    
    return None


def are_related_structures(term1: str, term2: str) -> bool:
    """Check if two structures are anatomically related."""
    t1_lower = term1.lower()
    t2_lower = term2.lower()
    
    # Same skull base subregion?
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
    
    # Same surgical triangle?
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


# =============================================================================
# STATISTICS
# =============================================================================

def get_ontology_stats() -> Dict:
    """Return statistics about the expanded ontology."""
    return {
        "abbreviation_mappings": len(ABBREVIATION_MAP),
        "literature_synonym_groups": len(LITERATURE_SYNONYMS),
        "skull_base_subregions": len(SKULL_BASE_SUBREGIONS),
        "skull_base_triangles": len(SKULL_BASE_TRIANGLES),
        "instrument_categories": len(INSTRUMENT_SYNONYMS),
        "total_unique_terms": (
            len(ABBREVIATION_MAP) + 
            sum(len(syns) + 1 for syns in LITERATURE_SYNONYMS.values()) +
            sum(len(r.key_structures) + len(r.critical_neurovascular) 
                for r in SKULL_BASE_SUBREGIONS.values())
        ),
    }


if __name__ == "__main__":
    print("Expanded Neurosurgical Ontology Statistics")
    print("=" * 50)
    stats = get_ontology_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print("\nSample synonym lookups:")
    test_terms = ["CPA", "ACP", "MCA", "basilar tip", "acoustic neuroma", "Kawase triangle"]
    for term in test_terms:
        syns = find_synonyms(term)
        print(f"  {term} → {syns[:3]}{'...' if len(syns) > 3 else ''}")
