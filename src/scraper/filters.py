"""
Shared Filtering Module

Centralizes logic for filtering out irrelevant, low-quality, or non-medical images
across all sources. Includes:
- Caption/Metadata keyword filtering
- Aspect ratio validation
- CLIP-based image type classification (Medical vs. Junk)
"""

import logging
import re
from pathlib import Path
from typing import Set, Tuple, List, Optional

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Text-Based Filtering (Captions, Titles, Labels)
# =============================================================================

CAPTION_REJECTION_KEYWORDS: Set[str] = {
    # Study design & Methodology
    "prisma", "consort", "strobe", "moose", "stard",
    "flow chart", "flowchart", "flow diagram", "study flow",
    "study design", "trial design", "selection process",
    "inclusion criteria", "exclusion criteria",
    "enrollment", "randomization", "allocation",
    "timeline of", "schematic diagram", "algorithm", "decision tree",

    # Statistical Visualizations
    "forest plot", "funnel plot", "kaplan-meier", "kaplan meier",
    "roc curve", "receiver operating", "survival curve", "survival analysis",
    "meta-analysis", "meta analysis", "pooled analysis",
    "odds ratio", "hazard ratio", "confidence interval",
    "box plot", "boxplot", "violin plot", "scatter plot",
    "bar chart", "bar graph", "pie chart", "histogram",

    # Data Tables & Metrics
    "baseline characteristics", "demographics", "patient characteristics",
    "clinical characteristics", "statistical analysis",
    "case volume", "case acuity", "case types",
    "no. of cases", "number of cases", "no. of patients",
    "mean time", "mean age", "median age",
    "diagnosis and", "distribution of",
    "summary of patient", "summary of cases",
    "characteristics of patient", "characteristics of the study",
    "time taken for", "number of cases according",

    # Non-Clinical/Generic
    "graphical abstract", "biorender", "created with biorender",
    "outstanding questions", "key points", "highlights",
    "author contributions", "conflict of interest",
    "covid-19 cases", "pandemic timeline", "lockdown",
}

REJECTION_LABEL_PATTERNS: List[re.Pattern] = [
    re.compile(r"^table\s*\d*", re.IGNORECASE),
    re.compile(r"^supplementary", re.IGNORECASE),
    re.compile(r"^additional\s*file", re.IGNORECASE),
    re.compile(r"^appendix", re.IGNORECASE),
    re.compile(r"^s\d+\s*(fig|table)", re.IGNORECASE),
]


def should_reject_text(text: str, label: str = "") -> Tuple[bool, Optional[str]]:
    """
    Check if text (caption/title) contains rejection keywords.

    Args:
        text: Caption or description text to check
        label: Figure label (e.g., "Figure 1", "Table 2")

    Returns:
        Tuple of (should_reject: bool, reason: Optional[str])
    """
    if not text and not label:
        return False, None

    # Check label patterns first
    if label:
        for pattern in REJECTION_LABEL_PATTERNS:
            if pattern.match(label.strip()):
                return True, f"label pattern: {pattern.pattern}"

    # Combine and search
    search_text = (f"{label} {text}").lower()
    for keyword in CAPTION_REJECTION_KEYWORDS:
        if keyword in search_text:
            return True, f"keyword: {keyword}"

    return False, None


# =============================================================================
# 2. Geometric Filtering (Aspect Ratio)
# =============================================================================

def check_aspect_ratio(
    width: int,
    height: int,
    max_ratio: float = 4.0,
    min_ratio: float = 0.25
) -> Tuple[bool, str]:
    """
    Validate image aspect ratio. Rejects extremely wide or tall images.

    Args:
        width: Image width in pixels
        height: Image height in pixels
        max_ratio: Maximum allowed width/height ratio (default 4.0)
        min_ratio: Minimum allowed width/height ratio (default 0.25)

    Returns:
        Tuple of (is_valid: bool, reason: str)
    """
    if height <= 0 or width <= 0:
        return False, "invalid dimensions"

    ratio = width / height

    if ratio > max_ratio:
        return False, f"too wide (ratio {ratio:.2f} > {max_ratio})"

    if ratio < min_ratio:
        return False, f"too tall (ratio {ratio:.2f} < {min_ratio})"

    return True, "ok"


# =============================================================================
# 3. Visual Filtering (CLIP Classifier)
# =============================================================================

_biomedclip_model = None
_biomedclip_preprocess = None
_cached_label_embeddings = None
_torch = None
_pil_image = None

# Labels for medical photographs we want to KEEP
_MEDICAL_PHOTO_LABELS = [
    "real photograph of open surgery with blood and tissue",
    "intraoperative surgical field with retractors and instruments",
    "CT scan or MRI showing brain anatomy in grayscale",
    "anatomical cadaver dissection photograph",
    "surgical photograph showing exposed bone and dura",
    "medical imaging scan with patient anatomy visible",
    "neurosurgery craniotomy with brain visible",
    "endoscopic or microscopic surgical view",
    "photograph of surgical instruments on blue sterile drape",
    "real metal surgical tools craniotomy equipment photo",
]

# Labels for junk images we want to REJECT
_JUNK_IMAGE_LABELS = [
    "text document page with paragraphs of words",
    "data table spreadsheet with rows and columns of numbers",
    "flowchart diagram with boxes arrows and connecting lines",
    "bar graph or pie chart showing statistics data",
    "person headshot portrait photograph of face",
    "colorful cartoon illustration graphical abstract",
    "scientific infographic with icons and text labels",
    "schematic drawing diagram not a photograph",
    "vector graphics illustration with flat colors",
    "author photo or profile picture",
    "medical infographic with brain illustration and icons in circles",
]


def _load_ml_resources() -> bool:
    """
    Lazy load torch, open_clip, and PIL.

    Returns:
        True if resources loaded successfully, False otherwise
    """
    global _torch, _pil_image, _biomedclip_model, _biomedclip_preprocess

    if _torch is None:
        try:
            import torch
            _torch = torch
            from PIL import Image
            _pil_image = Image
        except ImportError:
            logger.warning("torch/PIL not installed, CLIP classification disabled")
            return False

    if _biomedclip_model is None:
        try:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(
                'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
            )
            device = "cuda" if _torch.cuda.is_available() else "cpu"
            _biomedclip_model = model.to(device)
            _biomedclip_model.eval()
            _biomedclip_preprocess = preprocess
            logger.info(f"BiomedCLIP loaded on {device}")
        except Exception as e:
            logger.error(f"Failed to load BiomedCLIP: {e}")
            return False

    return True


def classify_image_type(
    image_path: Path,
    threshold: float = -0.04
) -> Tuple[bool, float, str]:
    """
    Classify whether an image is a medical photograph or junk.

    Uses BiomedCLIP to compare image against medical vs junk labels.

    Args:
        image_path: Path to image file
        threshold: Minimum difference to consider as medical.
                   Negative value allows slight junk bias (default -0.04)

    Returns:
        Tuple of (is_medical: bool, confidence_diff: float, reason: str)
    """
    global _cached_label_embeddings

    if not _load_ml_resources():
        return True, 0.0, "ML unavailable"

    try:
        import open_clip
        device = next(_biomedclip_model.parameters()).device

        # Load and preprocess image
        img = _pil_image.open(image_path).convert("RGB")
        img_tensor = _biomedclip_preprocess(img).unsqueeze(0).to(device)

        # Compute label embeddings (cached for efficiency)
        if _cached_label_embeddings is None:
            tokenizer = open_clip.get_tokenizer(
                'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
            )
            all_labels = _MEDICAL_PHOTO_LABELS + _JUNK_IMAGE_LABELS
            text_tokens = tokenizer(all_labels).to(device)

            with _torch.no_grad():
                text_features = _biomedclip_model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            _cached_label_embeddings = text_features

        # Compute image embedding
        with _torch.no_grad():
            img_features = _biomedclip_model.encode_image(img_tensor)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        # Compute similarities
        similarities = (img_features @ _cached_label_embeddings.T).squeeze(0).cpu().numpy()

        # Average scores for medical vs junk
        n_medical = len(_MEDICAL_PHOTO_LABELS)
        medical_score = float(similarities[:n_medical].mean())
        junk_score = float(similarities[n_medical:].mean())

        # Decision
        diff = medical_score - junk_score
        is_medical = diff > -threshold  # Allow slight negative (junk slightly higher)

        if is_medical:
            reason = f"medical={medical_score:.2f} > junk={junk_score:.2f}"
        else:
            reason = f"junk={junk_score:.2f} > medical={medical_score:.2f}"

        return is_medical, diff, reason

    except Exception as e:
        logger.debug(f"CLIP classification error: {e}")
        return True, 0.0, f"error: {e}"


def reset_cached_embeddings() -> None:
    """Reset cached label embeddings. Useful for testing with different labels."""
    global _cached_label_embeddings
    _cached_label_embeddings = None
