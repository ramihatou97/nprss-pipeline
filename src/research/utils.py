"""
Utility Functions for Procedure Generation

- Image anchor extraction (for Phase 2 scraper)
- Search query generation (for BiomedCLIP + Playwright)
- Validation and metrics
- JSON parsing and repair
"""

import re
import json
import logging
from typing import Optional, Any

logger = logging.getLogger(__name__)


# =============================================================================
# Image Anchor Extraction
# =============================================================================

def extract_image_anchors(procedure_data: dict) -> list[dict]:
    """
    Extract all image anchors from procedure JSON.

    Returns list sorted by step order for document assembly.

    Args:
        procedure_data: Procedure JSON dict

    Returns:
        List of dicts with anchor metadata:
        - type: "phase_overview" | "step" | "danger_zone"
        - phase: Phase number
        - step: Step ID (if applicable)
        - step_name: Step name (if applicable)
        - anchor: The image anchor dict
    """
    anchors = []

    # Handle nested "procedure" key
    proc = procedure_data.get("procedure", procedure_data)

    # Phase overview images
    for phase in proc.get("phases", []):
        if phase.get("phase_image"):
            anchors.append({
                "type": "phase_overview",
                "phase": phase.get("number"),
                "step": None,
                "step_name": f"Phase {phase.get('number')}: {phase.get('name')}",
                "anchor_index": 0,
                "anchor": phase["phase_image"]
            })

        # Step images
        for step in phase.get("steps", []):
            for i, anchor in enumerate(step.get("image_anchors", [])):
                anchors.append({
                    "type": "step",
                    "phase": phase.get("number"),
                    "step": step.get("id"),
                    "step_name": step.get("name"),
                    "anchor_index": i,
                    "anchor": anchor
                })

    # Danger zone diagrams
    for dz in proc.get("danger_zones", []):
        if dz.get("image_anchor"):
            anchors.append({
                "type": "danger_zone",
                "phase": None,
                "step": None,
                "step_name": f"Danger Zone: {dz.get('structure')}",
                "anchor_index": 0,
                "dz_id": dz.get("id"),
                "anchor": dz["image_anchor"]
            })

    return anchors


def generate_search_queries(anchors: list[dict]) -> list[dict]:
    """
    Generate search queries for image acquisition (Phase 2).

    Args:
        anchors: List from extract_image_anchors()

    Returns:
        List of query dicts for scraper:
        - id: Unique identifier for matching
        - step_id: Step ID for document assembly
        - step_name: Human-readable name
        - primary_query: Natural language for BiomedCLIP
        - fallback_query: Concise query for web scraper
        - view_type: Type of image needed
        - structures: List of structures to find
    """
    queries = []

    for item in anchors:
        anchor = item.get("anchor", {})

        # Generate unique ID
        if item["type"] == "phase_overview":
            query_id = f"phase_{item['phase']}_overview"
        elif item["type"] == "danger_zone":
            query_id = f"dz_{item.get('dz_id', 'unknown')}"
        else:
            query_id = f"{item['phase']}_{item['step']}_{item['anchor_index']}"

        queries.append({
            "id": query_id,
            "step_id": item.get("step"),
            "step_name": item.get("step_name", ""),
            "type": item.get("type"),
            "primary_query": anchor.get("description", ""),
            "fallback_query": anchor.get("search_query", ""),
            "view_type": anchor.get("view_type", "surgical field"),
            "structures": anchor.get("structures_visible", [])
        })

    return queries


# =============================================================================
# Metrics Computation
# =============================================================================

def compute_metrics(procedure_data: dict) -> dict:
    """
    Compute quality metrics for generated procedure.

    Args:
        procedure_data: Procedure JSON dict

    Returns:
        Dict with metrics:
        - total_steps: Number of steps
        - total_image_anchors: Number of image opportunities
        - steps_with_images: Steps that have at least one anchor
        - image_density: Anchors per step
        - danger_zones: Number of danger zones
        - measurements_count: Number of measurements
        - phases: Number of phases
    """
    proc = procedure_data.get("procedure", procedure_data)

    total_steps = 0
    total_image_anchors = 0
    steps_with_images = 0

    for phase in proc.get("phases", []):
        # Count phase overview image
        if phase.get("phase_image"):
            total_image_anchors += 1

        for step in phase.get("steps", []):
            total_steps += 1
            anchors = step.get("image_anchors", [])
            total_image_anchors += len(anchors)
            if anchors:
                steps_with_images += 1

    # Danger zone images
    for dz in proc.get("danger_zones", []):
        if dz.get("image_anchor"):
            total_image_anchors += 1

    measurements = proc.get("measurements", {})

    return {
        "total_steps": total_steps,
        "total_image_anchors": total_image_anchors,
        "steps_with_images": steps_with_images,
        "steps_without_images": total_steps - steps_with_images,
        "image_density": round(total_image_anchors / max(total_steps, 1), 2),
        "image_coverage": round(steps_with_images / max(total_steps, 1) * 100, 1),
        "danger_zones": len(proc.get("danger_zones", [])),
        "measurements_count": len(measurements),
        "phases": len(proc.get("phases", [])),
        "references": len(proc.get("references", []))
    }


# =============================================================================
# Validation (Warnings Only)
# =============================================================================

def validate_procedure(
    procedure_data: dict,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> dict:
    """
    Validate procedure JSON structure and content.

    Returns warnings but does not raise exceptions (per user preference).
    Thresholds are context-aware based on complexity and target_level.

    Args:
        procedure_data: Procedure JSON dict
        complexity: "standard" | "complex" | "revision" - affects step count thresholds
        target_level: "resident" | "fellow" | "attending" - affects detail level expectations

    Returns:
        Dict with validation results:
        - valid: Boolean (True if no critical errors)
        - errors: List of critical errors
        - warnings: List of non-critical issues
        - suggestions: List of improvements
        - optional_field_coverage: Metrics on optional field usage (informational)
    """
    proc = procedure_data.get("procedure", procedure_data)

    errors = []
    warnings = []
    suggestions = []

    # Required fields
    if not proc.get("title"):
        errors.append("Missing procedure title")

    if not proc.get("phases"):
        errors.append("No phases defined")

    # Step validation
    step_ids = set()
    all_steps = []  # Collect for optional field coverage

    for phase in proc.get("phases", []):
        if not phase.get("name"):
            warnings.append(f"Phase {phase.get('number')} missing name")

        for step in phase.get("steps", []):
            step_id = step.get("id")
            all_steps.append(step)

            # Duplicate ID check
            if step_id in step_ids:
                warnings.append(f"Duplicate step ID: {step_id}")
            step_ids.add(step_id)

            # Required fields (maneuver, visual_target, image_anchors)
            if not step.get("maneuver"):
                warnings.append(f"Step {step_id} missing maneuver")

            if not step.get("visual_target"):
                warnings.append(f"Step {step_id} missing visual_target")

            # Image anchors - some decision steps may have none, so this is just informational
            if step.get("image_anchors"):
                for i, anchor in enumerate(step["image_anchors"]):
                    if not anchor.get("description"):
                        warnings.append(f"Step {step_id} anchor {i} missing description")
                    if not anchor.get("search_query"):
                        warnings.append(f"Step {step_id} anchor {i} missing search_query")

    # Danger zone validation
    dz_ids = set()
    for dz in proc.get("danger_zones", []):
        dz_id = dz.get("id")
        if dz_id in dz_ids:
            warnings.append(f"Duplicate danger zone ID: {dz_id}")
        dz_ids.add(dz_id)

        if not dz.get("consequence"):
            warnings.append(f"Danger zone {dz_id} missing consequence")

    # Check danger zone references in steps
    referenced_dz = set()
    for phase in proc.get("phases", []):
        for step in phase.get("steps", []):
            for dz_ref in step.get("danger_zones", []):
                # Handle both string IDs and dict references
                if isinstance(dz_ref, dict):
                    dz_id = dz_ref.get("id") or dz_ref.get("danger_zone_id", "")
                    if dz_id:
                        referenced_dz.add(dz_id)
                elif isinstance(dz_ref, str):
                    referenced_dz.add(dz_ref)

    undefined_dz = referenced_dz - dz_ids
    if undefined_dz:
        warnings.append(f"Steps reference undefined danger zones: {undefined_dz}")

    unreferenced_dz = dz_ids - referenced_dz
    if unreferenced_dz:
        suggestions.append(f"Danger zones never referenced in steps: {unreferenced_dz}")

    # Compute metrics
    metrics = compute_metrics(procedure_data)

    # Context-aware step count thresholds
    step_thresholds = {
        "standard": (50, 100),   # min, typical max
        "complex": (80, 150),
        "revision": (80, 150)
    }
    min_steps, typical_max = step_thresholds.get(complexity, (50, 100))

    if metrics["total_steps"] < min_steps:
        suggestions.append(
            f"Only {metrics['total_steps']} steps for {complexity} procedure "
            f"(expected {min_steps}+ for this complexity)"
        )

    # Image coverage - lower threshold, and skip for attending level (they need fewer basics)
    # 60% is a reasonable floor - some steps are decisions/planning with no visual
    if target_level != "attending" and metrics["image_coverage"] < 60:
        suggestions.append(
            f"{metrics['image_coverage']}% of steps have images - "
            f"consider if more visual documentation would help {target_level} audience"
        )

    # Danger zones - context-aware, some procedures legitimately have few risks
    # Only flag if zero, and even then just as informational
    if metrics["danger_zones"] == 0:
        suggestions.append("No danger zones identified - verify this is complete for procedure")

    # Optional field coverage (informational, not warnings)
    optional_coverage = {
        "spatial": sum(1 for s in all_steps if s.get("spatial")),
        "tactile_cue": sum(1 for s in all_steps if s.get("tactile_cue")),
        "auditory_cue": sum(1 for s in all_steps if s.get("auditory_cue")),
        "pearl": sum(1 for s in all_steps if s.get("pearl")),
        "bailout": sum(1 for s in all_steps if s.get("bailout")),
    }

    total_steps = len(all_steps)
    optional_field_coverage = {
        field: f"{count}/{total_steps} ({100 * count // max(total_steps, 1)}%)"
        for field, count in optional_coverage.items()
    }

    # Log warnings
    for warning in warnings:
        logger.warning(f"Validation: {warning}")
    for suggestion in suggestions:
        logger.info(f"Suggestion: {suggestion}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "suggestions": suggestions,
        "metrics": metrics,
        "optional_field_coverage": optional_field_coverage,
        "context": {
            "complexity": complexity,
            "target_level": target_level
        }
    }


# =============================================================================
# Measurement Extraction
# =============================================================================

def extract_measurements(procedure_data: dict) -> list[dict]:
    """
    Extract all measurements from procedure.

    Args:
        procedure_data: Procedure JSON dict

    Returns:
        List of measurement dicts:
        - landmark: What is being measured
        - value: The measurement value
        - unit: Inferred unit (mm, degrees, etc.)
        - source: Where in procedure it appears
    """
    proc = procedure_data.get("procedure", procedure_data)
    measurements = []

    # From measurements table
    for key, value in proc.get("measurements", {}).items():
        unit = _infer_unit(str(value))
        measurements.append({
            "landmark": key,
            "value": value,
            "unit": unit,
            "source": "measurements_table"
        })

    # Extract from spatial fields in steps
    mm_pattern = r'(\d+(?:\.\d+)?)\s*mm'
    degree_pattern = r'(\d+(?:\.\d+)?)\s*(?:°|degrees?)'

    for phase in proc.get("phases", []):
        for step in phase.get("steps", []):
            spatial = step.get("spatial", "") or ""

            # Find mm measurements
            for match in re.finditer(mm_pattern, spatial):
                measurements.append({
                    "landmark": f"Step {step.get('id')}",
                    "value": f"{match.group(1)} mm",
                    "unit": "mm",
                    "source": f"step_{step.get('id')}_spatial"
                })

            # Find degree measurements
            for match in re.finditer(degree_pattern, spatial):
                measurements.append({
                    "landmark": f"Step {step.get('id')}",
                    "value": f"{match.group(1)}°",
                    "unit": "degrees",
                    "source": f"step_{step.get('id')}_spatial"
                })

    # From danger zones
    for dz in proc.get("danger_zones", []):
        distance = dz.get("distance", "")
        if distance:
            unit = _infer_unit(distance)
            measurements.append({
                "landmark": dz.get("structure"),
                "value": distance,
                "unit": unit,
                "source": f"danger_zone_{dz.get('id')}"
            })

    return measurements


def _infer_unit(value: str) -> Optional[str]:
    """Infer unit from value string"""
    value_lower = value.lower()
    if "mm" in value_lower:
        return "mm"
    if "cm" in value_lower:
        return "cm"
    if "°" in value or "degree" in value_lower:
        return "degrees"
    if "%" in value:
        return "percent"
    return None


# =============================================================================
# Document Flattening (for Phase 4)
# =============================================================================

def flatten_for_docx(procedure_data: dict) -> list[dict]:
    """
    Flatten procedure into ordered list for document assembly.

    Args:
        procedure_data: Procedure JSON dict

    Returns:
        Ordered list of content blocks:
        - type: "title" | "phase_header" | "step" | "danger_zone_table" | etc.
        - content: The content dict
        - level: Heading level (1, 2, 3...)
    """
    proc = procedure_data.get("procedure", procedure_data)
    blocks = []

    # Title
    blocks.append({
        "type": "title",
        "content": {"title": proc.get("title", "Untitled Procedure")},
        "level": 0
    })

    # Overview
    blocks.append({
        "type": "overview",
        "content": {
            "indication": proc.get("indication"),
            "patient_selection": proc.get("patient_selection")
        },
        "level": 1
    })

    # Phases and steps
    for phase in proc.get("phases", []):
        blocks.append({
            "type": "phase_header",
            "content": {
                "number": phase.get("number"),
                "name": phase.get("name"),
                "overview": phase.get("overview"),
                "phase_image": phase.get("phase_image")
            },
            "level": 1
        })

        for step in phase.get("steps", []):
            blocks.append({
                "type": "step",
                "content": step,
                "level": 2
            })

    # Danger zone table
    if proc.get("danger_zones"):
        blocks.append({
            "type": "danger_zone_table",
            "content": {"danger_zones": proc.get("danger_zones")},
            "level": 1
        })

    # Measurements table
    if proc.get("measurements"):
        blocks.append({
            "type": "measurements_table",
            "content": {"measurements": proc.get("measurements")},
            "level": 1
        })

    # References
    if proc.get("references"):
        blocks.append({
            "type": "references",
            "content": {"references": proc.get("references")},
            "level": 1
        })

    return blocks


# =============================================================================
# JSON Parsing (Robust)
# =============================================================================

def parse_json_response(content: str) -> Optional[dict]:
    """
    Parse JSON from LLM response, handling common issues.

    Args:
        content: Raw LLM response text

    Returns:
        Parsed dict or None if parsing fails
    """
    if not content:
        return None

    content = content.strip()

    # Try direct parse
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code block (greedy match)
    json_match = re.search(r'```(?:json)?\s*([\s\S]+?)```', content)
    if json_match:
        json_str = json_match.group(1).strip()
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.debug(f"Markdown JSON parse failed: {e}")

    # If no closing ```, try from ```json to end
    if '```json' in content or '```' in content:
        start_match = re.search(r'```(?:json)?\s*', content)
        if start_match:
            json_str = content[start_match.end():].strip()
            # Remove trailing ``` if present
            json_str = re.sub(r'```\s*$', '', json_str).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

    # Try finding JSON object in content (from first { to last })
    first_brace = content.find('{')
    last_brace = content.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        json_str = content[first_brace:last_brace + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.debug(f"Extracted JSON parse failed: {e}")

    # Try to repair common JSON errors
    repaired = _attempt_json_repair(content)
    if repaired:
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

    logger.error(f"Failed to parse JSON from response: {content[:500]}...")
    return None


def _attempt_json_repair(content: str) -> Optional[str]:
    """
    Attempt to repair common JSON errors from LLM output.

    Args:
        content: JSON string with potential errors

    Returns:
        Repaired JSON string or None
    """
    # Find JSON portion
    first_brace = content.find('{')
    last_brace = content.rfind('}')
    if first_brace == -1 or last_brace == -1:
        return None

    json_str = content[first_brace:last_brace + 1]

    # Common repairs
    # 1. Remove trailing commas before } or ]
    json_str = re.sub(r',\s*}', '}', json_str)
    json_str = re.sub(r',\s*]', ']', json_str)

    # 2. Fix unescaped newlines in strings (crude but helpful)
    # This is tricky and may not always work

    # 3. Remove control characters
    json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)

    return json_str


# =============================================================================
# Hash Generation (for caching)
# =============================================================================

def generate_cache_key(topic: str, config: dict) -> str:
    """
    Generate a cache key from topic and config.

    Args:
        topic: Procedure topic
        config: Generator configuration dict

    Returns:
        Hash string for cache key
    """
    import hashlib

    # Normalize topic
    normalized_topic = topic.lower().strip()

    # Create config signature (only cache-relevant fields)
    config_sig = json.dumps({
        "perplexity_model": config.get("perplexity_model"),
        "gemini_model": config.get("gemini_model"),
        "claude_model": config.get("claude_model"),
        "target_steps": config.get("target_steps"),
    }, sort_keys=True)

    combined = f"{normalized_topic}|{config_sig}"
    return hashlib.sha256(combined.encode()).hexdigest()[:16]
