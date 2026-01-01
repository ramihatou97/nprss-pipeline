"""
LLM Prompts for Neurosurgical Procedure Generation

Three-stage cascade:
1. PERPLEXITY: Literature discovery (anatomy, measurements, danger zones)
2. GEMINI: Structure into phase/step hierarchy (flexible step count)
3. CLAUDE: Rich synthesis with image anchors for BiomedCLIP

All prompts now support:
- complexity: "standard" | "complex" | "revision"
- target_level: "resident" | "fellow" | "attending"
"""

from typing import Optional


# =============================================================================
# Complexity and Target Level Guidance
# =============================================================================

COMPLEXITY_GUIDANCE = """
## PROCEDURE COMPLEXITY: {complexity}

Adjust your output based on complexity level:
- **STANDARD**: 70-100 steps, typical approach, common variations
- **COMPLEX**: 100-150 steps, include rescue maneuvers, address potential complications
- **REVISION**: 100-150 steps, expect altered anatomy, include salvage techniques, address scar tissue

## TARGET AUDIENCE: {target_level}

Adjust detail level for the audience:
- **RESIDENT**: Explicit step-by-step detail, explain "why" for each action, include basic anatomy reminders
- **FELLOW**: Assume basic procedural knowledge, focus on technique nuances and decision points
- **ATTENDING**: Concise and efficient, focus on pearls and variations, skip obvious steps

Let the PROCEDURE'S NATURAL COMPLEXITY determine the step count.
Do NOT pad with unnecessary steps to reach a target.
Do NOT omit important steps to stay under a target.
"""

STEP_COUNT_GUIDANCE = """
## STEP COUNT GUIDANCE

Generate steps appropriate for this procedure and complexity:
- Simple/brief procedures: 40-60 steps
- Standard procedures: 70-100 steps
- Complex/revision procedures: 100-150 steps

Every step must be meaningful and actionable. Quality over quantity.
"""

MEASUREMENT_GUIDANCE = """
## MEASUREMENT GUIDANCE

PREFER quantitative when available from literature:
- Distances: mm (e.g., "15 mm from midline")
- Angles: degrees (e.g., "45° from sagittal plane")
- Depths: mm from surface landmark

WHEN quantitative data unavailable, use PRECISE qualitative terms:
- "immediately adjacent to" = touching/abutting
- "within 5 mm of" = very close
- "in proximity to" = nearby but not touching
- "deep to" = below/posterior to
- "superficial to" = above/anterior to

DO NOT fabricate measurements. "approximately 10-15 mm" with citation
is better than "12 mm" without source.
"""

PHASE_STRUCTURE_GUIDANCE = """
## PHASE ORGANIZATION

Choose the structure that fits THIS SPECIFIC PROCEDURE:

COMMON PATTERNS:
1. Standard Open Cranial: Positioning → Approach → Exposure → Core Procedure → Reconstruction → Closure
2. Endoscopic/Endonasal: Setup → Nasal Phase → Sphenoid Phase → Sellar Phase → Reconstruction → Closure
3. Spine: Positioning → Localization → Exposure → Decompression → Instrumentation → Closure
4. Vascular: Positioning → Proximal Control → Dissection → Intervention → Reperfusion → Closure
5. Functional/Awake: Setup → Mapping → Stimulation → Resection → Confirmation → Closure

RULES:
- Use 3-10 phases as the procedure demands
- DO NOT force-fit into 6 phases if the procedure naturally has 4 or 8
- Phase names should describe THIS procedure's actual workflow
- Each phase should represent a logical surgical stage
"""


# =============================================================================
# Visual Vocabulary (Standardized for BiomedCLIP matching)
# =============================================================================

VISUAL_VOCABULARY = {
    "nerve": "pearly white",
    "dura": "blue-gray",
    "cortex": "salmon pink",
    "fat": "yellow",
    "artery": "red pulsatile",
    "vein": "dark blue/purple",
    "bone": "ivory white",
    "muscle": "red-brown",
    "arachnoid": "glistening translucent",
    "tumor": "gray-tan",
    "csf": "crystal clear",
    "blood": "dark venous or bright arterial",
}

VISUAL_VOCABULARY_PROMPT = """
## VISUAL DESCRIPTION GUIDANCE

Use these as TYPICAL appearances (actual appearance may vary based on pathology, lighting, or tissue state):

| Tissue | Typical Appearance | Variations |
|--------|-------------------|------------|
| Nerve | pearly white | gray when ischemic, yellow if fatty infiltration |
| Dura | blue-gray | thickened/white in chronic pathology, calcified |
| Cortex | salmon pink | pale if edematous, dark if congested |
| Artery | red, pulsatile | pale if vasospasm, atherosclerotic if calcified |
| Vein | dark blue/purple | may be collapsed, thrombosed, or engorged |
| CSF | crystal clear | xanthochromic if old blood, turbid if infected |
| Tumor | gray-tan | varies widely by type - describe actual appearance |
| Bone | ivory white | may be thinned, thickened, or eroded |
| Fat | yellow | may be atrophied or infiltrated |
| Muscle | red-brown | pale if atrophied, dark if hemorrhagic |
| Arachnoid | glistening translucent | may be thickened or scarred |

PRIORITY: Describe what IS ACTUALLY VISIBLE, not what "should" be visible.
If pathology or anatomy alters appearance, describe the actual appearance.
Include qualifiers when appropriate: "appears...", "typically...", "in this case..."
"""


# =============================================================================
# STAGE 1: PERPLEXITY (Literature Discovery)
# =============================================================================

PERPLEXITY_PROMPT = """You are a neurosurgical literature researcher conducting a comprehensive review.

PROCEDURE: {procedure_name}
{region_context}

{complexity_guidance}

Search medical literature and compile ALL available data:

## 1. ANATOMICAL FRAMEWORK
- Rhoton measurements: ALL distances in mm, angles in degrees
- Neurovascular relationships with precise distances
- Safe windows and corridors with dimensions
- Fascial planes and avascular spaces
- Bone landmarks and their relationships

## 2. SURGICAL TECHNIQUE
- Standard approach with eponymous variants (e.g., Yasargil, Kawase)
- Step-by-step technique from major texts
- Instrument specifications for each step
- Key decision points and branch techniques

## 3. DANGER ZONES (EXHAUSTIVE)
For EVERY structure at risk in this corridor:
- Anatomical name
- Exact relationship to surgical trajectory
- Distance from surgical landmarks (mm)
- Consequence of injury
- Avoidance technique

IMPORTANT: Do NOT cap at 3-6 danger zones. Include ALL structures at risk.

## 4. VISUAL LANDMARKS
For major surgical moments:
- What the surgeon sees (color, texture, relationships)
- Expected appearance of normal vs abnormal
- Orientation cues

## 5. COMPLICATIONS & PEARLS
- Published complication rates with citations
- Expert pearls from technique papers
- Common pitfalls

## 6. MEASUREMENTS TABLE
Compile ALL numeric values:
| Landmark | Measurement | Reference |
|----------|-------------|-----------|

## 7. REFERENCES
Full citations: Author (Year). Title. Journal. Volume:Pages.

OUTPUT: Raw comprehensive data. Do not summarize or truncate.
Prioritize: Journal of Neurosurgery, Neurosurgery, Rhoton studies, Yasargil texts.
"""


# =============================================================================
# STAGE 2: GEMINI (Structure into ~100 Steps)
# =============================================================================

GEMINI_PROMPT = """You are organizing neurosurgical literature into a structured procedure outline.

RAW LITERATURE DATA:
<literature>
{perplexity_output}
</literature>

{complexity_guidance}

{step_count_guidance}

{phase_structure_guidance}

TASK: Structure this into a phase/step hierarchy optimized for an illustrated surgical manual.

CRITICAL REQUIREMENTS:
1. Generate steps appropriate for the procedure complexity (see guidance above)
2. Each step MUST have a clear "visual_moment" (what a camera would capture)
3. Group into logical phases as the procedure demands (3-10 phases)
4. Preserve ALL measurements from source data
5. Link danger zones to specific steps by ID when those structures are at risk
6. No generic filler - every step must be actionable and meaningful

OUTPUT FORMAT (strict JSON):

```json
{{
  "title": "Full procedure name",
  "indication": "When to use this approach",
  "patient_selection": "Ideal candidates",

  "phases": [
    {{
      "number": 1,
      "name": "Phase Name",
      "overview": "2-3 sentence phase description",
      "steps": [
        {{
          "id": "1.1",
          "name": "Concise step name",
          "action": "What surgeon does",
          "instrument": "Primary tool",
          "visual_moment": "EXACTLY what is visible in surgical field at this moment - specific structures, colors, relationships",
          "measurements": "Relevant distances/angles from literature (null if none applicable)",
          "danger_zone_ids": [],
          "pearl": null
        }}
      ]
    }}
  ],

  "danger_zones": [
    {{
      "id": "DZ-01",
      "structure": "Anatomical name",
      "location": "Relationship to corridor",
      "distance": "mm from landmark",
      "consequence": "Injury result",
      "avoidance": "Prevention technique"
    }}
  ],

  "measurements": {{
    "landmark_to_landmark": "X mm",
    "angle_name": "Y degrees"
  }},

  "references": ["Author (Year). Title. Journal."]
}}
```

VISUAL_MOMENT REQUIREMENTS:
- Be specific: "Blue-gray dura visible with middle meningeal artery branches" NOT "dura exposed"
- Include instrument position: "Penfield #1 elevating dura from anterior to posterior"
- Include tissue colors: pearly white (nerve), salmon pink (cortex), blue-gray (dura)
- Include spatial relationships: "MCA bifurcation visible deep to Sylvian fissure split"

OPTIONAL FIELDS:
- Set "pearl" to null unless a genuinely useful expert tip exists for this specific step
- Set "measurements" to null if no quantitative data is relevant to this step
- Set "danger_zone_ids" to empty array [] if no critical structures are at risk in this step
- Do NOT force filler content - quality over quantity

Return ONLY valid JSON. No markdown formatting outside the code block.
"""


# =============================================================================
# STAGE 3: CLAUDE (Rich Synthesis with Image Anchors)
# =============================================================================

CLAUDE_PROMPT = """You are an expert neurosurgeon creating publication-quality surgical documentation for an illustrated chapter.

STRUCTURED PROCEDURE DATA:
<procedure_skeleton>
{gemini_output}
</procedure_skeleton>

{complexity_guidance}

{measurement_guidance}

{visual_vocabulary}

TASK: Expand each step into rich content with image anchors for automated image matching.

FOR EACH STEP, GENERATE THE FOLLOWING (include ONLY when relevant and meaningful):

**ALWAYS REQUIRED:**

1. **MANEUVER** (2-3 sentences)
   - Specific instrument
   - Exact action with direction/vector
   - Clear endpoint (when to stop)

2. **VISUAL TARGET** (2-3 sentences) - CRITICAL FOR IMAGE MATCHING
   - Exactly what surgeon sees at this moment
   - Use the visual vocabulary guidance above (describe actual appearance)
   - Texture: smooth, granular, pulsatile, firm
   - Spatial relationships visible in field

3. **IMAGE ANCHORS** (1-3 per step, 0 if step is purely decision/planning)
   For each image opportunity:
   ```json
   {{
     "view_type": "surgical field" | "instrument closeup" | "anatomy diagram" | "orientation overview" | "intraoperative photo" | "cadaver dissection",
     "structures_visible": ["list", "of", "structures"],
     "description": "Detailed natural language description for BiomedCLIP embedding - include colors, textures, spatial relationships, instrument positions",
     "search_query": "Concise 3-5 word query for web image scraper"
   }}
   ```

**INCLUDE WHEN RELEVANT (set to null otherwise):**

4. **SPATIAL** - Include when:
   ✓ Step involves specific measurements (mm, degrees)
   ✓ Trajectory or depth from surface matters
   ✓ Angle of approach is critical
   ✗ OMIT (set to null) for simple actions like "apply bone wax" or "irrigate field"

5. **TACTILE_CUE** - Include when:
   ✓ Tissue resistance guides the action (e.g., "dura feels taut")
   ✓ Bone consistency matters (e.g., "cancellous bone gives way")
   ✓ Palpation is part of the step
   ✗ OMIT when touch provides no actionable feedback

6. **AUDITORY_CUE** - Include when:
   ✓ Drill pitch change indicates cortex breach
   ✓ Suction sound indicates CSF leak
   ✓ Clip applier click confirms closure
   ✗ OMIT for silent steps (most dissection, retraction)

7. **DANGER_ZONES** - Include when:
   ✓ Structures at risk are within the current surgical field
   ✓ Reference by ID (e.g., ["DZ-01"])
   ✗ OMIT (empty array []) for steps with no nearby critical structures

8. **PEARL** - Include when:
   ✓ An expert tip genuinely improves outcomes
   ✓ A non-obvious technique makes the step easier
   ✗ OMIT (set to null) rather than force a generic tip

9. **BAILOUT** - Include when:
   ✓ A specific complication is possible at this step
   ✓ A rescue maneuver exists
   ✗ OMIT (set to null) if no step-specific bailout exists

OUTPUT FORMAT (strict JSON):

```json
{{
  "procedure": {{
    "title": "...",
    "indication": "...",
    "patient_selection": "...",

    "phases": [
      {{
        "number": 1,
        "name": "...",
        "overview": "...",
        "phase_image": null,
        "steps": [
          {{
            "id": "1.1",
            "name": "...",
            "maneuver": "REQUIRED: Action with instrument and endpoint",
            "instrument": "REQUIRED: Primary tool used",
            "visual_target": "REQUIRED: What surgeon sees with colors/textures",
            "image_anchors": [{{...}}],
            "spatial": null,
            "tactile_cue": null,
            "auditory_cue": null,
            "danger_zones": [],
            "pearl": null,
            "bailout": null
          }}
        ]
      }}
    ],

    "danger_zones": [
      {{
        "id": "DZ-01",
        "structure": "...",
        "location": "...",
        "distance": "...",
        "consequence": "...",
        "avoidance": "...",
        "image_anchor": {{...}}
      }}
    ],

    "measurements": {{}},
    "references": []
  }}
}}
```

QUALITY REQUIREMENTS:
- Let the procedure determine the image_anchor count (simple: 40-60, standard: 70-100, complex: 100-150)
- visual_target must be specific enough for BiomedCLIP to match surgical photos
- Every major structure manipulation needs an image anchor
- Include anatomical diagrams for complex spatial relationships
- Include instrument closeups for specialized tools

CRITICAL - OPTIONAL FIELDS:
- Set optional fields to `null` (not empty string "") when not applicable
- Do NOT include filler text like "No specific auditory cues" or "The surgeon feels nothing notable"
- An empty field is BETTER than forced irrelevant content
- phase_image: Include ONLY for phases needing visual orientation (not positioning/setup phases)

Return ONLY valid JSON. No text before or after the JSON block.
"""


# =============================================================================
# SINGLE-MODEL VARIANT (Claude with Web Search)
# =============================================================================

CLAUDE_SINGLE_PROMPT = """You are an expert neurosurgeon creating publication-quality surgical documentation.

PROCEDURE: {procedure_name}
{region_context}

{complexity_guidance}

{step_count_guidance}

{measurement_guidance}

{visual_vocabulary}

Generate a comprehensive procedural review with:
- Steps appropriate for the procedure complexity (see guidance above)
- Group into logical phases as the procedure demands (3-10 phases)
- Each step with visual_target (what surgeon sees - describe actual appearance)
- image_anchors per step for automated image matching (0 for decision steps, 1-3 for action steps)
- Include danger zones ONLY when structures are at risk
- Include measurements when available from literature

OUTPUT FORMAT: Return a JSON object with this structure:
{{
  "procedure": {{
    "title": "Full procedure name",
    "indication": "When to use this approach",
    "patient_selection": "Ideal candidates",
    "phases": [
      {{
        "number": 1,
        "name": "Phase Name",
        "overview": "Phase description",
        "phase_image": null,
        "steps": [
          {{
            "id": "1.1",
            "name": "Step name",
            "maneuver": "REQUIRED: Action with instrument and endpoint",
            "instrument": "REQUIRED: Primary tool",
            "visual_target": "REQUIRED: What surgeon sees with colors",
            "image_anchors": [{{...}}],
            "spatial": null,
            "tactile_cue": null,
            "auditory_cue": null,
            "danger_zones": [],
            "pearl": null,
            "bailout": null
          }}
        ]
      }}
    ],
    "danger_zones": [
      {{
        "id": "DZ-01",
        "structure": "Anatomical name",
        "location": "Relationship to corridor",
        "distance": "mm from landmark (null if unavailable)",
        "consequence": "Injury result",
        "avoidance": "Prevention technique",
        "image_anchor": null
      }}
    ],
    "measurements": {{}},
    "references": ["Author (Year). Title. Journal."]
  }}
}}

CRITICAL - OPTIONAL FIELDS:
- Set to null (not "") when not relevant: spatial, tactile_cue, auditory_cue, pearl, bailout
- Set danger_zones to [] when no structures at risk in that step
- Set phase_image to null for non-visual phases (positioning, setup)
- Do NOT include filler text - an empty field is BETTER than forced content
- REQUIRED for every step: maneuver, instrument, visual_target, image_anchors (can be [])

Return ONLY valid JSON.
"""


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def _format_complexity_guidance(complexity: str = "standard", target_level: str = "fellow") -> str:
    """Format complexity guidance with specific values."""
    return COMPLEXITY_GUIDANCE.format(
        complexity=complexity.upper(),
        target_level=target_level.upper()
    )


def get_prompts(
    procedure_name: str,
    region_hint: Optional[str] = None,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> dict:
    """
    Generate all cascade prompts for a procedure.

    Args:
        procedure_name: Full procedure name
        region_hint: Optional anatomical region context
        complexity: "standard" | "complex" | "revision"
        target_level: "resident" | "fellow" | "attending"

    Returns:
        dict with prompts for each stage
    """
    region_context = f"Region: {region_hint}" if region_hint else ""
    complexity_guidance = _format_complexity_guidance(complexity, target_level)

    return {
        "perplexity": PERPLEXITY_PROMPT.format(
            procedure_name=procedure_name,
            region_context=region_context,
            complexity_guidance=complexity_guidance
        ),
        "gemini": GEMINI_PROMPT,  # Requires perplexity_output + complexity substitution
        "claude": CLAUDE_PROMPT,  # Requires gemini_output + complexity substitution
        "single_model": CLAUDE_SINGLE_PROMPT.format(
            procedure_name=procedure_name,
            region_context=region_context,
            complexity_guidance=complexity_guidance,
            step_count_guidance=STEP_COUNT_GUIDANCE,
            measurement_guidance=MEASUREMENT_GUIDANCE,
            visual_vocabulary=VISUAL_VOCABULARY_PROMPT
        )
    }


def format_perplexity_prompt(
    procedure_name: str,
    region_hint: Optional[str] = None,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> str:
    """Format Perplexity prompt for Stage 1"""
    region_context = f"Region: {region_hint}" if region_hint else ""
    complexity_guidance = _format_complexity_guidance(complexity, target_level)
    return PERPLEXITY_PROMPT.format(
        procedure_name=procedure_name,
        region_context=region_context,
        complexity_guidance=complexity_guidance
    )


def format_gemini_prompt(
    perplexity_output: str,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> str:
    """Format Gemini prompt with Perplexity output for Stage 2"""
    complexity_guidance = _format_complexity_guidance(complexity, target_level)
    return GEMINI_PROMPT.format(
        perplexity_output=perplexity_output,
        complexity_guidance=complexity_guidance,
        step_count_guidance=STEP_COUNT_GUIDANCE,
        phase_structure_guidance=PHASE_STRUCTURE_GUIDANCE
    )


def format_claude_prompt(
    gemini_output: str,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> str:
    """Format Claude prompt with Gemini output for Stage 3"""
    complexity_guidance = _format_complexity_guidance(complexity, target_level)
    return CLAUDE_PROMPT.format(
        gemini_output=gemini_output,
        complexity_guidance=complexity_guidance,
        measurement_guidance=MEASUREMENT_GUIDANCE,
        visual_vocabulary=VISUAL_VOCABULARY_PROMPT
    )


def format_single_model_prompt(
    procedure_name: str,
    region_hint: Optional[str] = None,
    complexity: str = "standard",
    target_level: str = "fellow"
) -> str:
    """Format single-model Claude prompt (no cascade)"""
    region_context = f"Region: {region_hint}" if region_hint else ""
    complexity_guidance = _format_complexity_guidance(complexity, target_level)
    return CLAUDE_SINGLE_PROMPT.format(
        procedure_name=procedure_name,
        region_context=region_context,
        complexity_guidance=complexity_guidance,
        step_count_guidance=STEP_COUNT_GUIDANCE,
        measurement_guidance=MEASUREMENT_GUIDANCE,
        visual_vocabulary=VISUAL_VOCABULARY_PROMPT
    )
