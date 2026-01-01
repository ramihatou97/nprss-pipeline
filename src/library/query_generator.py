"""
Query Generator

Converts Impeccable VisualDescription objects into optimized
search queries for each image source.

Uses Claude to generate targeted queries based on:
- Expected view
- Anatomical landmarks
- Instruments
- Danger zones

Usage:
    generator = QueryGenerator()
    queries = await generator.generate_queries(substep)
    # Returns: {"atlas_query": "...", "pmc_query": "...", ...}
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class GeneratedQueries:
    """Container for generated search queries."""
    atlas_query: str = ""
    rhoton_section: str = ""
    pmc_query: str = ""
    sketchfab_query: str = ""
    google_query: str = ""
    radiopaedia_query: str = ""
    
    # Metadata
    substep_number: str = ""
    substep_title: str = ""
    anatomical_region: str = ""
    
    def to_dict(self) -> Dict[str, str]:
        return {
            "atlas_query": self.atlas_query,
            "rhoton_section": self.rhoton_section,
            "pmc_query": self.pmc_query,
            "sketchfab_query": self.sketchfab_query,
            "google_query": self.google_query,
            "radiopaedia_query": self.radiopaedia_query,
        }


# Rhoton Collection section mapping
RHOTON_SECTIONS = {
    "skull_base": ["middle_fossa", "anterior_fossa", "posterior_fossa"],
    "cerebral": ["sylvian_fissure", "lateral_ventricle", "third_ventricle"],
    "vascular": ["circle_of_willis", "carotid", "vertebrobasilar"],
    "cranial_nerves": ["optic", "oculomotor", "trigeminal", "facial", "vestibulocochlear"],
    "spine": ["cervical", "thoracic", "lumbar"],
    "cavernous": ["cavernous_sinus", "sella"],
}


QUERY_GENERATION_PROMPT = """You are a neurosurgical imaging expert. Given the following surgical substep information, generate optimal search queries for different image sources.

SUBSTEP INFORMATION:
-------------------
Title: {substep_title}
Number: {substep_number}
Anatomical Region: {anatomical_region}

Expected Visual:
{expected_view}

Key Landmarks:
{landmarks}

Color Cues:
{color_cues}

Warning Signs:
{warning_signs}

Instruments:
{instruments}

Danger Zones:
{danger_zones}
-------------------

Generate targeted search queries optimized for each source. Each query should be concise and use medical terminology.

Return a JSON object with these exact keys:
{{
    "atlas_query": "query for neurosurgical atlas (use procedure/anatomy terms)",
    "rhoton_section": "most relevant Rhoton Collection section name (e.g., 'middle_fossa', 'cavernous_sinus', 'sylvian_fissure')",
    "pmc_query": "PubMed Central search query (medical/anatomical terms)",
    "sketchfab_query": "3D model search (anatomy/skull terms)",
    "google_query": "general image search (include 'surgical anatomy' or 'neurosurgery')",
    "radiopaedia_query": "radiology search query"
}}

Return ONLY the JSON object, no other text."""


class QueryGenerator:
    """
    Generate optimized search queries from Impeccable visual descriptions.
    
    Uses Claude to understand the surgical context and generate
    queries tailored for each image source's strengths.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self._client = None
    
    def _get_client(self):
        """Lazy-load Anthropic client."""
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client
    
    async def generate_queries(
        self,
        substep_title: str,
        substep_number: str,
        expected_view: str,
        landmarks: List[str] = None,
        color_cues: str = "",
        warning_signs: List[str] = None,
        instruments: List[str] = None,
        danger_zones: List[str] = None,
        anatomical_region: str = ""
    ) -> GeneratedQueries:
        """
        Generate search queries from visual description components.
        
        Args:
            substep_title: Title of the surgical substep
            substep_number: Substep number (e.g., "5.2")
            expected_view: Description of expected visual appearance
            landmarks: List of anatomical landmarks to look for
            color_cues: Color-based recognition cues
            warning_signs: Visual warning signs
            instruments: Instruments that might be visible
            danger_zones: Relevant danger zone names
            anatomical_region: Overall anatomical region
            
        Returns:
            GeneratedQueries with optimized queries for each source
        """
        landmarks = landmarks or []
        warning_signs = warning_signs or []
        instruments = instruments or []
        danger_zones = danger_zones or []
        
        prompt = QUERY_GENERATION_PROMPT.format(
            substep_title=substep_title,
            substep_number=substep_number,
            anatomical_region=anatomical_region,
            expected_view=expected_view,
            landmarks=", ".join(landmarks) if landmarks else "Not specified",
            color_cues=color_cues or "Not specified",
            warning_signs=", ".join(warning_signs) if warning_signs else "Not specified",
            instruments=", ".join(instruments) if instruments else "Not specified",
            danger_zones=", ".join(danger_zones) if danger_zones else "Not specified"
        )
        
        try:
            import asyncio
            
            client = self._get_client()
            
            # Run synchronous API call in executor
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}]
                )
            )
            
            content = response.content[0].text
            
            # Parse JSON response
            queries_dict = self._parse_json_response(content)
            
            return GeneratedQueries(
                atlas_query=queries_dict.get("atlas_query", ""),
                rhoton_section=queries_dict.get("rhoton_section", ""),
                pmc_query=queries_dict.get("pmc_query", ""),
                sketchfab_query=queries_dict.get("sketchfab_query", ""),
                google_query=queries_dict.get("google_query", ""),
                radiopaedia_query=queries_dict.get("radiopaedia_query", ""),
                substep_number=substep_number,
                substep_title=substep_title,
                anatomical_region=anatomical_region
            )
            
        except Exception as e:
            logger.error(f"Query generation failed: {e}")
            # Return fallback queries
            return self._generate_fallback_queries(
                substep_title, substep_number, landmarks, anatomical_region
            )
    
    async def generate_queries_from_substep(self, substep) -> GeneratedQueries:
        """
        Generate queries directly from an ImpeccableSubstep object.
        
        Args:
            substep: ImpeccableSubstep object with visual description
            
        Returns:
            GeneratedQueries
        """
        visual = substep.visual
        
        return await self.generate_queries(
            substep_title=substep.title,
            substep_number=substep.number,
            expected_view=visual.expected_view if visual else "",
            landmarks=visual.landmarks if visual else [],
            color_cues=visual.color_cues if visual else "",
            warning_signs=visual.warning_signs if visual else [],
            instruments=[substep.the_maneuver.instrument] if substep.the_maneuver else [],
            danger_zones=substep.danger_zone_refs or [],
            anatomical_region=getattr(substep, 'anatomical_region', '')
        )
    
    def _parse_json_response(self, content: str) -> Dict[str, str]:
        """Parse JSON from LLM response."""
        import re
        
        # Try direct parse
        try:
            return json.loads(content)
        except:
            pass
        
        # Try extracting from markdown code block
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Try finding JSON object
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass
        
        logger.warning(f"Could not parse JSON from response: {content[:200]}")
        return {}
    
    def _generate_fallback_queries(
        self,
        substep_title: str,
        substep_number: str,
        landmarks: List[str],
        anatomical_region: str
    ) -> GeneratedQueries:
        """Generate simple fallback queries without LLM."""
        
        # Clean title for query
        clean_title = substep_title.lower().replace("_", " ")
        
        # Determine Rhoton section from region
        rhoton_section = ""
        for region, sections in RHOTON_SECTIONS.items():
            if region in anatomical_region.lower():
                rhoton_section = sections[0]
                break
        
        # Build landmark string
        landmark_str = " ".join(landmarks[:3]) if landmarks else ""
        
        return GeneratedQueries(
            atlas_query=f"{clean_title} surgical",
            rhoton_section=rhoton_section or "skull_base",
            pmc_query=f"{clean_title} anatomy {landmark_str}".strip(),
            sketchfab_query=f"{anatomical_region} anatomy 3d" if anatomical_region else "skull base 3d",
            google_query=f"{clean_title} neurosurgery anatomy",
            radiopaedia_query=f"{anatomical_region} anatomy" if anatomical_region else clean_title,
            substep_number=substep_number,
            substep_title=substep_title,
            anatomical_region=anatomical_region
        )
    
    def generate_queries_sync(self, *args, **kwargs) -> GeneratedQueries:
        """Synchronous wrapper."""
        import asyncio
        return asyncio.run(self.generate_queries(*args, **kwargs))


# Batch query generation for efficiency
async def generate_queries_batch(
    substeps: List,  # List of ImpeccableSubstep
    generator: Optional[QueryGenerator] = None
) -> Dict[str, GeneratedQueries]:
    """
    Generate queries for multiple substeps in parallel.
    
    Args:
        substeps: List of ImpeccableSubstep objects
        generator: Optional QueryGenerator instance
        
    Returns:
        Dict mapping substep number to GeneratedQueries
    """
    import asyncio
    
    generator = generator or QueryGenerator()
    
    tasks = []
    for substep in substeps:
        tasks.append(generator.generate_queries_from_substep(substep))
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    queries_map = {}
    for substep, result in zip(substeps, results):
        if isinstance(result, GeneratedQueries):
            queries_map[substep.number] = result
        else:
            logger.error(f"Query generation failed for {substep.number}: {result}")
            queries_map[substep.number] = generator._generate_fallback_queries(
                substep.title, substep.number,
                substep.visual.landmarks if substep.visual else [],
                getattr(substep, 'anatomical_region', '')
            )
    
    return queries_map
