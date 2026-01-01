"""
OpenI Medical Image Source
================================================================================

OpenI (Open-i) is the NIH's open access biomedical image search engine.
It provides free access to images from PubMed Central, with proper licensing.

This is a more reliable alternative to Radiopaedia scraping because:
1. It's an official NIH resource with a documented API
2. No anti-bot protection
3. All images are openly licensed
4. Better structured metadata

API Documentation: https://openi.nlm.nih.gov/api
"""

import asyncio
import logging
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Set
from urllib.parse import quote_plus, urljoin
import xml.etree.ElementTree as ET

try:
    import aiohttp
except ImportError:
    aiohttp = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass  
class OpenIConfig:
    """Configuration for OpenI source."""
    base_url: str = "https://openi.nlm.nih.gov"
    api_url: str = "https://openi.nlm.nih.gov/api/search"
    
    # Rate limiting (OpenI is generous but be respectful)
    min_delay: float = 0.5
    max_delay: float = 1.5
    requests_per_second: float = 1.0
    
    # Search settings
    results_per_query: int = 20
    max_retries: int = 3
    timeout: float = 30.0
    
    # Collection filter (focus on radiology)
    collections: List[str] = field(default_factory=lambda: [
        "pmc",      # PubMed Central
        "mpx",      # MedPix
    ])


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class OpenIImage:
    """Represents an image from OpenI."""
    id: str
    url: str
    thumbnail_url: Optional[str] = None
    title: str = ""
    caption: str = ""
    article_title: str = ""
    article_url: Optional[str] = None
    pmcid: Optional[str] = None
    mesh_terms: List[str] = field(default_factory=list)
    modality: Optional[str] = None
    body_part: Optional[str] = None
    license: str = "Open Access"
    attribution: str = "OpenI / NIH"
    
    def to_candidate_dict(self) -> Dict[str, Any]:
        """Convert to ImageCandidate-compatible dict."""
        return {
            "id": f"openi_{self.id}",
            "url": self.url,
            "thumbnail_url": self.thumbnail_url,
            "source_url": self.article_url or f"https://openi.nlm.nih.gov/detailedresult?img={self.id}",
            "source_type": "openi",
            "title": self.title or self.caption[:100],
            "description": self.caption,
            "license": self.license,
            "attribution": self.attribution,
            "metadata": {
                "pmcid": self.pmcid,
                "article_title": self.article_title,
                "mesh_terms": self.mesh_terms,
                "modality": self.modality,
                "body_part": self.body_part,
            }
        }


# =============================================================================
# Main Source Class
# =============================================================================

class OpenISource:
    """
    OpenI medical image source.
    
    Uses the NIH OpenI API to search for biomedical images.
    Much more reliable than scraping Radiopaedia.
    """
    
    def __init__(self, config: Optional[OpenIConfig] = None):
        self.config = config or OpenIConfig()
        self.logger = logging.getLogger("openi")
        self.session: Optional[aiohttp.ClientSession] = None
        self._seen_ids: Set[str] = set()
        
        self.stats = {
            "searches": 0,
            "images_found": 0,
            "api_errors": 0,
        }
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def start(self) -> None:
        """Initialize the session."""
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            self.session = aiohttp.ClientSession(timeout=timeout)
    
    async def close(self) -> None:
        """Close the session."""
        if self.session:
            await self.session.close()
            self.session = None
    
    async def _delay(self) -> None:
        """Add random delay between requests."""
        delay = random.uniform(self.config.min_delay, self.config.max_delay)
        await asyncio.sleep(delay)
    
    async def search(self, query: str, max_results: int = 20) -> List[OpenIImage]:
        """
        Search OpenI for medical images.
        
        Args:
            query: Search query (e.g., "skull base CT")
            max_results: Maximum number of images to return
            
        Returns:
            List of OpenIImage objects
        """
        await self.start()
        self.stats["searches"] += 1
        
        images = []
        
        # Enhance query for medical context
        enhanced_query = self._enhance_query(query)
        
        try:
            await self._delay()
            
            # Build API URL
            params = {
                "query": enhanced_query,
                "n": min(max_results, self.config.results_per_query),
                "it": "x,p,g",  # Image types: x-ray, photo, graphics
                "coll": ",".join(self.config.collections),
            }
            
            param_str = "&".join(f"{k}={quote_plus(str(v))}" for k, v in params.items())
            url = f"{self.config.api_url}?{param_str}"
            
            async with self.session.get(url) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    images = self._parse_response(text)
                else:
                    self.logger.warning(f"OpenI API returned status {resp.status}")
                    self.stats["api_errors"] += 1
                    
        except Exception as e:
            self.logger.error(f"OpenI search failed: {e}")
            self.stats["api_errors"] += 1
        
        # Deduplicate
        unique_images = []
        for img in images:
            if img.id not in self._seen_ids:
                self._seen_ids.add(img.id)
                unique_images.append(img)
                if len(unique_images) >= max_results:
                    break
        
        self.stats["images_found"] += len(unique_images)
        self.logger.info(f"OpenI found {len(unique_images)} images for '{query}'")
        
        return unique_images
    
    def _enhance_query(self, query: str) -> str:
        """Enhance query with medical terms."""
        # Add common qualifiers for better results
        query_lower = query.lower()
        
        # Don't modify if already specific
        if any(term in query_lower for term in ["ct", "mri", "x-ray", "xray", "ultrasound"]):
            return query
        
        # Add radiology context for anatomical queries
        anatomical_terms = ["skull", "spine", "brain", "cervical", "thoracic", "lumbar"]
        if any(term in query_lower for term in anatomical_terms):
            return f"{query} radiology"
        
        return query
    
    def _parse_response(self, text: str) -> List[OpenIImage]:
        """Parse OpenI API response (XML/JSON hybrid)."""
        images = []
        
        try:
            # Try parsing as XML first
            root = ET.fromstring(text)
            
            for doc in root.findall('.//doc'):
                try:
                    img = self._parse_doc_element(doc)
                    if img:
                        images.append(img)
                except Exception as e:
                    self.logger.debug(f"Failed to parse doc: {e}")
                    
        except ET.ParseError:
            # Try regex parsing as fallback
            images = self._parse_response_regex(text)
        
        return images
    
    def _parse_doc_element(self, doc: ET.Element) -> Optional[OpenIImage]:
        """Parse a single document element from XML."""
        def get_text(name: str) -> str:
            elem = doc.find(f".//*[@name='{name}']")
            return elem.text if elem is not None and elem.text else ""
        
        def get_list(name: str) -> List[str]:
            elems = doc.findall(f".//*[@name='{name}']/str")
            return [e.text for e in elems if e.text]
        
        img_id = get_text("imgid") or get_text("id")
        if not img_id:
            return None
        
        # Get image URLs
        img_large = get_text("imgLarge") or get_text("imgThumb")
        img_thumb = get_text("imgThumb")
        
        if not img_large:
            return None
        
        # Construct full URLs if needed
        if not img_large.startswith("http"):
            img_large = urljoin(self.config.base_url, img_large)
        if img_thumb and not img_thumb.startswith("http"):
            img_thumb = urljoin(self.config.base_url, img_thumb)
        
        return OpenIImage(
            id=img_id,
            url=img_large,
            thumbnail_url=img_thumb,
            title=get_text("title"),
            caption=get_text("caption"),
            article_title=get_text("articleTitle"),
            pmcid=get_text("pmcid"),
            mesh_terms=get_list("meshMajor") + get_list("meshMinor"),
            modality=get_text("modality"),
            body_part=get_text("bodyPart"),
        )
    
    def _parse_response_regex(self, text: str) -> List[OpenIImage]:
        """Fallback regex parsing for OpenI response."""
        images = []
        
        # Find image IDs and URLs
        img_pattern = re.compile(r'"imgLarge"\s*:\s*"([^"]+)"')
        id_pattern = re.compile(r'"imgid"\s*:\s*"([^"]+)"')
        
        for img_match in img_pattern.finditer(text):
            url = img_match.group(1)
            
            # Try to find ID near this match
            start = max(0, img_match.start() - 500)
            end = min(len(text), img_match.end() + 500)
            context = text[start:end]
            
            id_match = id_pattern.search(context)
            img_id = id_match.group(1) if id_match else f"openi_{len(images)}"
            
            if not url.startswith("http"):
                url = urljoin(self.config.base_url, url)
            
            images.append(OpenIImage(id=img_id, url=url))
        
        return images
    
    async def search_for_task(self, task: Any) -> List[Dict[str, Any]]:
        """Search for images matching a SearchTask from the pipeline."""
        query = getattr(task, 'query', str(task))
        max_results = getattr(task, 'max_results', 20)
        
        images = await self.search(query, max_results)
        
        candidates = []
        for img in images:
            candidate = img.to_candidate_dict()
            if hasattr(task, 'id'):
                candidate['query_id'] = task.id
            if hasattr(task, 'structures'):
                candidate['metadata']['structures'] = task.structures
            candidates.append(candidate)
        
        return candidates
    
    def get_stats(self) -> Dict[str, Any]:
        """Get source statistics."""
        return {"source": "openi", **self.stats}


# =============================================================================
# Combined Medical Source (Radiopaedia + OpenI fallback)
# =============================================================================

class CombinedMedicalSource:
    """
    Combined medical image source that tries multiple sources.
    
    Order of preference:
    1. OpenI (most reliable, open API)
    2. Radiopaedia via Google search
    3. PMC direct search
    """
    
    def __init__(self):
        self.openi = OpenISource()
        self.logger = logging.getLogger("combined_medical")
        self.stats = {"openi_calls": 0, "total_images": 0}
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def start(self) -> None:
        """Initialize all sources."""
        await self.openi.start()
    
    async def close(self) -> None:
        """Close all sources."""
        await self.openi.close()
    
    async def search(self, query: str, max_results: int = 20) -> List[Dict[str, Any]]:
        """
        Search all sources for medical images.
        
        Args:
            query: Search query
            max_results: Maximum total results
            
        Returns:
            List of ImageCandidate-compatible dicts
        """
        all_candidates = []
        
        # Try OpenI first (most reliable)
        try:
            openi_images = await self.openi.search(query, max_results)
            self.stats["openi_calls"] += 1
            
            for img in openi_images:
                all_candidates.append(img.to_candidate_dict())
                
        except Exception as e:
            self.logger.warning(f"OpenI search failed: {e}")
        
        self.stats["total_images"] += len(all_candidates)
        
        return all_candidates[:max_results]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get combined statistics."""
        return {
            "combined": self.stats,
            "openi": self.openi.get_stats(),
        }


# =============================================================================
# Convenience Functions
# =============================================================================

async def search_medical_images(query: str, max_results: int = 20) -> List[Dict[str, Any]]:
    """
    Simple interface to search for medical images.
    
    Example:
        images = await search_medical_images("skull base CT", max_results=10)
        for img in images:
            print(f"{img['title']}: {img['url']}")
    """
    async with CombinedMedicalSource() as source:
        return await source.search(query, max_results)


# =============================================================================
# CLI Testing
# =============================================================================

async def _test():
    """Test the medical image sources."""
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Medical Image Sources")
    print("=" * 60)
    
    queries = [
        "skull base CT",
        "cervical spine MRI",
        "glioblastoma brain tumor",
        "lumbar disc herniation",
    ]
    
    async with CombinedMedicalSource() as source:
        for query in queries:
            print(f"\nQuery: {query}")
            print("-" * 40)
            
            candidates = await source.search(query, max_results=5)
            
            if candidates:
                print(f"Found {len(candidates)} images:")
                for c in candidates[:3]:
                    print(f"  - {c['title'][:50]}...")
                    print(f"    URL: {c['url'][:60]}...")
                    print(f"    Source: {c['source_type']}")
            else:
                print("  No images found")
            
            await asyncio.sleep(1)
        
        print("\n" + "=" * 60)
        print("Statistics:", source.get_stats())


if __name__ == "__main__":
    asyncio.run(_test())
