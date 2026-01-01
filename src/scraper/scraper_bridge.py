"""
Python → Node.js Scraper Bridge

Allows Python code to invoke the Node.js Playwright scraper
for on-demand image acquisition.

Usage:
    bridge = ScraperBridge()
    images = await bridge.scrape_targeted(queries)
"""

import asyncio
import json
import subprocess
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ScrapedImage:
    """Represents a scraped image with metadata."""
    filename: str
    filepath: str
    url: str
    description: str
    source: str
    section: str
    size: int = 0


@dataclass
class ScrapeResult:
    """Result of a scraping operation."""
    success: bool
    images: List[ScrapedImage] = field(default_factory=list)
    source: str = ""
    query: str = ""
    error: Optional[str] = None
    elapsed_seconds: float = 0.0


class ScraperBridge:
    """
    Bridge between Python pipeline and Node.js scraper.
    
    Provides:
    1. Targeted scraping for specific queries
    2. Full library building
    3. Single-source scraping
    """
    
    def __init__(
        self,
        scraper_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        node_executable: str = "node"
    ):
        self.scraper_path = scraper_path or Path(__file__).parent / "scraper.js"
        self.output_dir = output_dir or Path("./scraped_images")
        self.node_executable = node_executable
        
        # Verify scraper exists
        if not self.scraper_path.exists():
            raise FileNotFoundError(f"Scraper not found: {self.scraper_path}")
    
    async def scrape_targeted(
        self,
        queries: Dict[str, str],
        max_per_source: int = 20
    ) -> List[ScrapedImage]:
        """
        Scrape images for specific queries from multiple sources.
        
        Args:
            queries: Dict mapping source type to search query
                     e.g., {"atlas": "pterional", "pmc": "MCA aneurysm"}
            max_per_source: Maximum images per source
            
        Returns:
            List of ScrapedImage objects
        """
        all_images = []
        
        tasks = []
        for source, query in queries.items():
            if source == "atlas_query":
                tasks.append(self._scrape_atlas(query, max_per_source))
            elif source == "pmc_query":
                tasks.append(self._scrape_pmc(query, max_per_source))
            elif source == "sketchfab_query":
                tasks.append(self._scrape_sketchfab(query, max_per_source))
            elif source == "google_query":
                tasks.append(self._scrape_google(query, max_per_source))
            elif source == "rhoton_section":
                tasks.append(self._scrape_rhoton_section(query))
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, ScrapeResult) and result.success:
                all_images.extend(result.images)
            elif isinstance(result, Exception):
                logger.error(f"Scrape task failed: {result}")
        
        return all_images
    
    async def _run_scraper_command(
        self,
        method: str,
        args: Dict[str, Any]
    ) -> ScrapeResult:
        """Run a scraper command via Node.js subprocess."""
        
        # Create command script
        command_script = f"""
const {{ NeuroImageScraper }} = require('{self.scraper_path}');

(async () => {{
    const scraper = new NeuroImageScraper({{
        baseDir: '{self.output_dir}',
        pageConcurrency: 2,
        downloadConcurrency: 5
    }});
    
    try {{
        await scraper.init();
        const result = await scraper.{method}({json.dumps(args)});
        await scraper.close();
        console.log(JSON.stringify({{ success: true, result }}));
    }} catch (error) {{
        await scraper.close().catch(() => {{}});
        console.log(JSON.stringify({{ success: false, error: error.message }}));
    }}
}})();
"""
        
        try:
            process = await asyncio.create_subprocess_exec(
                self.node_executable,
                "-e",
                command_script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=300  # 5 minute timeout
            )
            
            output = stdout.decode().strip()
            
            # Find JSON in output (may have other console output)
            for line in output.split('\n'):
                if line.startswith('{'):
                    try:
                        data = json.loads(line)
                        if data.get('success'):
                            images = self._parse_images(data.get('result', []))
                            return ScrapeResult(
                                success=True,
                                images=images,
                                source=method
                            )
                        else:
                            return ScrapeResult(
                                success=False,
                                error=data.get('error', 'Unknown error')
                            )
                    except json.JSONDecodeError:
                        continue
            
            return ScrapeResult(
                success=False,
                error=f"No valid JSON output: {output[:200]}"
            )
            
        except asyncio.TimeoutError:
            return ScrapeResult(success=False, error="Scraper timeout")
        except Exception as e:
            return ScrapeResult(success=False, error=str(e))
    
    def _parse_images(self, result: Any) -> List[ScrapedImage]:
        """Parse scraper result into ScrapedImage objects."""
        images = []
        
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    images.append(ScrapedImage(
                        filename=item.get('filename', ''),
                        filepath=item.get('filepath', str(self.output_dir / item.get('filename', ''))),
                        url=item.get('url', ''),
                        description=item.get('description', ''),
                        source=item.get('source', 'unknown'),
                        section=item.get('section', ''),
                        size=item.get('size', 0)
                    ))
        
        return images
    
    async def _scrape_atlas(self, query: str, max_images: int) -> ScrapeResult:
        """Scrape Neurosurgical Atlas for specific topic."""
        logger.info(f"Scraping Neurosurgical Atlas: {query}")
        
        # Use synchronous subprocess for reliability
        return await self._run_node_scraper(
            "scrapeNeurosurgicalAtlas",
            [query],
            "atlas"
        )
    
    async def _scrape_pmc(self, query: str, max_images: int) -> ScrapeResult:
        """Scrape PubMed Central."""
        logger.info(f"Scraping PMC: {query}")
        
        return await self._run_node_scraper(
            "scrapePubMedCentral",
            [query, max_images],
            "pmc"
        )
    
    async def _scrape_sketchfab(self, query: str, max_images: int) -> ScrapeResult:
        """Scrape Sketchfab 3D models."""
        logger.info(f"Scraping Sketchfab: {query}")
        
        return await self._run_node_scraper(
            "scrapeSketchfab",
            [f"https://sketchfab.com/search?q={query}&type=models", max_images],
            "sketchfab"
        )
    
    async def _scrape_google(self, query: str, max_images: int) -> ScrapeResult:
        """Scrape Google Images."""
        logger.info(f"Scraping Google Images: {query}")
        
        return await self._run_node_scraper(
            "scrapeGoogleImages",
            [query, max_images],
            "google"
        )
    
    async def _scrape_rhoton_section(self, section: str) -> ScrapeResult:
        """Scrape specific Rhoton Collection section."""
        logger.info(f"Scraping Rhoton section: {section}")
        
        return await self._run_node_scraper(
            "scrapeRhotonCollection",
            [],
            "rhoton"
        )
    
    async def _run_node_scraper(
        self,
        method: str,
        args: List[Any],
        source: str
    ) -> ScrapeResult:
        """Execute Node.js scraper method."""
        
        args_str = ", ".join(json.dumps(a) for a in args)
        
        script = f"""
const {{ NeuroImageScraper }} = require('{self.scraper_path.absolute()}');

(async () => {{
    const scraper = new NeuroImageScraper({{
        baseDir: '{self.output_dir.absolute()}',
        pageConcurrency: 2,
        downloadConcurrency: 5
    }});
    
    try {{
        await scraper.init();
        const result = await scraper.{method}({args_str});
        await scraper.close();
        
        // Output result as JSON
        console.log('__RESULT_START__');
        console.log(JSON.stringify({{
            success: true,
            images: scraper.masterMetadata.sections || {{}},
            stats: scraper.stats
        }}));
        console.log('__RESULT_END__');
    }} catch (error) {{
        try {{ await scraper.close(); }} catch {{}}
        console.log('__RESULT_START__');
        console.log(JSON.stringify({{ success: false, error: error.message }}));
        console.log('__RESULT_END__');
    }}
}})();
"""
        
        try:
            process = await asyncio.create_subprocess_exec(
                self.node_executable,
                "-e",
                script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.scraper_path.parent)
            )
            
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=600  # 10 minute timeout
            )
            
            output = stdout.decode()
            
            # Extract JSON between markers
            if '__RESULT_START__' in output and '__RESULT_END__' in output:
                start = output.index('__RESULT_START__') + len('__RESULT_START__')
                end = output.index('__RESULT_END__')
                json_str = output[start:end].strip()
                
                data = json.loads(json_str)
                
                if data.get('success'):
                    # Flatten images from sections
                    all_images = []
                    sections = data.get('images', {})
                    
                    for section_name, section_data in sections.items():
                        if isinstance(section_data, list):
                            for img in section_data:
                                if isinstance(img, dict):
                                    all_images.append(ScrapedImage(
                                        filename=img.get('filename', ''),
                                        filepath=str(self.output_dir / source / img.get('filename', '')),
                                        url=img.get('url', ''),
                                        description=img.get('description', ''),
                                        source=source,
                                        section=section_name,
                                        size=img.get('size', 0)
                                    ))
                    
                    return ScrapeResult(
                        success=True,
                        images=all_images,
                        source=source
                    )
                else:
                    return ScrapeResult(
                        success=False,
                        error=data.get('error', 'Unknown error'),
                        source=source
                    )
            
            return ScrapeResult(
                success=False,
                error="Could not parse scraper output",
                source=source
            )
            
        except asyncio.TimeoutError:
            return ScrapeResult(success=False, error="Timeout", source=source)
        except Exception as e:
            logger.exception(f"Scraper error for {source}")
            return ScrapeResult(success=False, error=str(e), source=source)
    
    async def build_full_library(
        self,
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Build complete image library by scraping all sources.
        
        This is typically run once to populate the library.
        """
        options = options or {}
        
        script = f"""
const {{ NeuroImageScraper }} = require('{self.scraper_path.absolute()}');

(async () => {{
    const scraper = new NeuroImageScraper({{
        baseDir: '{self.output_dir.absolute()}',
        pageConcurrency: {options.get('page_concurrency', 4)},
        downloadConcurrency: {options.get('download_concurrency', 10)},
        modelConcurrency: {options.get('model_concurrency', 3)}
    }});
    
    await scraper.init();
    
    await scraper.scrapeAll({{
        skipAtlases: {str(options.get('skip_atlas', False)).lower()},
        skipRhoton: {str(options.get('skip_rhoton', False)).lower()},
        skipSketchfab: {str(options.get('skip_sketchfab', False)).lower()},
        sketchfabMax: {options.get('sketchfab_max', 200)},
        pmcTopics: {json.dumps(options.get('pmc_topics', []))},
        imageSearchQueries: {json.dumps(options.get('search_queries', []))}
    }});
    
    await scraper.close();
    
    console.log(JSON.stringify(scraper.masterMetadata));
}})();
"""
        
        process = await asyncio.create_subprocess_exec(
            self.node_executable,
            "-e",
            script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.scraper_path.parent)
        )
        
        stdout, stderr = await process.communicate()
        
        # Find final JSON metadata
        output = stdout.decode()
        for line in reversed(output.split('\n')):
            if line.strip().startswith('{'):
                try:
                    return json.loads(line.strip())
                except:
                    continue
        
        return {"error": "Could not parse library build result"}


# Synchronous wrapper for non-async contexts
class ScraperBridgeSync:
    """Synchronous wrapper for ScraperBridge."""
    
    def __init__(self, *args, **kwargs):
        self._bridge = ScraperBridge(*args, **kwargs)
    
    def scrape_targeted(self, queries: Dict[str, str], max_per_source: int = 20) -> List[ScrapedImage]:
        return asyncio.run(self._bridge.scrape_targeted(queries, max_per_source))
    
    def build_full_library(self, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return asyncio.run(self._bridge.build_full_library(options))
