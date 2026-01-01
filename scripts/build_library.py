#!/usr/bin/env python3
"""
Build Image Library

One-time script to populate the image library by scraping
all configured sources.

Usage:
    python scripts/build_library.py --all-sources
    python scripts/build_library.py --atlas-only
    python scripts/build_library.py --pmc-topics "circle of willis" "pterional"
"""

import asyncio
import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from library.image_library import ImageLibrary
from scraper.scraper_bridge import ScraperBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("build_library")


DEFAULT_PMC_TOPICS = [
    "circle of willis anatomy",
    "transsphenoidal approach",
    "pterional craniotomy",
    "cerebral aneurysm microsurgery",
    "skull base surgical anatomy",
    "anterior cervical discectomy",
    "lumbar microdiscectomy",
    "cavernous sinus anatomy",
    "posterior fossa anatomy",
    "sylvian fissure dissection",
    "middle fossa approach",
    "retrosigmoid craniotomy",
]


async def build_library(args):
    """Build the image library."""
    
    library_path = Path(args.output)
    library_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("  IMAGE LIBRARY BUILDER")
    print("=" * 60)
    print(f"\n  Output: {library_path}\n")
    
    # Initialize library
    library = ImageLibrary(str(library_path))
    await library.load()
    
    # Get scraper bridge
    scraper_js = Path(__file__).parent.parent / "src" / "scraper" / "scraper.js"
    
    if not scraper_js.exists():
        # Try to find original scraper
        scraper_js = Path(__file__).parent.parent.parent / "scraper.js"
    
    if not scraper_js.exists():
        logger.error(f"Scraper not found. Please ensure scraper.js is in place.")
        logger.info("You can copy the original scraper.js to src/scraper/scraper.js")
        return 1
    
    bridge = ScraperBridge(
        scraper_path=scraper_js,
        output_dir=library_path / "images"
    )
    
    # Build options
    options = {
        "skip_atlas": not (args.all_sources or args.atlas_only),
        "skip_rhoton": not (args.all_sources or args.rhoton_only),
        "skip_sketchfab": not (args.all_sources or args.sketchfab_only),
        "sketchfab_max": args.sketchfab_max,
        "pmc_topics": args.pmc_topics or (DEFAULT_PMC_TOPICS if args.all_sources else []),
        "page_concurrency": args.concurrency,
        "download_concurrency": args.download_concurrency,
    }
    
    print("Build options:")
    for key, value in options.items():
        if isinstance(value, list):
            print(f"  {key}: {len(value)} items")
        else:
            print(f"  {key}: {value}")
    print()
    
    # Run scraper
    try:
        logger.info("Starting comprehensive scrape...")
        metadata = await bridge.build_full_library(options)
        
        logger.info(f"Scrape complete: {metadata.get('stats', {})}")
        
    except Exception as e:
        logger.error(f"Scraping failed: {e}")
        return 1
    
    # Index scraped images into library
    logger.info("Indexing scraped images into library...")
    
    images_dir = library_path / "images"
    indexed = 0
    
    for source_dir in images_dir.iterdir():
        if not source_dir.is_dir():
            continue
        
        source = source_dir.name
        
        for img_file in source_dir.glob("**/*.jpg"):
            try:
                # Look for metadata
                meta_file = img_file.parent / "_metadata.json"
                description = ""
                
                if meta_file.exists():
                    import json
                    with open(meta_file) as f:
                        meta = json.load(f)
                        for img_meta in meta.get("images", []):
                            if img_meta.get("filename") == img_file.name:
                                description = img_meta.get("description", "")
                                break
                
                await library.add_image(
                    filepath=str(img_file),
                    source=source,
                    description=description,
                    section=img_file.parent.name
                )
                indexed += 1
                
            except Exception as e:
                logger.warning(f"Could not index {img_file}: {e}")
        
        # Also index PNG files
        for img_file in source_dir.glob("**/*.png"):
            try:
                await library.add_image(
                    filepath=str(img_file),
                    source=source,
                    description="",
                    section=img_file.parent.name,
                    is_3d_model="sketchfab" in source.lower()
                )
                indexed += 1
            except Exception as e:
                logger.warning(f"Could not index {img_file}: {e}")
    
    logger.info(f"Indexed {indexed} images into library")
    
    # Get final stats
    stats = await library.get_stats()
    
    print("\n" + "=" * 60)
    print("  LIBRARY BUILD COMPLETE")
    print("=" * 60)
    print(f"\n  Total images: {stats['total_images']}")
    print("\n  By source:")
    for source, count in stats.get('by_source', {}).items():
        print(f"    {source}: {count}")
    print()
    
    await library.close()
    
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Build pre-indexed image library"
    )
    
    # Source selection
    parser.add_argument(
        "--all-sources",
        action="store_true",
        help="Scrape all sources (atlas, rhoton, sketchfab, pmc)"
    )
    parser.add_argument(
        "--atlas-only",
        action="store_true",
        help="Only scrape Neurosurgical Atlas"
    )
    parser.add_argument(
        "--rhoton-only",
        action="store_true",
        help="Only scrape Rhoton Collection"
    )
    parser.add_argument(
        "--sketchfab-only",
        action="store_true",
        help="Only scrape Sketchfab 3D models"
    )
    parser.add_argument(
        "--pmc-topics",
        nargs="+",
        help="PubMed Central topics to search"
    )
    
    # Options
    parser.add_argument(
        "--output", "-o",
        default="./image_library",
        help="Output library path"
    )
    parser.add_argument(
        "--sketchfab-max",
        type=int,
        default=200,
        help="Maximum Sketchfab models"
    )
    parser.add_argument(
        "--concurrency", "-c",
        type=int,
        default=4,
        help="Page concurrency"
    )
    parser.add_argument(
        "--download-concurrency",
        type=int,
        default=10,
        help="Download concurrency"
    )
    
    args = parser.parse_args()
    
    # Require at least one source
    if not any([args.all_sources, args.atlas_only, args.rhoton_only, 
                args.sketchfab_only, args.pmc_topics]):
        print("Please specify at least one source (--all-sources, --atlas-only, etc.)")
        parser.print_help()
        return 1
    
    return asyncio.run(build_library(args))


if __name__ == "__main__":
    sys.exit(main())
