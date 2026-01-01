#!/usr/bin/env python3
"""
NPRSS Pipeline - Unified CLI

Usage:
    # Verify installation
    python main.py verify

    # Generate a surgical chapter
    python main.py generate "Pterional Craniotomy" --output output/

    # Generate with specific complexity
    python main.py generate "Far Lateral Approach" --complexity complex --level fellow

    # Build image library (Phase 2)
    python main.py build-library --sources pmc radiopaedia
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )


def cmd_verify(args):
    """Run installation verification."""
    # Import and run verification script
    from scripts.verify_installation import main as verify_main
    return verify_main()


async def cmd_generate_async(args):
    """Generate a surgical chapter (async)."""
    from src.pipeline import UnifiedPipeline, PipelineConfig

    # Determine library path
    library_path = None
    if args.library:
        library_path = Path(args.library)
    elif os.environ.get("LIBRARY_PATH"):
        library_path = Path(os.environ["LIBRARY_PATH"])
    else:
        default_lib = Path.home() / "neurosurg_library"
        if default_lib.exists():
            library_path = default_lib

    # Determine which sources to enable
    sources = getattr(args, 'sources', None)
    enable_pmc = True
    enable_radiopaedia = True
    enable_web_search = True

    if sources:
        enable_pmc = 'pmc' in sources
        enable_radiopaedia = 'radiopaedia' in sources
        enable_web_search = 'web' in sources or 'google' in sources

    # Create config
    config = PipelineConfig(
        library_path=library_path,
        output_dir=Path(args.output),
        complexity=args.complexity,
        target_level=args.level,
        verbose=args.verbose,
        acquire_images=not getattr(args, 'no_scrape', False),
        enable_pmc=enable_pmc,
        enable_radiopaedia=enable_radiopaedia,
        enable_web_search=enable_web_search,
    )

    # Create pipeline
    pipeline = UnifiedPipeline(config=config)

    # Progress callback
    def on_progress(msg: str):
        print(f"  {msg}")

    print(f"\nGenerating chapter: {args.topic}")
    print(f"  Complexity: {args.complexity}")
    print(f"  Target Level: {args.level}")
    print(f"  Output: {args.output}")
    if library_path:
        print(f"  Library: {library_path}")
    print()

    # Generate
    result = await pipeline.generate_chapter(
        topic=args.topic,
        on_progress=on_progress
    )

    # Report result
    print()
    if result.success:
        print("=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print(f"  Output: {result.output_path}")
        print(f"  Procedure: {result.procedure_name}")
        print(f"  Phases: {result.phases_count}")
        print(f"  Steps: {result.steps_count}")
        print(f"  Substeps: {result.substeps_count}")
        print(f"  Danger Zones: {result.danger_zones_count}")
        print(f"  Images: {result.images_matched}")
        print(f"  Element Completeness: {result.element_completeness:.0%}")
        print()
        print(f"  Phase 1 (Generation): {result.phase1_time:.1f}s")
        print(f"  Phase 3 (Matching): {result.phase3_time:.1f}s")
        print(f"  Phase 4 (Document): {result.phase4_time:.1f}s")
        print(f"  Total Time: {result.total_time:.1f}s")

        if result.warnings:
            print()
            print("Warnings:")
            for w in result.warnings:
                print(f"  - {w}")

        return 0
    else:
        print("=" * 60)
        print("FAILED")
        print("=" * 60)
        print(f"  Error: {result.error}")

        if result.warnings:
            print()
            print("Warnings:")
            for w in result.warnings:
                print(f"  - {w}")

        return 1


def cmd_generate(args):
    """Generate a surgical chapter."""
    return asyncio.run(cmd_generate_async(args))


def cmd_build_library(args):
    """Build the image library (Phase 2)."""
    print("Phase 2: Image Library Builder")
    print()

    # Check if scraper module exists
    try:
        from src.scraper import ImageOrchestrator
        print("Scraper module found.")
    except ImportError:
        print("ERROR: Scraper module not available.")
        print("Phase 2 (image acquisition) is not fully implemented.")
        print()
        print("You can manually populate the library at:")
        print(f"  {Path.home() / 'neurosurg_library'}")
        return 1

    # TODO: Implement library building
    print("Library building not yet implemented.")
    return 1


def cmd_index_library(args):
    """Index the image library with BiomedCLIP embeddings."""
    print("Phase 2: Library Indexer")
    print()

    library_path = Path(args.library) if args.library else Path.home() / "neurosurg_library"

    if not library_path.exists():
        print(f"ERROR: Library not found at {library_path}")
        return 1

    # TODO: Implement indexing
    print(f"Indexing library at: {library_path}")
    print("Indexing not yet implemented.")
    return 1


def main():
    parser = argparse.ArgumentParser(
        description="NPRSS Pipeline - Neurosurgical Illustrated Chapter Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py verify
  python main.py generate "Pterional Craniotomy"
  python main.py generate "Far Lateral Approach" --complexity complex
  python main.py generate "ACDF C5-C6" --level resident --output chapters/
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # verify command
    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify installation and dependencies"
    )
    verify_parser.set_defaults(func=cmd_verify)

    # generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate a surgical chapter"
    )
    generate_parser.add_argument(
        "topic",
        help="Procedure topic (e.g., 'Pterional Craniotomy')"
    )
    generate_parser.add_argument(
        "--output", "-o",
        default="output",
        help="Output directory (default: output)"
    )
    generate_parser.add_argument(
        "--library", "-l",
        help="Path to image library (default: ~/neurosurg_library)"
    )
    generate_parser.add_argument(
        "--complexity", "-c",
        choices=["standard", "complex", "revision"],
        default="standard",
        help="Procedure complexity (default: standard)"
    )
    generate_parser.add_argument(
        "--level",
        choices=["resident", "fellow", "attending"],
        default="attending",
        help="Target audience level (default: attending)"
    )
    generate_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    generate_parser.add_argument(
        "--no-scrape",
        action="store_true",
        help="Skip Phase 2 web scraping, use existing library only"
    )
    generate_parser.add_argument(
        "--sources",
        nargs="+",
        choices=["pmc", "radiopaedia", "web", "google"],
        default=None,
        help="Image sources to use (default: all). Use 'web' or 'google' for Google Images only"
    )
    generate_parser.set_defaults(func=cmd_generate)

    # build-library command
    build_parser = subparsers.add_parser(
        "build-library",
        help="Build image library (Phase 2)"
    )
    build_parser.add_argument(
        "--sources",
        nargs="+",
        choices=["pmc", "radiopaedia", "web", "all"],
        default=["pmc"],
        help="Image sources to use"
    )
    build_parser.add_argument(
        "--output", "-o",
        default=str(Path.home() / "neurosurg_library"),
        help="Library output path"
    )
    build_parser.set_defaults(func=cmd_build_library)

    # index-library command
    index_parser = subparsers.add_parser(
        "index-library",
        help="Index library with BiomedCLIP embeddings"
    )
    index_parser.add_argument(
        "--library", "-l",
        help="Path to image library"
    )
    index_parser.set_defaults(func=cmd_index_library)

    # Parse args
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    # Setup logging
    verbose = getattr(args, 'verbose', False)
    setup_logging(verbose)

    # Run command
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
